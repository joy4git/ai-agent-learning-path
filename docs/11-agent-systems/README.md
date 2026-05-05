# 阶段十一：Agent 系统

> **目标**：掌握 Agent 系统的核心架构，从零实现一个功能完整的 Agent 框架  
> **时长**：4-6 周（全职）  
> **核心产出**：从零实现的 Agent 框架，支持工具调用、规划、反思、多 Agent 协作

---

## 🏗️ Agent 系统全景

```
Agent 架构栈
├── 核心组件
│   ├── 工具调用 (Tool Use / Function Calling) ⭐⭐⭐
│   ├── 规划 (Planning): ReAct, ToT, GoT ⭐⭐⭐
│   ├── 记忆 (Memory): 短期/长期/语义向量 ⭐⭐⭐
│   └── 反思 (Reflection): Reflexion, Self-Correction ⭐⭐
├── 多 Agent 协作
│   ├── 角色分工 (Role-based) ⭐⭐
│   ├── 路由 (Routing) ⭐⭐
│   └── 通信协议 (Communication) ⭐⭐
├── 框架层
│   ├── LangChain / LlamaIndex ⭐⭐⭐
│   ├── AutoGen (Microsoft) ⭐⭐⭐
│   └── CrewAI ⭐⭐
└── 高级主题
    ├── 自主进化 (Autonomous Evolution) ⭐
    ├── 世界模型 (World Model) ⭐
    └── 具身 Agent (Embodied Agent) ⭐
```

---

## 7.1 工具调用 — Agent 的基础能力

### 7.1.1 工具注册与调用

```python
"""
工具调用（Function Calling / Tool Use）

核心思想：让 LLM 输出结构化 JSON，描述要调用的工具和参数
然后执行工具，将结果返回给 LLM

实现方式：
1. 基于 schema 的调用（OpenAI format）
2. 基于 ReAct 的调用（自然语言）
3. 基于 XML 标签的调用（自定义格式）
"""

import json
import inspect
from typing import Callable, Dict, Any, List, Optional

class ToolRegistry:
    """工具注册中心"""
    
    def __init__(self):
        self.tools: Dict[str, Dict] = {}
    
    def register(self, func: Callable):
        """装饰器注册工具"""
        name = func.__name__
        doc = func.__doc__ or ""
        sig = inspect.signature(func)
        
        # 提取参数 schema
        parameters = {}
        for param_name, param in sig.parameters.items():
            parameters[param_name] = {
                "type": self._get_param_type(param.annotation),
                "description": "",  # 可以从 docstring 提取
            }
        
        self.tools[name] = {
            "name": name,
            "description": doc.strip().split('\n')[0],
            "parameters": {
                "type": "object",
                "properties": parameters,
                "required": [
                    p for p in sig.parameters 
                    if sig.parameters[p].default == inspect.Parameter.empty
                ],
            },
            "function": func,
        }
        
        return func
    
    def _get_param_type(self, annotation) -> str:
        type_map = {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
            list: "array",
            dict: "object",
        }
        return type_map.get(annotation, "string")
    
    def get_tools_schema(self) -> List[Dict]:
        """返回工具 schema（用于 LLM prompt）"""
        return list(self.tools.values())
    
    def execute(self, tool_name: str, arguments: Dict) -> str:
        """执行工具调用"""
        if tool_name not in self.tools:
            return f"Error: Tool '{tool_name}' not found"
        
        try:
            result = self.tools[tool_name]["function"](**arguments)
            return json.dumps(result, ensure_ascii=False)
        except Exception as e:
            return f"Error executing '{tool_name}': {str(e)}"

# 使用示例
registry = ToolRegistry()

@registry.register
def search_web(query: str, max_results: int = 5) -> str:
    """搜索网页，返回搜索结果摘要"""
    # 实际实现: 调用搜索引擎 API
    return f"搜索结果: {query}"

@registry.register
def calculate(expression: str) -> str:
    """计算数学表达式"""
    return str(eval(expression))

@registry.register
def read_file(file_path: str) -> str:
    """读取文件内容"""
    with open(file_path, 'r') as f:
        return f.read()
```

### 7.1.2 工具调用的 Prompt 设计

```python
"""
工具调用的 Prompt 模板设计

关键：让 LLM 输出结构化格式，便于解析

OpenAI 格式（function calling）：
{
    "name": "calculate",
    "arguments": {"expression": "2 + 2"}
}

ReAct 格式（自然语言）：
Thought: 我需要计算 2+2
Action: calculate
Action Input: {"expression": "2 + 2"}
Observation: 4
Thought: 计算完成
Answer: 2+2=4

自定义 JSON 格式（推荐，易于解析）：
<tool>calculate</tool>
<args>{"expression": "2 + 2"}</args>
"""

def build_tool_call_prompt(available_tools: List[Dict], history: List[Dict]) -> str:
    """构建工具调用 prompt"""
    tools_json = json.dumps(available_tools, indent=2, ensure_ascii=False)
    
    prompt = f"""你是一个智能助手，可以调用以下工具完成任务。

可用工具：
{tools_json}

调用格式：
<tool>工具名</tool>
<args>JSON参数</args>

如果不需要调用工具，直接输出答案。

---
对话历史：
{json.dumps(history, ensure_ascii=False, indent=2)}

当前问题：{history[-1].get('user', '') if history else ''}
"""
    return prompt

def parse_tool_call(response: str) -> Optional[Dict]:
    """解析 LLM 响应的工具调用"""
    import re
    
    tool_match = re.search(r'<tool>(.*?)</tool>', response)
    args_match = re.search(r'<args>(.*?)</args>', response)
    
    if tool_match and args_match:
        return {
            "tool": tool_match.group(1).strip(),
            "arguments": json.loads(args_match.group(1)),
        }
    return None
```

---

## 7.2 规划算法 — Agent 的大脑

### 7.2.1 ReAct — 推理+行动

```python
"""
ReAct (Reason + Act) — Agent 的经典规划框架

核心思想：让 LLM 在每次行动中先进行推理（Thought），再执行行动（Action）

ReAct 循环：
Thought: 我需要先搜索 XXX
Action: search(query="XXX")
Observation: [搜索结果]
Thought: 根据搜索结果，我还需要查询 YYY
Action: query(entity="YYY")
Observation: [查询结果]
Thought: 现在我有了足够的信息
Answer: [最终答案]

为什么 ReAct 有效：
1. Thought 步骤让 LLM 显式化推理过程
2. Action 步骤让 LLM 与外部环境交互
3. Observation 步骤提供外部信息
4. 循环让 LLM 可以逐步构建答案

实现：
"""

class ReActAgent:
    """ReAct Agent 实现"""
    
    def __init__(self, llm, tools: ToolRegistry, max_steps=10):
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
    
    def run(self, query: str) -> str:
        """执行 ReAct 循环"""
        history = [{"role": "user", "content": query}]
        steps = []
        
        for step in range(self.max_steps):
            # 构建 prompt
            prompt = self._build_react_prompt(history, steps)
            
            # LLM 生成
            response = self.llm.generate(prompt)
            
            # 解析响应
            tool_call = parse_tool_call(response)
            
            if tool_call:
                # 执行工具
                observation = self.tools.execute(
                    tool_call["tool"], 
                    tool_call["arguments"]
                )
                steps.append({
                    "thought": self._extract_thought(response),
                    "action": tool_call["tool"],
                    "observation": observation,
                })
                history.append({"role": "assistant", "content": response})
                history.append({"role": "user", "content": f"Observation: {observation}"})
            else:
                # 直接回答
                return response
        
        return "最大步数已达，未能完成"
    
    def _build_react_prompt(self, history: List[Dict], steps: List[Dict]) -> str:
        prompt = "You are a helpful assistant. Use tools to answer questions.\n\n"
        prompt += "Format:\n"
        prompt += "Thought: [your reasoning]\n"
        prompt += "Action: [tool name]\n"
        prompt += "Action Input: [arguments]\n\n"
        
        if steps:
            prompt += "Previous steps:\n"
            for s in steps:
                prompt += f"Thought: {s['thought']}\n"
                prompt += f"Action: {s['action']}\n"
                prompt += f"Observation: {s['observation']}\n\n"
        
        return prompt
    
    def _extract_thought(self, response: str) -> str:
        import re
        match = re.search(r'Thought: (.+)', response)
        return match.group(1) if match else ""
```

### 7.2.2 Tree of Thoughts — 树状规划

```python
"""
ToT (Tree of Thoughts) — 树状思维规划

ReAct 的问题：线性规划，无法回溯
ToT 的解决方案：维护一个思维树，每个节点是一个"思维"

ToT 流程：
1. 生成：从当前状态生成多个可能的"思维"
2. 评估：用 LLM 或启发式方法评估每个思维
3. 搜索：使用 BFS/DFS/MCTS 搜索最佳路径
4. 回溯：如果路径失败，回退到上一个节点

应用场景：
- 数学推理
- 代码生成
- 复杂决策
"""

from dataclasses import dataclass
from typing import List, Optional
import heapq

@dataclass
class ThoughtNode:
    """思维树节点"""
    content: str           # 思维内容
    score: float = 0.0     # 评估分数
    depth: int = 0         # 树深度
    parent: Optional['ThoughtNode'] = None
    children: List['ThoughtNode'] = None
    
    def __post_init__(self):
        if self.children is None:
            self.children = []
    
    def __lt__(self, other):
        return self.score > other.score  # 最大堆

class TreeOfThoughts:
    """ToT 实现"""
    
    def __init__(self, llm, branching_factor=3, search_depth=5):
        self.llm = llm
        self.branching_factor = branching_factor
        self.search_depth = search_depth
    
    def solve(self, query: str) -> str:
        """使用 ToT 解决问题"""
        root = ThoughtNode(content="", depth=0, score=1.0)
        
        # BFS 搜索
        best_solution = None
        best_score = -float('inf')
        
        queue = [root]
        
        while queue and root.depth < self.search_depth:
            # 扩展当前节点
            current = heapq.heappop(queue)
            
            if current.depth == self.search_depth:
                # 叶子节点，检查是否为解决方案
                is_solution, score = self._evaluate_solution(current.content)
                if is_solution and score > best_score:
                    best_solution = current.content
                    best_score = score
                continue
            
            # 生成 branching_factor 个候选思维
            candidates = self._generate_thoughts(current.content, self.branching_factor)
            
            for candidate in candidates:
                node = ThoughtNode(
                    content=candidate,
                    depth=current.depth + 1,
                    parent=current,
                )
                node.score = self._evaluate_thought(node.content)
                current.children.append(node)
                heapq.heappush(queue, node)
        
        return best_solution or "No solution found"
    
    def _generate_thoughts(self, context: str, n: int) -> List[str]:
        prompt = f"Given context: {context}\nGenerate {n} possible next thoughts:"
        # LLM 生成
        return self.llm.generate_batch(prompt, n)
    
    def _evaluate_thought(self, thought: str) -> float:
        """评估思维质量"""
        prompt = f"Rate this thought (0-10): {thought}"
        score = self.llm.generate(prompt)
        return float(score)
    
    def _evaluate_solution(self, solution: str) -> tuple:
        """评估最终解决方案"""
        prompt = f"Is this a valid solution? {solution}"
        return self.llm.generate(prompt)
```

---

## 7.3 记忆系统 — Agent 的长期能力

```python
"""
Agent 记忆系统架构

三层记忆架构：
1. 短期记忆（Short-term Memory）：当前对话上下文
   - 实现：对话历史 + 滑动窗口
   - 容量：受限于 LLM 的 context window

2. 长期记忆（Long-term Memory）：跨对话的记忆
   - 实现：向量数据库 + 语义检索
   - 容量：无限（受存储限制）

3. 程序性记忆（Procedural Memory）：技能和经验
   - 实现：工具库 + 成功案例库
   - 容量：可扩展

向量数据库选择：
- FAISS（本地，轻量）
- Chroma（轻量，支持多种后端）
- Milvus（分布式，生产级）
- Qdrant（Rust 实现，高性能）
"""

import numpy as np

class MemorySystem:
    """三层记忆系统"""
    
    def __init__(self, embedding_model, vector_db=None):
        self.embedding_model = embedding_model
        self.vector_db = vector_db or FAISSVectorDB()
        self.short_term = []  # 对话历史
        self.long_term = []   # 长期记忆条目
    
    def add_experience(self, experience: Dict):
        """添加经验到长期记忆"""
        # 生成 embedding
        embedding = self.embedding_model.encode(experience["content"])
        
        memory_entry = {
            "content": experience["content"],
            "embedding": embedding,
            "metadata": experience.get("metadata", {}),
            "timestamp": experience.get("timestamp"),
        }
        
        self.long_term.append(memory_entry)
        self.vector_db.add(embedding, memory_entry)
    
    def retrieve(self, query: str, k: int = 5) -> List[Dict]:
        """从长期记忆中检索相关内容"""
        query_embedding = self.embedding_model.encode(query)
        results = self.vector_db.similarity_search(query_embedding, k=k)
        
        # 合并到短期记忆
        for result in results:
            self.short_term.append({
                "role": "memory",
                "content": result["content"],
            })
        
        return results
    
    def summarize(self) -> str:
        """总结短期记忆（用于压缩上下文）"""
        if not self.short_term:
            return ""
        
        # 将短期记忆压缩为摘要
        context = "\n".join(
            m["content"] for m in self.short_term[-20:]  # 最近 20 条
        )
        return context
```

---

## 📋 阶段学习清单

### 从零实现
- [ ] 工具注册和执行系统
- [ ] ReAct Agent（含工具调用解析）
- [ ] Tree of Thoughts 规划
- [ ] 三层记忆系统（含向量检索）

### 实践项目
- [ ] 实现一个支持多工具的 ReAct Agent
- [ ] 实现 ToT 解决数学推理问题
- [ ] 构建带长期记忆的 Agent
- [ ] 实现多 Agent 协作（角色分工）

### 论文精读
- [ ] ReAct (2022)
- [ ] Tree of Thoughts (2023)
- [ ] Reflexion (2023)
- [ ] AutoGen (2023)
- [ ] ChatDev (2023)

---

> **参考来源**：本阶段基于 ReAct、ToT、AutoGen、ChatDev 的架构设计深度定制。
