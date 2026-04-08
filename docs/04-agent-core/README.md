# 阶段四：AI Agent 核心

> **目标**: 掌握主流 Agent 框架和 Multi-Agent 系统设计  
> **时长**: 3-4 个月（全职）或 4-6 个月（兼职）  
> **前置要求**: 完成阶段三（大语言模型基础）

---

## 🤖 Agent 基础概念

### 1.1 Agent 的定义与架构

#### 核心组件
```
┌─────────────────────────────────────────┐
│              Agent Architecture         │
├─────────────────────────────────────────┤
│  ┌─────────────┐                        │
│  │   Memory    │ ◄──────────────────────┤
│  │ (记忆系统)    │    状态管理              │
│  └─────────────┘                        │
│         ▲                                │
│         │                                │
│  ┌─────────────┐    ┌─────────────┐     │
│  │   Planning  │───►│   Action    │     │
│  │  (规划系统)  │    │   (行动系统)  │     │
│  └─────────────┘    └─────────────┘     │
│         ▲                                │
│         │                                │
│  ┌─────────────┐                        │
│  │  Perception │                        │
│  │  (感知系统)  │                        │
│  └─────────────┘                        │
└─────────────────────────────────────────┘
```

#### 经典 Agent 架构
- **ReAct** (Reason + Act): 推理与行动交替
- **Reflexion**: 带反思的 Agent
- **Chain-of-Thought**: 思维链推理
- **Tool Use**: 工具调用能力

---

## 🛠️ 主流 Agent 框架

### 2.1 LangChain

#### 核心概念
- **Chains**: 将多个组件连接成工作流
- **Agents**: 使用 LLM 决定调用哪些工具
- **Memory**: 管理对话历史
- **Tools**: 外部工具集成

#### 代码示例
```python
from langchain.agents import initialize_agent, Tool
from langchain.llms import HuggingFaceHub
from langchain.tools import SerpAPITool, WikipediaTool

# 1. 初始化 LLM
llm = HuggingFaceHub(
    repo_id="gpt2",
    huggingfacehub_api_token="YOUR_TOKEN"
)

# 2. 定义工具
tools = [
    Tool(
        name="Search",
        func=serpapi_tool.run,
        description="Search the web for current information"
    ),
    Tool(
        name="Wikipedia",
        func=wikipedia_tool.run,
        description="Lookup Wikipedia and get summaries"
    )
]

# 3. 创建 Agent
agent = initialize_agent(
    tools,
    llm,
    agent="zero-shot-react-description",
    verbose=True
)

# 4. 执行任务
result = agent.run("请查找最近关于 AI 的最新新闻")
print(result)
```

#### 高级用法
```python
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain import hub

# 1. 使用 OpenAI Functions 的 Agent
prompt = hub.pull("hwchase17/openai-functions-agent")

messages = [
    SystemMessage(content="你是有用的助手"),
    HumanMessage(content="帮我查询天气")
]

# 2. 自定义工具
def get_weather(city: str) -> str:
    """获取城市天气"""
    import requests
    response = requests.get(f"https://api.weather.com/{city}")
    return response.json()

tool = Tool(
    name="Weather",
    func=get_weather,
    description="Get weather for a city"
)

# 3. 创建 Agent 执行器
agent = create_openai_functions_agent(llm, tools, prompt)
agent_executor = AgentExecutor.from_agent_and_tools(
    agent=agent,
    tools=tools,
    verbose=True
)

result = agent_executor.invoke({"input": "北京的天气如何？"})
print(result["output"])
```

---

### 2.2 AutoGen

#### 核心概念
- **ConversableAgent**: 可对话的智能体
- **GroupChat**: 多智能体对话
- **UserProxyAgent**: 用户代理
- **AssistantAgent**: 助手代理

#### 代码示例
```python
import autogen

# 1. 配置配置
config_list = [
    {
        "model": "gpt-4",
        "api_key": "YOUR_API_KEY"
    }
]

# 2. 创建 Agent
assistant = autogen.AssistantAgent(
    name="Assistant",
    llm_config={
        "config_list": config_list,
        "temperature": 0
    },
    system_message="你是一个有帮助的助手，擅长编程和解决问题。"
)

user_proxy = autogen.UserProxyAgent(
    name="UserProxy",
    human_input_mode="TERMINATE",
    code_execution_config={
        "work_dir": "coding",
        "use_docker": False
    },
    is_termination_msg=lambda x: x.get("content", "").rstrip().rstrip().endswith("TERMINATE"),
    max_consecutive_auto_reply=3
)

# 3. 启动对话
user_proxy.initiate_chat(
    assistant,
    message="请用 Python 实现一个快速排序算法，并测试它"
)
```

#### Multi-Agent 协作
```python
from autogen import GroupChat, GroupChatManager

# 1. 创建多个专业 Agent
coder = autogen.AssistantAgent(
    name="Coder",
    system_message="你是一位优秀的程序员，擅长编写高质量代码。",
    llm_config=config_list
)

reviewer = autogen.AssistantAgent(
    name="Reviewer",
    system_message="你是一位代码审查专家，擅长发现代码问题。",
    llm_config=config_list
)

product_manager = autogen.AssistantAgent(
    name="ProductManager",
    system_message="你是一位产品经理，负责需求分析和功能设计。",
    llm_config=config_list
)

agents = [product_manager, coder, reviewer]

# 2. 创建 GroupChat
groupchat = GroupChat(
    agents=agents,
    messages=[],
    max_round=10
)

# 3. 创建 GroupChatManager
manager = GroupChatManager(
    groupchat=groupchat,
    llm_config=config_list
)

# 4. 启动多 Agent 协作
user_proxy.initiate_chat(
    manager,
    message="设计一个在线购物系统，包括需求分析、代码实现和代码审查"
)
```

---

### 2.3 CrewAI

#### 核心概念
- **Role**: 智能体角色定义
- **Goal**: 智能体目标
- **Backstory**: 智能体背景
- **Task**: 具体任务
- **Crew**: 智能体团队

#### 代码示例
```python
from crewai import Agent, Task, Crew, Process
from langchain.llms import OpenAI

# 1. 定义 Agent
researcher = Agent(
    role='高级研究员',
    goal='深入研究特定主题并提供详细分析',
    backstory='你是一位经验丰富的研究员，擅长收集和分析信息。',
    verbose=True,
    allow_delegation=False,
    llm=OpenAI(temperature=0.7)
)

writer = Agent(
    role='专业作家',
    goal='将研究内容转化为高质量的文章',
    backstory='你是一位资深作家，擅长将复杂信息转化为易懂的文章。',
    verbose=True,
    allow_delegation=True,
    llm=OpenAI(temperature=0.7)
)

# 2. 定义任务
research_task = Task(
    description='研究 AI Agent 的最新发展趋势，包括技术架构、应用场景和未来方向',
    expected_output='一份包含详细数据和分析的研究报告',
    agent=researcher
)

write_task = Task(
    description='根据研究报告，撰写一篇关于 AI Agent 的技术文章',
    expected_output='一篇 2000 字左右的技术文章，包含标题、摘要、正文和结论',
    agent=writer,
    context=[research_task]
)

# 3. 创建 Crew 并执行
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential,
    verbose=2
)

result = crew.kickoff()
print(result)
```

---

### 2.4 OpenClaw

#### 核心概念
- **Skill**: 技能定义
- **Agent**: 智能体实例
- **Memory**: 记忆系统
- **Tool**: 工具集成
- **Workflow**: 工作流编排

#### 代码示例
```python
from openclaw import Agent, Skill, Memory, Tool

# 1. 定义技能
class WebSearchSkill(Skill):
    name = "web_search"
    description = "在互联网上搜索信息"
    
    def __init__(self):
        super().__init__()
        import requests
        self.requests = requests
    
    async def execute(self, query: str, max_results: int = 5):
        """执行网页搜索"""
        # 实现搜索逻辑
        pass

class CodeExecutionSkill(Skill):
    name = "code_execution"
    description = "执行 Python 代码"
    
    async def execute(self, code: str):
        """执行 Python 代码"""
        # 实现代码执行逻辑
        pass

# 2. 创建 Agent
agent = Agent(
    name="AI Assistant",
    description="一个多功能的 AI 助手",
    skills=[WebSearchSkill(), CodeExecutionSkill()],
    memory=Memory(type="vector", dimension=768)
)

# 3. 配置 LLM
agent.configure_llm(
    model="gpt-4",
    api_key="YOUR_API_KEY"
)

# 4. 执行任务
result = await agent.run("请帮我搜索 AI Agent 的最新研究，并总结主要进展")
print(result)
```

---

## 📚 必读论文

| 论文 | 年份 | 核心贡献 | 链接 |
|------|------|---------|------|
| **ReAct** | 2022 | Reason + Act 框架 | [arXiv](https://arxiv.org/abs/2210.03629) |
| **Reflexion** | 2023 | 带反思的 Agent | [arXiv](https://arxiv.org/abs/2303.11366) |
| **Generative Agents** | 2023 | 模拟人类行为 | [arXiv](https://arxiv.org/abs/2304.03442) |
| **AutoGen** | 2023 | 多 Agent 框架 | [GitHub](https://github.com/microsoft/autogen) |
| **HuggingGPT** | 2023 | LLM 调度模型 | [arXiv](https://arxiv.org/abs/2303.17580) |

---

## 🛠️ 实战项目

### 项目 1: 个人助理 Agent
```python
# 目标：实现一个多功能个人助理
# 要求：
# 1. 集成日程管理、邮件处理、信息检索
# 2. 实现多轮对话能力
# 3. 支持工具调用
# 4. 具备记忆能力
# 5. 使用 LangChain 或 AutoGen 实现
```

### 项目 2: Multi-Agent 协作系统
```python
# 目标：实现多 Agent 协作解决复杂问题
# 要求：
# 1. 设计 3-5 个不同角色的 Agent
# 2. 实现 Agent 间的有效通信
# 3. 处理任务冲突和协调
# 4. 评估协作效果
# 5. 使用 CrewAI 或 AutoGen 实现
```

### 项目 3: 垂直领域 Agent
```python
# 目标：为特定领域开发专业 Agent
# 要求：
# 1. 选择垂直领域（医疗、法律、金融等）
# 2. 构建领域知识库
# 3. 实现专业工具集成
# 4. 评估领域性能
# 5. 输出详细文档
```

---

## 📊 阶段四学习清单

### Agent 框架
- [ ] 完成 LangChain 官方教程
- [ ] 实现 3 个以上 LangChain Agent
- [ ] 完成 AutoGen 官方教程
- [ ] 实现 Multi-Agent 协作系统
- [ ] 学习 CrewAI 框架
- [ ] 探索 OpenClaw 框架

### 核心能力
- [ ] 理解 Agent 架构设计原则
- [ ] 掌握工具调用机制
- [ ] 实现记忆系统
- [ ] 设计 Multi-Agent 通信协议
- [ ] 实现任务分解与规划

### 综合项目
- [ ] **项目 1**: 个人助理 Agent
- [ ] **项目 2**: Multi-Agent 协作系统
- [ ] **项目 3**: 垂直领域 Agent

---

## 📊 阶段评估

### 理论测试
1. 解释 LangChain Agent 的工作原理
2. 比较不同 Agent 框架的优缺点
3. 设计一个 Multi-Agent 系统架构

### 代码测试
```python
# 测试题 1: 实现自定义 Tool
class CustomTool:
    def execute(self, params):
        pass

# 测试题 2: 实现 Memory 系统
class MemorySystem:
    def store(self, message):
        pass
    def retrieve(self, query):
        pass

# 测试题 3: 实现 Agent 协作
class AgentTeam:
    def assign_task(self, agent, task):
        pass
    def coordinate(self):
        pass
```

### 项目评审
- 功能完整性（是否满足需求）
- 系统设计（架构合理性）
- 代码质量（可维护性、可扩展性）
- 文档完整性（使用手册、API 文档）

---

## 🎯 下一步

完成本阶段后，进入 [阶段五：高级主题](../05-advanced/README.md)

---

> **参考来源**: 
> - Yao, S. et al. (2022). ReAct: Synergizing Reasoning and Acting. arXiv.
> - Madaan, A. et al. (2023). Self-Refine: Iterative Refinement with Self-Feedback. arXiv.
> - Hugging Face. LangChain Documentation. https://python.langchain.com/
> - Microsoft. AutoGen Documentation. https://microsoft.github.io/autogen/
> - CrewAI Documentation. https://docs.crewai.com/
