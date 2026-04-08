# 阶段三：大语言模型基础

> **目标**: 掌握 Transformer 架构、LLM 原理和 Prompt Engineering  
> **时长**: 2-3 个月（全职）或 3-4 个月（兼职）  
> **前置要求**: 完成阶段二（机器学习与深度学习）

---

## 🏛️ Transformer 架构

### 1.1 核心原理

#### 自注意力机制（Self-Attention）

```python
import torch
import torch.nn as nn
import math

class SelfAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super(SelfAttention, self).__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads
        
        assert self.head_dim * heads == embed_size, "Embed size must be divisible by heads"
        
        self.values = nn.Linear(embed_size, embed_size)
        self.keys = nn.Linear(embed_size, embed_size)
        self.queries = nn.Linear(embed_size, embed_size)
        self.fc_out = nn.Linear(embed_size, embed_size)
    
    def forward(self, values, keys, queries, mask):
        N = queries.shape[0]
        value_len, key_len, query_len = values.shape[1], keys.shape[1], queries.shape[1]
        
        # 线性变换
        values = self.values(values)
        keys = self.keys(keys)
        queries = self.queries(queries)
        
        # 拆分 heads
        values = values.reshape(N, value_len, self.heads, self.head_dim)
        keys = keys.reshape(N, key_len, self.heads, self.head_dim)
        queries = queries.reshape(N, query_len, self.heads, self.head_dim)
        
        # 转置为 (N, heads, seq_len, head_dim)
        values = values.transpose(1, 2)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        
        # 计算注意力分数
        scores = torch.matmul(queries, keys.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if mask is not None:
            scores.masked_fill_(mask, -1e10)
        
        attention = torch.softmax(scores, dim=-1)
        out = torch.matmul(attention, values)
        
        out = out.transpose(1, 2).reshape(N, query_len, self.embed_size)
        out = self.fc_out(out)
        return out
```

#### 位置编码（Positional Encoding）

```python
class PositionalEncoding(nn.Module):
    def __init__(self, embed_size, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, embed_size)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_size, 2).float() * (-math.log(10000.0) / embed_size))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]
```

---

### 1.2 必读论文

| 论文 | 年份 | 核心贡献 | 链接 |
|------|------|---------|------|
| **Attention Is All You Need** | 2017 | Transformer 架构提出 | [NeurIPS](https://arxiv.org/abs/1706.03762) |
| **BERT** | 2018 | Bidirectional Encoder | [arXiv](https://arxiv.org/abs/1810.04805) |
| **GPT-2** | 2019 | 大规模语言模型 | [arXiv](https://arxiv.org/abs/1909.08572) |
| **GPT-3** | 2020 | 175B 参数模型 | [arXiv](https://arxiv.org/abs/2005.14165) |
| **LLaMA** | 2023 | 高效开源模型 | [Meta AI](https://ai.meta.com/research/publications/llama-open-and-efficient-foundation-language-models/) |

#### 论文精读指南

```markdown
## 论文阅读框架

### 1. 背景与动机
- 研究问题是什么？
- 现有方法有什么不足？

### 2. 核心创新
- 提出了什么新方法？
- 与之前方法的区别？

### 3. 实验设计
- 使用了什么数据集？
- 对比基线是什么？
- 评估指标是什么？

### 4. 结论与启示
- 主要贡献是什么？
- 对我们有什么启发？
```

---

## 📝 Prompt Engineering

### 2.1 基础技巧

#### 零样本提示（Zero-Shot）
```python
# 直接提问，不提供示例
prompt = "请用一句话总结量子纠缠的概念"
```

#### 少样本提示（Few-Shot）
```python
# 提供少量示例
prompt = """
问题：苹果是什么水果？
回答：苹果是蔷薇科苹果属的水果。

问题：香蕉是什么水果？
回答：香蕉是芭蕉科芭蕉属的水果。

问题：橙子是什么水果？
回答：
"""
```

#### 思维链提示（Chain-of-Thought）
```python
# 引导模型逐步推理
prompt = """
小明有 3 个苹果，小红的苹果数是小明的 2 倍，小华比小红少 2 个苹果。
请问他们一共有多少个苹果？

让我们一步一步思考：
1. 小明有 3 个苹果
2. 小红有 3 * 2 = 6 个苹果
3. 小华有 6 - 2 = 4 个苹果
4. 一共是 3 + 6 + 4 = 13 个苹果
"""
```

---

### 2.2 高级技巧

#### 自动思维链（Automatic Chain-of-Thought）
```python
# 让模型自己生成推理步骤
prompt = "请详细解答这个问题，并展示你的思考过程"
```

#### 自洽性（Self-Consistency）
```python
# 多次采样，选择最一致的答案
import random
from collections import Counter

def self_consistency(model, prompt, num_samples=10):
    responses = []
    for _ in range(num_samples):
        response = model.generate(prompt)
        responses.append(response)
    
    # 选择出现最多的答案
    most_common = Counter(responses).most_common(1)
    return most_common[0][0] if most_common else None
```

#### 提示优化（Prompt Optimization）
```python
# 使用优化算法改进提示
def optimize_prompt(base_prompt, feedback_function, iterations=100):
    best_prompt = base_prompt
    best_score = feedback_function(base_prompt)
    
    for i in range(iterations):
        # 随机修改提示
        modified_prompt = modify_prompt(best_prompt)
        score = feedback_function(modified_prompt)
        
        if score > best_score:
            best_prompt = modified_prompt
            best_score = score
    
    return best_prompt
```

---

### 2.3 必读资源

| 资源 | 类型 | 链接 | 说明 |
|------|------|------|------|
| **Prompt Engineering Guide** | GitHub | [dair-ai/Prompt-Engineering-Guide](https://github.com/dair-ai/Prompt-Engineering-Guide) | 70K+ Stars，必读 |
| **Learn Prompting** | 网站 | [learnprompting.org](https://learnprompting.org/) | 交互式学习 |
| **Awesome Prompt Engineering** | GitHub | [prome-mpt/awesome-prompt-engineering](https://github.com/prome-mpt/awesome-prompt-engineering) | 资源汇总 |

---

## 🤖 LLM 框架

### 3.1 Hugging Face Transformers

#### 基础使用
```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# 1. 加载模型和分词器
model_name = "meta-llama/Llama-2-7b-hf"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)

# 2. 生成文本
prompt = "请介绍大语言模型"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = model.generate(
    **inputs,
    max_new_tokens=100,
    temperature=0.7,
    top_p=0.9,
    do_sample=True
)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(response)
```

#### 模型微调
```python
from transformers import TrainingArguments, Trainer
import evaluate

# 1. 准备数据集
from datasets import load_dataset
dataset = load_dataset("imdb")

# 2. 定义训练参数
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    logging_dir="./logs",
)

# 3. 创建 Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
)

# 4. 开始训练
trainer.train()
```

---

### 3.2 LangChain 基础

```python
from langchain.llms import HuggingFaceHub
from langchain.prompts import PromptTemplate

# 1. 初始化模型
llm = HuggingFaceHub(
    repo_id="gpt2",
    huggingfacehub_api_token="YOUR_TOKEN"
)

# 2. 定义提示模板
template = """
请用 {language} 翻译以下句子：
"{text}"

翻译：
"""
prompt = PromptTemplate(
    input_variables=["text", "language"],
    template=template
)

# 3. 使用链
chain = prompt | llm
result = chain.invoke({"text": "Hello World", "language": "中文"})
print(result)
```

---

## 📚 实战项目

### 项目 1: 自定义 Prompt 优化器
```python
# 目标：自动优化 Prompt 效果
# 要求：
# 1. 设计多种 Prompt 变体
# 2. 自动评估不同变体效果
# 3. 使用优化算法找到最优 Prompt
# 4. 可视化优化过程
```

### 项目 2: RAG 系统基础
```python
# 目标：实现简单的检索增强生成系统
# 要求：
# 1. 文档向量化（使用 Embedding）
# 2. 相似性搜索（使用 FAISS 或 Chroma）
# 3. 结合 LLM 生成回答
# 4. 评估 RAG 效果
```

### 项目 3: 模型对比实验
```python
# 目标：系统对比不同 LLM 性能
# 要求：
# 1. 选择 3-5 个主流模型
# 2. 设计标准化测试集
# 3. 评估多个维度（质量、速度、成本）
# 4. 输出详细分析报告
```

---

## 📊 阶段三学习清单

### Transformer 架构
- [ ] 阅读 Attention Is All You Need 论文
- [ ] 从零实现 Self-Attention 机制
- [ ] 实现完整的 Transformer 模型
- [ ] 理解 Positional Encoding 原理

### Prompt Engineering
- [ ] 完成 Prompt Engineering Guide 学习
- [ ] 掌握 10 种以上 Prompt 技巧
- [ ] 实现 Prompt 自动优化工具
- [ ] 完成 3 个 Prompt 实战案例

### LLM 框架
- [ ] 完成 Hugging Face Transformers 教程
- [ ] 掌握模型加载、推理、微调
- [ ] 完成 LangChain 官方教程
- [ ] 实现 2 个 LLM 应用项目

### 综合项目
- [ ] **项目 1**: Prompt 优化器
- [ ] **项目 2**: RAG 系统基础
- [ ] **项目 3**: 模型对比实验

---

## 📊 阶段评估

### 理论测试
1. 解释 Self-Attention 的计算过程和复杂度
2. 说明 Positional Encoding 的作用和原理
3. 比较 Zero-shot、Few-shot、CoT 的优劣

### 代码测试
```python
# 测试题 1: 实现 Self-Attention
class SelfAttention:
    def forward(self, queries, keys, values):
        pass

# 测试题 2: 实现 Prompt 模板
def create_few_shot_prompt(examples, question):
    pass

# 测试题 3: 实现 RAG 检索
class RAGSystem:
    def __init__(self, embeddings, documents):
        pass
    def retrieve(self, query, top_k=3):
        pass
```

### 项目评审
- Prompt 优化效果（提升幅度）
- RAG 系统准确率（回答相关性）
- 代码质量（模块化、可复用性）
- 实验设计合理性

---

## 🎯 下一步

完成本阶段后，进入 [阶段四：AI Agent 核心](../04-agent-core/README.md)

---

> **参考来源**: 
> - Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS.
> - Dair AI. Prompt Engineering Guide. GitHub.
> - Hugging Face Transformers Documentation: https://huggingface.co/docs/transformers
> - LangChain Documentation: https://python.langchain.com/docs/
