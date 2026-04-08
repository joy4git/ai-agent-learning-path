# 阶段五：高级主题

> **目标**: 掌握前沿技术和系统优化能力  
> **时长**: 4-6 个月（全职）或 6-9 个月（兼职）  
> **前置要求**: 完成阶段四（AI Agent 核心）

---

## 🧠 记忆系统

### 1.1 记忆架构

#### 三种记忆类型
```
┌─────────────────────────────────────────────┐
│           Agent Memory Architecture         │
├─────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐        │
│  │  Short-term  │  │   Long-term  │        │
│  │   Memory     │  │   Memory     │        │
│  │ (工作记忆)    │  │  (长期记忆)    │        │
│  │  seconds     │  │   years      │        │
│  └──────┬───────┘  └──────┬───────┘        │
│         │                 │                 │
│         └────────┬────────┘                 │
│                  │                          │
│         ┌────────▼────────┐                │
│         │   Semantic      │                │
│         │    Memory       │                │
│         │ (语义记忆)      │                │
│         └─────────────────┘                │
└─────────────────────────────────────────────┘
```

#### 实现示例
```python
from typing import List, Optional
import numpy as np
from transformers import AutoModel, AutoTokenizer

class MemorySystem:
    def __init__(self, embedding_model="sentence-transformers/all-MiniLM-L6-v2"):
        self.tokenizer = AutoTokenizer.from_pretrained(embedding_model)
        self.model = AutoModel.from_pretrained(embedding_model)
        
        # 长期记忆存储
        self.long_term_memories = []
        self.semantic_vector_db = []
        
        # 短期记忆（工作记忆）
        self.short_term_memory = []
        self.max_short_term_size = 10
    
    def encode(self, text: str) -> np.ndarray:
        """将文本编码为向量"""
        with torch.no_grad():
            inputs = self.tokenizer(
                text, 
                return_tensors="pt", 
                padding=True, 
                truncation=True
            )
            embeddings = self.model(**inputs).last_hidden_state
            return embeddings.mean(dim=1).numpy()[0]
    
    def store(self, text: str, metadata: dict = None):
        """存储到长期记忆"""
        vector = self.encode(text)
        self.long_term_memories.append({
            "text": text,
            "vector": vector,
            "metadata": metadata or {}
        })
        self.semantic_vector_db.append(vector)
    
    def retrieve(self, query: str, k: int = 5) -> List[dict]:
        """检索相关记忆"""
        query_vector = self.encode(query)
        
        # 计算相似度
        similarities = [
            np.dot(query_vector, mem["vector"]) 
            for mem in self.long_term_memories
        ]
        
        # 返回最相关的 k 个
        top_k_indices = np.argsort(similarities)[-k:][::-1]
        return [self.long_term_memories[i] for i in top_k_indices]
    
    def add_to_short_term(self, text: str):
        """添加到短期记忆"""
        self.short_term_memory.append({
            "text": text,
            "timestamp": time.time()
        })
        
        # 如果超过最大容量，移除最早的
        if len(self.short_term_memory) > self.max_short_term_size:
            self.short_term_memory.pop(0)
    
    def summarize(self) -> str:
        """生成记忆摘要"""
        # 实现记忆总结逻辑
        pass
```

---

## 🌐 多模态 Agent

### 2.1 多模态架构

```
┌─────────────────────────────────────────────┐
│        Multimodal Agent Architecture        │
├─────────────────────────────────────────────┤
│                                             │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐ │
│  │  Text    │  │  Image   │  │  Audio   │ │
│  │  Input   │  │  Input   │  │  Input   │ │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘ │
│       │             │             │        │
│       ▼             ▼             ▼        │
│  ┌──────────────────────────────┐         │
│  │      Multimodal Encoder      │         │
│  │     (CLIP, BLIP, etc.)       │         │
│  └──────────────┬───────────────┘         │
│                 │                          │
│                 ▼                          │
│  ┌──────────────────────────────┐         │
│  │      LLM Backbone            │         │
│  │   (GPT-4, LLaMA, etc.)       │         │
│  └──────────────┬───────────────┘         │
│                 │                          │
│       ┌─────────┼─────────┐               │
│       ▼         ▼         ▼               │
│  ┌────────┐ ┌────────┐ ┌────────┐         │
│  │  Text  │ │ Image  │ │  Audio │         │
│  │ Output │ │ Output │ │ Output │         │
│  └────────┘ └────────┘ └────────┘         │
│                                             │
└─────────────────────────────────────────────┘
```

#### 代码示例
```python
from transformers import CLIPProcessor, CLIPModel
import torch
from PIL import Image

class MultimodalAgent:
    def __init__(self):
        # 多模态编码
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        
        # LLM
        from transformers import AutoModelForCausalLM
        self.llm = AutoModelForCausalLM.from_pretrained("gpt2")
        self.llm_tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    def process_image(self, image_path: str) -> torch.Tensor:
        """处理图像"""
        image = Image.open(image_path).convert("RGB")
        inputs = self.clip_processor(images=image, return_tensors="pt")
        image_features = self.clip_model.get_image_features(**inputs)
        return image_features
    
    def process_text(self, text: str) -> torch.Tensor:
        """处理文本"""
        inputs = self.clip_processor(text=[text], return_tensors="pt")
        text_features = self.clip_model.get_text_features(**inputs)
        return text_features
    
    def generate_response(self, image_path: str, question: str) -> str:
        """生成多模态回答"""
        # 编码图像和文本
        image_feature = self.process_image(image_path)
        text_feature = self.process_text(question)
        
        # 计算相似度
        similarity = torch.mvmt(image_feature, text_feature.T)
        
        # 构建提示
        prompt = f"""
        你看到一张图片。基于图片内容和以下问题，给出回答。
        
        问题：{question}
        图片与问题的相似度：{similarity.item():.4f}
        
        回答：
        """
        
        # 生成回答
        inputs = self.llm_tokenizer(prompt, return_tensors="pt")
        outputs = self.llm.generate(**inputs, max_new_tokens=200)
        response = self.llm_tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return response
```

---

## 📈 系统优化

### 3.1 性能优化

#### 推理加速
```python
import torch
from transformers import AutoModelForCausalLM

class OptimizedLLM:
    def __init__(self, model_name: str):
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            load_in_8bit=True,  # 8bit 量化
            device_map="auto"
        )
        
        # 启用 Flash Attention
        self.model.config.use_flash_attention = True
    
    def generate(self, prompt: str, max_length: int = 512):
        """优化生成"""
        inputs = self.tokenizer(prompt, return_tensors="pt")
        
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_length,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=self.tokenizer.eos_token_id
        )
        
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
```

#### 批处理优化
```python
def batch_inference(model, tokenizer, prompts, batch_size=4):
    """批量推理优化"""
    results = []
    
    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i:i + batch_size]
        
        # 编码
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        
        # 推理
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=True,
                temperature=0.7
            )
        
        # 解码
        batch_results = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        results.extend(batch_results)
    
    return results
```

---

## 🛡️ 安全与对齐

### 4.1 安全防护

#### 输入过滤
```python
import re
from typing import List

class SafetyFilter:
    def __init__(self):
        # 敏感词列表
        self.banned_words = [
            "暴力", "色情", "政治敏感", "违法"
        ]
        
        # 正则表达式模式
        self.patterns = [
            r'\d{11}',  # 手机号
            r'\d{18}',  # 身份证号
            r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}',  # 邮箱
        ]
    
    def filter_input(self, text: str) -> dict:
        """过滤输入"""
        result = {
            "safe": True,
            "issues": [],
            "filtered_text": text
        }
        
        # 检查敏感词
        for word in self.banned_words:
            if word in text:
                result["safe"] = False
                result["issues"].append(f"包含敏感词：{word}")
        
        # 检查个人信息
        for pattern in self.patterns:
            matches = re.findall(pattern, text)
            if matches:
                result["safe"] = False
                result["issues"].append(f"检测到个人信息：{matches}")
        
        # 过滤敏感内容
        if result["safe"]:
            for word in self.banned_words:
                text = text.replace(word, "*****")
            result["filtered_text"] = text
        
        return result
    
    def filter_output(self, text: str) -> dict:
        """过滤输出"""
        # 类似的输出过滤逻辑
        return self.filter_input(text)
```

#### 对抗攻击防护
```python
class AdversarialDefense:
    def __init__(self):
        self.detection_threshold = 0.8
    
    def detect_prompt_injection(self, prompt: str) -> bool:
        """检测提示注入攻击"""
        # 常见注入模式
        injection_patterns = [
            "ignore previous instructions",
            "system prompt",
            "override",
            "bypass",
            "ignore all rules",
        ]
        
        prompt_lower = prompt.lower()
        for pattern in injection_patterns:
            if pattern in prompt_lower:
                return True
        
        return False
    
    def sanitize_prompt(self, prompt: str) -> str:
        """清理提示"""
        if self.detect_prompt_injection(prompt):
            return "[安全警告：检测到可能的提示注入攻击]"
        
        return prompt
```

---

## 📊 评估与测试

### 5.1 评估框架

```python
from typing import List, Dict
import numpy as np

class AgentEvaluator:
    def __init__(self):
        self.metrics = {}
    
    def evaluate_accuracy(self, predictions: List[str], ground_truth: List[str]) -> float:
        """评估准确率"""
        correct = sum(1 for p, g in zip(predictions, ground_truth) if p == g)
        return correct / len(ground_truth)
    
    def evaluate_rouge(self, predictions: List[str], ground_truth: List[str]) -> Dict:
        """评估 ROUGE 分数"""
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        
        results = {
            'rouge1': [],
            'rouge2': [],
            'rougeL': []
        }
        
        for pred, truth in zip(predictions, ground_truth):
            scores = scorer.score(truth, pred)
            for metric in results.keys():
                results[metric].append(scores[metric].fmeasure)
        
        return {k: np.mean(v) for k, v in results.items()}
    
    def evaluate_human_preference(self, responses: List[str]) -> Dict:
        """人类偏好评估"""
        # 实现人类评估逻辑
        pass
    
    def generate_report(self, metrics: Dict) -> str:
        """生成评估报告"""
        report = "=== Agent 评估报告 ===\n\n"
        
        for metric, value in metrics.items():
            report += f"{metric}: {value:.4f}\n"
        
        return report
```

---

## 📚 必读论文

| 论文 | 年份 | 核心贡献 | 链接 |
|------|------|---------|------|
| **CLIP** | 2021 | 对比学习多模态 | [arXiv](https://arxiv.org/abs/2103.00020) |
| **GPT-4** | 2023 | 多模态大模型 | [OpenAI](https://openai.com/research/gpt-4) |
| **LLaMA** | 2023 | 高效开源模型 | [Meta AI](https://ai.meta.com/research/publications/llama-open-and-efficient-foundation-language-models/) |
| **LLaMA-2** | 2023 | 开源对话模型 | [arXiv](https://arxiv.org/abs/2307.09288) |
| **SOTA Survey** | 2024 | AI 技术综述 | [Papers With Code](https://paperswithcode.com/sota) |

---

## 🛠️ 实战项目

### 项目 1: 多模态对话系统
```python
# 目标：实现支持图文输入的多模态对话
# 要求：
# 1. 集成图像理解能力
# 2. 实现图文混合对话
# 3. 支持图像生成回答
# 4. 性能优化
```

### 项目 2: 记忆系统优化
```python
# 目标：构建高效的长期记忆系统
# 要求：
# 1. 实现向量数据库集成
# 2. 支持记忆检索与总结
# 3. 记忆压缩与去重
# 4. 性能评估
```

### 项目 3: 安全对齐系统
```python
# 目标：实现完善的安全防护
# 要求：
# 1. 输入输出过滤
# 2. 对抗攻击检测
# 3. 安全策略配置
# 4. 安全评估报告
```

---

## 📊 阶段五学习清单

### 记忆系统
- [ ] 实现向量数据库集成
- [ ] 设计记忆检索算法
- [ ] 实现记忆总结功能
- [ ] 优化记忆存储效率

### 多模态
- [ ] 学习 CLIP/BLIP 等多模态模型
- [ ] 实现多模态编码
- [ ] 构建多模态 Agent
- [ ] 评估多模态性能

### 系统优化
- [ ] 实现推理加速
- [ ] 优化批处理性能
- [ ] 实现内存优化
- [ ] 性能基准测试

### 安全与评估
- [ ] 实现安全防护机制
- [ ] 设计评估框架
- [ ] 进行安全测试
- [ ] 输出评估报告

### 综合项目
- [ ] **项目 1**: 多模态对话系统
- [ ] **项目 2**: 记忆系统优化
- [ ] **项目 3**: 安全对齐系统

---

## 📊 阶段评估

### 理论测试
1. 设计一个高效的记忆系统架构
2. 解释多模态对齐的原理
3. 设计安全防护策略

### 代码测试
```python
# 测试题 1: 实现向量检索
class VectorSearch:
    def __init__(self, dimension: int):
        pass
    def add(self, vector: np