# 阶段六：LLM 预训练

> **目标**：从零搭建预训练流水线，训练一个能生成连贯文本的 LLM  
> **时长**：6-8 周（全职）  
> **核心产出**：一个完整可运行的预训练 pipeline，训练一个 100M-1B 参数的小模型

---

## 🏗️ 预训练全景

```
预训练流水线
├── 数据收集
│   ├── 爬虫 / API / 开源数据集
│   ├── 去重 / 过滤 / 分类
│   └── Tokenization → 二进制文件
├── 训练循环
│   ├── 分布式数据并行 (DDP)
│   ├── 梯度累积
│   ├── 学习率调度 (warmup + cosine)
│   ├── CheckPoint 管理
│   └── 日志和监控
├── 评估
│   ├── 困惑度 (Perplexity)
│   ├── 下游任务零样本性能
│   └── 生成质量人工评估
└── 推理
    ├── 自回归生成
    ├── 采样策略 (top-k / top-p / temperature)
    └── 早停和截断
```

---

## 3.1 数据流水线

### 3.1.1 数据收集与处理

```python
"""
LLM 数据流水线：从原始文本到训练数据

关键步骤：
1. 数据收集：多来源、多语言、多领域
2. 文本清洗：去 HTML、去 URL、标准化 Unicode
3. 质量过滤：长度过滤、重复检测、语言识别
4. 去重：精确去重 + 模糊去重 (MinHash/LSH)
5. Tokenization：将文本转为 token IDs
6. 打包：将 token IDs 打包为固定长度的训练样本
"""

import datasets
import numpy as np

def build_dataset_pipeline():
    """构建完整的预训练数据流水线"""
    
    # Step 1: 数据收集（多来源）
    # - 英文: C4, CommonCrawl, Wikipedia, Books, ArXiv
    # - 中文: 维基百科、百度百科、CNText、RefCrawl
    # - 代码: The Stack, CodeParrot
    # - 对话：Dolly, OpenOrca, UltraChat
    
    # Step 2: 文本清洗
    def clean_text(text: str) -> str:
        """文本清洗 pipeline"""
        import re
        # 去 HTML 标签
        text = re.sub(r'<[^>]+>', '', text)
        # 去 URL
        text = re.sub(r'http\S+|www\.\S+', '', text)
        # 去邮箱
        text = re.sub(r'\S+@\S+', '', text)
        # 标准化 Unicode
        text = text.encode('utf-8', 'ignore').decode('utf-8')
        # 去多余空白
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    # Step 3: 质量过滤
    def filter_quality(text: str) -> bool:
        """基于启发式的文本质量过滤"""
        # 长度过滤
        if len(text) < 50 or len(text) > 10000:
            return False
        # 空白比例
        if sum(c.isspace() for c in text) / max(len(text), 1) > 0.5:
            return False
        # 特殊字符比例
        special = sum(1 for c in text if not c.isalnum() and not c.isspace() and c not in '.,!?;:()[]{}"\'-')
        if special / max(len(text), 1) > 0.3:
            return False
        return True
    
    # Step 4: 去重（精确去重）
    def exact_dedup(documents):
        """精确去重：使用 set 去重"""
        seen = set()
        unique = []
        for doc in documents:
            if doc not in seen:
                seen.add(doc)
                unique.append(doc)
        return unique
    
    # Step 5: Tokenization（使用训练的 tokenizer）
    # 详见阶段四
    # tokenizer = SentencePieceTokenizer(vocab_size=32000)
    # tokenized = tokenizer.encode_batch(cleaned_documents)
    
    # Step 6: 打包为训练样本
    def pack_into_samples(token_ids, seq_length=1024):
        """将 token IDs 打包为固定长度的训练样本"""
        samples = []
        # 简单打包：直接切分
        for i in range(0, len(token_ids) - seq_length, seq_length):
            samples.append(token_ids[i:i + seq_length])
        # 处理剩余部分
        remaining = len(token_ids) % seq_length
        if remaining >= seq_length // 2:  # 如果剩余超过一半，也作为一个样本
            samples.append(token_ids[-seq_length:])
        return np.array(samples, dtype=np.int32)

"""
数据集推荐：

预训练数据配比（参考 LLaMA）：
- C4 (CommonCrawl): 300B tokens — 通用网页
- Wikipedia: 30B tokens — 高质量百科
- Books: 60B tokens — 长文本、文学
- ArXiv: 15B tokens — 学术、技术
- CommonCrawl: 60B tokens — 实时网页

中文预训练数据：
- 维基百科中文: 高质量百科
- CNText: 中文新闻、百科
- RefCrawl: 中文网页
- 中文书籍: 文学、技术
- 中文代码: CodeParrot Chinese subset
"""
```

### 3.1.2 数据格式与存储

```python
"""
训练数据存储格式：

1. 原始文本 → .txt（预处理）
2. Tokenized → .bin（二进制，每个 token 为 uint16/uint32）
3. 索引文件 → .idx（记录每个样本的起始位置）

优势：
- 二进制格式读取速度比 JSON/Parquet 快 10-100x
- 支持 mmap，避免将整个数据集加载到内存
- 与 PyTorch DataLoader 无缝集成
"""

import mmap
import struct

class BinaryDataset:
    """二进制数据集，支持 mmap 高效读取"""
    
    def __init__(self, bin_path, idx_path, dtype=np.uint16):
        self.dtype = dtype
        self.itemsize = struct.calcsize(f'={dtype.__name__[1:]}')
        
        # mmap 二进制文件
        self.bin_file = open(bin_path, 'rb')
        self.bin_mmap = mmap.mmap(self.bin_file.fileno(), 0, access=mmap.ACCESS_READ)
        
        # 读取索引
        self.idx_file = open(idx_path, 'rb')
        self.idx_data = np.fromfile(idx_path, dtype=np.uint64)
        
        self.n_samples = len(self.idx_data) - 1
    
    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, idx):
        start = self.idx_data[idx]
        end = self.idx_data[idx + 1]
        data = self.bin_mmap[start:end]
        return np.frombuffer(data, dtype=self.dtype)
    
    def close(self):
        self.bin_mmap.close()
        self.bin_file.close()
        self.idx_file.close()
```

---

## 3.2 训练循环

### 3.2.1 核心训练循环

```python
"""
LLM 训练循环（简化版，单 GPU）

关键组件：
1. 数据加载（mmap 二进制文件）
2. 前向传播（计算交叉熵损失）
3. 反向传播（自动微分）
4. 梯度裁剪（防止梯度爆炸）
5. 优化器更新（AdamW）
6. 学习率调度（warmup + cosine）
7. CheckPoint 保存
8. 日志和监控
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

class TrainConfig:
    """训练配置"""
    batch_size: int = 32
    seq_length: int = 1024
    max_epochs: int = 3
    warmup_steps: int = 2000
    total_steps: int = 100000
    base_lr: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    lr: float = 3e-4  # 当前学习率
    beta1: float = 0.9
    beta2: float = 0.95  # LLM 常用 0.95（而非 Adam 默认的 0.999）
    eps: float = 1e-8

def cosine_lr_scheduler(step, warmup_steps, total_steps, base_lr):
    """Cosine decay with warmup"""
    if step < warmup_steps:
        return base_lr * step / warmup_steps
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))

class LLMTrainer:
    """LLM 预训练器"""
    
    def __init__(self, model, config: TrainConfig, optimizer, device):
        self.model = model
        self.config = config
        self.optimizer = optimizer
        self.device = device
        self.step = 0
        self.global_step = 0
    
    def train_step(self, input_ids, labels):
        """单次训练步骤"""
        # 前向传播
        logits = self.model(input_ids)  # (batch, seq_len, vocab_size)
        
        # 计算损失（shift：预测下一个 token）
        # logits: (batch, seq_len, vocab_size) → 预测位置 1..seq_len
        # labels: (batch, seq_len) → 真实 token
        shift_logits = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))
        shift_labels = labels[:, 1:].contiguous().view(-1)
        
        loss = F.cross_entropy(shift_logits, shift_labels)
        
        # 反向传播
        self.optimizer.zero_grad(set_to_none=True)  # set_to_none=True 更省内存
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        
        # 优化器更新
        self.optimizer.step()
        
        # 学习率调度
        self.config.lr = cosine_lr_scheduler(
            self.global_step, 
            self.config.warmup_steps, 
            self.config.total_steps, 
            self.config.base_lr
        )
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.config.lr
        
        self.global_step += 1
        
        return loss.item()
    
    def save_checkpoint(self, path):
        """保存 CheckPoint"""
        torch.save({
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
        }, path)
    
    def load_checkpoint(self, path):
        """加载 CheckPoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.global_step = checkpoint['global_step']
        self.config = checkpoint['config']

"""
训练超参数参考（LLaMA-7B）：

基础配置：
- batch_size: 2M tokens（4xA100-80GB × 2048 seq × gradient_accum=128）
- seq_length: 2048
- learning_rate: 3e-4
- warmup_steps: 2000
- weight_decay: 0.1
- beta2: 0.95（LLM 专用）
- grad_clip: 1.0
- 训练数据: 1.4T tokens

关键超参数选择理由：
1. beta2=0.95 而非 0.999：LLM 训练需要更快的二阶矩衰减，更适应非平稳梯度
2. weight_decay=0.1：大模型需要更强的正则化
3. grad_clip=1.0：防止梯度爆炸，LLM 训练中最常见的崩溃原因
4. warmup=2000 steps：初期梯度不稳定，需要 warmup
"""
```

### 3.2.2 评估与监控

```python
"""
预训练评估指标：

1. 困惑度 (Perplexity) = exp(cross_entropy_loss)
   - 越低越好，但绝对值意义不大（取决于数据分布）
   - 关注趋势：训练过程中 PP 应该持续下降

2. 生成质量评估（定期采样生成）：
   - 人工评估：连贯性、事实准确性、多样性
   - 自动评估：BLEU/ROUGE（有限参考）

3. 训练健康检查：
   - 梯度范数分布
   - 学习率当前值
   - 损失平滑曲线
   - NaN/Inf 检测
"""

def evaluate_perplexity(model, eval_data, device):
    """计算验证集困惑度"""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    
    with torch.no_grad():
        for batch in eval_data:
            input_ids, labels = batch[0].to(device), batch[1].to(device)
            logits = model(input_ids)
            shift_logits = logits[:, :-1, :].view(-1, logits.size(-1))
            shift_labels = labels[:, 1:].view(-1)
            loss = F.cross_entropy(shift_logits, shift_labels)
            total_loss += loss.item() * labels.size(1)
            total_tokens += labels.size(1)
    
    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity

def check_training_health(model):
    """检查训练健康状态"""
    health = {}
    total_norm = 0.0
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.data.norm(2).item()
            total_norm += grad_norm ** 2
            if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                health[f'{name}_grad_nan_inf'] = True
    
    health['total_grad_norm'] = math.sqrt(total_norm)
    return health
```

---

## 3.3 完整训练脚本

```python
"""
完整的预训练脚本（简化版）

使用方式：
python train.py \
    --model_config d_model=512 n_layers=8 n_heads=8 vocab_size=32000 \
    --train_data train.bin --eval_data eval.bin \
    --batch_size 64 --seq_length 1024 \
    --output_dir checkpoints/
"""

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

def main():
    # 1. 初始化模型
    config = TrainConfig(...)
    model = FullTransformer(vocab_size=32000, d_model=512, n_layers=8, ...)
    model = model.to(device)
    
    # 2. 初始化优化器（区分 bias/weight 的 weight_decay）
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    no_decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim <= 1]
    optimizer = torch.optim.AdamW([
        {'params': decay_params, 'weight_decay': config.weight_decay},
        {'params': no_decay_params, 'weight_decay': 0.0},
    ], lr=config.base_lr, betas=(config.beta1, config.beta2))
    
    # 3. 训练循环
    trainer = LLMTrainer(model, config, optimizer, device)
    
    for epoch in range(config.max_epochs):
        model.train()
        for batch in train_dataloader:
            input_ids, labels = batch[0].to(device), batch[1].to(device)
            loss = trainer.train_step(input_ids, labels)
            
            # 日志
            if trainer.global_step % 100 == 0:
                print(f"Step {trainer.global_step} | Loss: {loss:.4f} | "
                      f"LR: {config.lr:.2e} | PP: {math.exp(loss):.2f}")
            
            # CheckPoint
            if trainer.global_step % 5000 == 0:
                trainer.save_checkpoint(f"checkpoint_step_{trainer.global_step}.pt")
            
            # 评估
            if trainer.global_step % 1000 == 0:
                eval_loss, eval_pp = evaluate_perplexity(model, eval_data, device)
                print(f"Step {trainer.global_step} | Eval Loss: {eval_loss:.4f} | "
                      f"Eval PP: {eval_pp:.2f}")

if __name__ == '__main__':
    main()
```

---

## 📋 阶段学习清单

### 从零实现
- [ ] 文本清洗 pipeline（去 HTML、URL、标准化）
- [ ] 数据去重（精确去重 + MinHash 模糊去重）
- [ ] 二进制数据集（mmap 高效读取）
- [ ] 训练循环（含梯度裁剪、学习率调度）
- [ ] CheckPoint 管理（断点续训）
- [ ] 困惑度评估
- [ ] 训练健康检查

### 论文精读
- [ ] BLOOM (2023) — 大规模预训练实践
- [ ] LLaMA (2023) — 预训练超参数总结

### 综合项目
- [ ] **项目**：在 WikiText-2 上预训练一个 100M 参数的 Transformer
- [ ] **项目**：对比不同数据配比和超参数对困惑度的影响

---

## 📊 阶段评估

### 理论测试
1. 解释为什么 LLM 训练使用 beta2=0.95 而非 Adam 默认的 0.999
2. 推导困惑度与交叉熵损失的关系
3. 分析为什么需要梯度裁剪，裁剪值如何选择

### 代码测试
```python
# 1. 实现完整的训练循环（含 warmup + cosine + grad_clip）
# 2. 实现二进制数据集的高效读取
# 3. 实现 CheckPoint 的保存和加载
# 4. 实现困惑度评估
```

---

## ⚠️ 常见误区

1. ❌ **只用 HuggingFace Trainer**：Trainer 很 convenient，但不知道它做了什么
2. ❌ **忽视数据质量**：LLM 的性能 80% 取决于数据，而非架构
3. ❌ **不监控梯度**：梯度爆炸是 LLM 训练崩溃的最常见原因
4. ❌ **小模型直接上大 lr**：小模型需要更小的学习率和更长的 warmup

---

## 🎯 下一步

完成本阶段后，进入 [阶段七：微调技术](../07-finetuning/README.md)

---

> **参考来源**：本阶段基于 LLaMA、BLOOM、GPT-NeoX 的预训练实践，结合 PyTorch 和 fairseq 源码深度定制。