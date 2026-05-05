# 阶段五：Transformer 深入剖析

> **目标**：从零实现一个完整的、生产级 Transformer，理解每个组件的数学和工程细节  
> **时长**：6-8 周（全职）  
> **核心产出**：一个不依赖任何框架的完整 Transformer 实现

---

## 🏗️ Transformer 全景图

```
Transformer Decoder-only (LLM 标配)
├── Token Embedding
├── Position Encoding (RoPE / ALiBi)
├── LayerNorm (Pre-LN)
├── Self-Attention
│   ├── QKV Projection
│   ├── Multi-Head Attention (MHA)
│   ├── Grouped-Query Attention (GQA) ← 现代 LLM 标配
│   └── Attention Mask
├── Feed-Forward Network (FFN)
│   ├── SwiGLU ← 现代 LLM 标配
│   └── Gated Linear Unit
├── Residual Connection
├── Dropout
└── Output Projection (unembedding)
```

---

## 2.1 完整 Transformer 从零实现

### 2.1.1 基础组件

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PreLayerNorm(nn.Module):
    """Pre-LayerNorm（现代 LLM 标配，优于 Post-LN）
    
    Post-LN:  y = LN(x + layer(x))    ← 训练不稳定，需要 warmup
    Pre-LN:   y = x + layer(LN(x))    ← 训练稳定，梯度更好
    """
    def __init__(self, dim):
        super().__init__()
        self.ln = nn.LayerNorm(dim, eps=1e-5)
    
    def forward(self, x):
        return x + self.ln(x)

class SwiGLU(nn.Module):
    """SwiGLU — 现代 LLM 的 FFN 激活函数
    
    GLU:  FFN(x) = (xW + b) ⊗ σ(xV + c)  （σ = sigmoid）
    SwiGLU: FFN(x) = (xW + b) ⊗ SiLU(xV + c)  （SiLU = x * sigmoid(x)）
    
    为什么 SwiGLU 优于 ReLU：
    1. 非单调激活，表达能力更强
    2. 平滑梯度，训练更稳定
    3. LLaMA、PaLM、Mixtral 等所有现代 LLM 都使用 SwiGLU
    """
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)  # gate
        self.w3 = nn.Linear(d_model, d_ff, bias=False)  # up
        self.w2 = nn.Linear(d_ff, d_model, bias=False)  # down
    
    def forward(self, x):
        # SwiGLU: w2(silu(w1(x)) * w3(x))
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class MultiQueryAttention(nn.Module):
    """Multi-Query Attention (MQA) — 推理最快的注意力变体
    
    MHA:    Q: n_heads×d, K: n_heads×d, V: n_heads×d
    GQA:    Q: n_heads×d, K: n_groups×d, V: n_groups×d  (n_groups << n_heads)
    MQA:    Q: n_heads×d, K: 1×d,    V: 1×d              (n_groups = 1)
    
    优势：KV Cache 大小减少 n_groups 倍，推理速度显著提升
    劣势：表达能力略有下降（通过增加训练数据弥补）
    """
    def __init__(self, d_model, n_heads, n_kv_heads=None):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        self.head_dim = d_model // n_heads
        
        # QKV 投影
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        
        # Output projection
        self.wo = nn.Linear(d_model, d_model, bias=False)
    
    def forward(self, x, mask=None):
        bsz, seq_len, _ = x.shape
        
        # QKV 投影
        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        
        # 扩展 KV heads 以匹配 Q heads（GQA）
        if self.n_heads != self.n_kv_heads:
            repeats = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(repeats, dim=2)
            v = v.repeat_interleave(repeats, dim=2)
        
        q = q.transpose(1, 2)  # (bsz, n_heads, seq_len, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # Attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        
        output = torch.matmul(attn, v)
        output = output.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        
        return self.wo(output)
```

### 2.1.2 RoPE 位置编码

```python
class RoPE(nn.Module):
    """Rotary Positional Embedding (RoPE)
    
    核心思想：将位置信息注入到 Q 和 K 的旋转中，而非直接加到 token embedding 上
    
    数学推导：
    对于每个 head 的每两个维度 (x_{2i}, x_{2i+1})：
    
    RoPE(x, θ) = [cos(mθ)  -sin(mθ)] [x_{2i}]
                 [sin(mθ)   cos(mθ)] [x_{2i+1}]
    
    其中 m 是位置索引，θ 是频率向量
    
    关键性质：
    1. 相对位置编码：Q(m)·K(m+n) 只依赖于相对位置 n
    2. 外推性好：比正弦位置编码更好地处理训练外长度
    3. 与注意力机制天然兼容
    """
    def __init__(self, dim, base=10000, max_seq_len=4096):
        super().__init__()
        self.dim = dim
        self.base = base
        self.max_seq_len = max_seq_len
        
        # 预计算频率
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        
        # 预计算 RoPE 矩阵
        self._build_rope_matrix(max_seq_len)
    
    def _build_rope_matrix(self, seq_len):
        """构建 RoPE 旋转矩阵"""
        t = torch.arange(seq_len).float()
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, dim/2)
        
        # 构建完整的旋转矩阵
        emb = torch.cat((freqs, freqs), dim=-1)  # (seq_len, dim)
        cos = emb.cos()
        sin = emb.sin()
        
        self.register_buffer('cos', cos.unsqueeze(0).unsqueeze(0))  # (1, 1, seq_len, dim)
        self.register_buffer('sin', sin.unsqueeze(0).unsqueeze(0))
    
    def apply_rope(self, x, pos=0):
        """对输入张量应用 RoPE"""
        x_rot = x.clone()
        half_dim = self.dim // 2
        
        x_even = x_rot[..., 0::2]
        x_odd = x_rot[..., 1::2]
        
        cos = self.cos[:, :, pos:pos+x.shape[-2], :half_dim]
        sin = self.sin[:, :, pos:pos+x.shape[-2], :half_dim]
        
        output = torch.cat([
            x_even * cos - x_odd * sin,
            x_odd * cos + x_even * sin,
        ], dim=-1)
        
        return output

    def extend_rope(self, new_seq_len):
        """动态扩展 RoPE 到更长的序列"""
        if new_seq_len > self.max_seq_len:
            self._build_rope_matrix(new_seq_len)
            self.max_seq_len = new_seq_len
```

### 2.1.3 完整 Transformer Block

```python
class TransformerBlock(nn.Module):
    """完整的 Transformer Decoder Block
    
    架构顺序（LLaMA 风格）：
    x → Pre-LN → Self-Attention → Add → Pre-LN → SwiGLU → Add → output
    
    每个子层都有独立的 LayerNorm（Pre-LN）
    """
    def __init__(self, d_model, n_heads, n_kv_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiQueryAttention(d_model, n_heads, n_kv_heads)
        self.ffn = SwiGLU(d_model, d_ff)
        self.norm1 = PreLayerNorm(d_model)
        self.norm2 = PreLayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        # Self-Attention 子层
        h = self.norm1(x)
        h = self.attn(h, mask)
        h = self.dropout(h)
        x = x + h
        
        # FFN 子层
        h = self.norm2(x)
        h = self.ffn(h)
        h = self.dropout(h)
        x = x + h
        
        return x

class FullTransformer(nn.Module):
    """完整的 Transformer（Decoder-only，LLM 架构）
    
    参数量估算：
    - Embedding: vocab_size × d_model
    - Attention: 4 × d_model²（QKV + output projection）
    - FFN: 8 × d_model²（SwiGLU 有 3 个线性层，2/3 缩放）
    - Total ≈ 12 × d_model²（不含 embedding）
    
    以 LLaMA-7B 为例：
    d_model = 4096 → 12 × 4096² ≈ 200M 参数/层 → 32 层 ≈ 6.4B（加上 embedding 和头 ≈ 7B）
    """
    def __init__(self, vocab_size, d_model, n_layers, n_heads, n_kv_heads, 
                 d_ff, max_seq_len=4096, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        
        # Token embedding
        self.embed = nn.Embedding(vocab_size, d_model)
        
        # Transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, n_kv_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
        # Output projection（共享 embedding 权重）
        self.norm = nn.LayerNorm(d_model, eps=1e-5)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        
        # 权重共享
        self.head.weight = self.embed.weight
        
        # RoPE
        self.rope = RoPE(d_model, base=10000, max_seq_len=max_seq_len)
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        """Xavier 初始化（embedding 用标准差 1/sqrt(d_model)）"""
        with torch.no_grad():
            self.embed.weight.normal_(mean=0.0, std=1/math.sqrt(self.d_model))
            for name, param in self.named_parameters():
                if 'weight' in name and 'embed' not in name and 'head' not in name:
                    param.normal_(mean=0.0, std=0.02)
                elif 'bias' in name:
                    param.zero_()
    
    def forward(self, input_ids, positions=None):
        """
        input_ids: (batch_size, seq_len) — token IDs
        positions: (batch_size, seq_len) — 位置索引（支持 KV Cache）
        """
        bsz, seq_len = input_ids.shape
        
        # Token embedding
        x = self.embed(input_ids)
        
        # 因果掩码
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device)) \
                      .view(1, 1, seq_len, seq_len)
        
        # Transformer layers
        for layer in self.layers:
            x = layer(x, causal_mask)
        
        # Output
        x = self.norm(x)
        logits = self.head(x)
        
        return logits  # (batch_size, seq_len, vocab_size)
    
    def estimate_params(self):
        """估算模型参数量"""
        total = 0
        for p in self.parameters():
            total += p.numel()
        return total
```

---

## 2.2 现代 Transformer 变体对比

| 特性 | MHA | GQA | MQA |
|------|-----|-----|-----|
| KV heads | n_heads | n_groups (4-8) | 1 |
| KV Cache 大小 | O(n_heads × d) | O(n_groups × d) | O(d) |
| 推理速度 | 基准 | 快 2-3x | 快 5-10x |
| 训练数据需求 | 基准 | +10-20% | +30-50% |
| 代表模型 | GPT-2, LLaMA-1 | LLaMA-2, Mistral | Perplexity, Grok |

| FFN 激活 | 公式 | 代表模型 |
|---------|------|---------|
| ReLU | max(0, x) | BERT, GPT-2 |
| GeLU | x·Φ(x) | GPT-3, BERT |
| SiLU | x·sigmoid(x) | PaLM |
| **SwiGLU** | w2(silu(w1x)×w3x) | **LLaMA, Mistral, Mixtral** |

---

## 2.3 FlashAttention 原理

```python
"""
FlashAttention 核心思想：I/O 感知的精确 Attention

传统 Attention 的问题：
1. HBM（高带宽内存）访问 O(n²d) 次 — 远大于计算量 O(n²d)
2. softmax 需要完整矩阵，无法并行

FlashAttention 的优化：
1. 分块计算（Tiling）：将矩阵分块，逐块计算
2. 在线 Softmax（Online Softmax）：不需要完整矩阵就能计算 softmax
3. 减少 HBM 访问：只读写 O(nd) 次，而非 O(n²d) 次

理论加速：O(n²d) → O(nd)，实际加速 4-8x
"""

# 伪代码：FlashAttention 核心循环
def flash_attention(Q, K, V, block_size):
    """
    Q, K, V 形状: (batch, heads, seq_len, head_dim)
    
    核心思想：分块计算，逐块更新 softmax 的统计量
    """
    # 1. 将 K, V 分块
    K_blocks = split_into_blocks(K, block_size)
    V_blocks = split_into_blocks(V, block_size)
    
    # 2. 逐块计算，维护在线 softmax 统计量
    for k_block, v_block in zip(K_blocks, V_blocks):
        # 计算当前块的 attention scores
        scores = Q @ k_block.T / sqrt(d)
        
        # 在线 softmax：增量更新 max 和 sum
        new_max = max(current_max, scores.max())
        new_sum = exp(current_max - new_max) * current_sum + exp(scores - new_max)
        
        # 更新输出
        output = (output * exp(current_max - new_max) + softmax(scores - new_max) @ v_block)
        current_sum = new_sum
        current_max = new_max
    
    return output / current_sum
```

---

## 📋 阶段学习清单

### 从零实现
- [ ] LayerNorm（含数值稳定）
- [ ] SwiGLU FFN
- [ ] MultiQueryAttention（含 GQA）
- [ ] RoPE 位置编码（含动态扩展）
- [ ] 完整 Transformer Block
- [ ] 完整 Transformer（含权重初始化）
- [ ] FlashAttention 伪代码实现

### 论文精读
- [ ] Attention Is All You Need (2017) — 原始 Transformer
- [ ] RoPE (2021) — 旋转位置编码
- [ ] GQA (2023) — 分组查询注意力
- [ ] FlashAttention (2022) — I/O 感知的精确 Attention
- [ ] LLaMA (2023) — 现代 Transformer 设计实践

### 综合项目
- [ ] **项目**：从零实现一个完整的 Transformer，在 WikiText-2 上训练到合理困惑度
- [ ] **项目**：对比 MHA/GQA/MQA 在推理速度和生成质量上的差异

---

## 📊 阶段评估

### 理论测试
1. 推导 RoPE 的相对位置编码性质：Q(m)·K(m+n) 只依赖于 n
2. 分析 SwiGLU 相比 ReLU 为什么在现代 LLM 中表现更好
3. 解释为什么 Pre-LN 比 Post-LN 训练更稳定

### 代码测试
```python
# 1. 实现完整的 Transformer Block（含 RoPE + GQA + SwiGLU）
# 2. 验证 RoPE 的相对位置性质
# 3. 对比 MHA/GQA/MQA 的推理速度和内存占用
# 4. 实现 FlashAttention 的分块计算逻辑
```

### 项目评审
- 从零实现代码的完整性和正确性
- 与 PyTorch 原生实现的数值一致性（误差 < 1e-5）
- 性能基准对比

---

## ⚠️ 常见误区

1. ❌ **只读 HuggingFace 代码不手写**：框架代码抽象层次太高，手写一遍才能理解
2. ❌ **忽视 RoPE**：位置编码是 LLM 处理长文本的关键，RoPE 是现代标配
3. ❌ **不用 SwiGLU**：所有现代 LLM 都使用 SwiGLU，它不是可选的
4. ❌ **不分析参数量**：不知道模型有多少参数，就无法合理分配硬件资源

---

## 🎯 下一步

完成本阶段后，进入 [阶段六：LLM 预训练](../06-llm-pretraining/README.md)

---

> **参考来源**：本阶段基于 LLaMA、Mistral、Mixtral 的架构设计，结合 PyTorch 源码和 FlashAttention 论文深度定制。
- [ ]