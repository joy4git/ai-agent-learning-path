# 阶段十：推理优化

> **目标**：掌握 LLM 推理的全套优化技术，实现高性能推理服务  
> **时长**：4-6 周（全职）  
> **核心产出**：实现一个带 KV Cache 的推理引擎，对比不同优化策略的性能

---

## 🏗️ 推理优化全景

```
LLM 推理优化栈
├── 算法层优化
│   ├── KV Cache（缓存注意力键值）⭐⭐⭐
│   ├── Speculative Decoding（推测解码）⭐⭐
│   └── Continuous Batching（连续批处理）⭐⭐⭐
├── 内存层优化
│   ├── PagedAttention（vLLM 核心）⭐⭐⭐
│   ├── Quantized KV Cache（INT8 KV）⭐⭐
│   └── Offloading（CPU/GPU 混合）⭐
├── 计算层优化
│   ├── AWQ/GPTQ 权重量化（INT4/INT8）⭐⭐⭐
│   ├── FlashAttention-2 ⭐⭐⭐
│   └── TensorRT-LLM 算子融合 ⭐⭐
└── 服务层优化
    ├── Tensor Parallelism（张量并行）⭐⭐
    ├── Request 调度 ⭐
    └── Streaming 输出 ⭐
```

---

## 5.1 KV Cache — 推理加速的核心

### 5.1.1 原理与实现

```python
"""
KV Cache 的核心思想：

自回归生成时，每个新 token 的注意力计算需要所有之前的 KV。
传统方法：每次都重新计算所有之前的 KV → O(n²) 复杂度
KV Cache：缓存之前的 KV，只计算当前 token 的 QKV → O(n) 复杂度

以 seq_len=1024 的生成任务为例：
- 无 KV Cache: 第 1024 个 token 需要计算 1024×1024 的 attention
- 有 KV Cache: 第 1024 个 token 只需要计算 1×1024 的 attention（Q 与缓存的 KV）

加速比：约 10-100x（取决于生成长度）

内存占用：
- KV Cache 大小 = 2 × batch_size × n_heads × head_dim × seq_len × 2(bytes for fp16)
- LLaMA-7B, batch=1, seq_len=2048: ~4GB（这是大模型推理内存的主要瓶颈）
"""

class KVCache:
    """动态 KV Cache（支持增量更新）"""
    
    def __init__(self, n_heads, head_dim, max_seq_len, dtype=torch.float16):
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.dtype = dtype
        
        # 预分配 KV 缓存（避免动态扩容）
        self.k_cache = torch.zeros(
            1, n_heads, max_seq_len, head_dim, 
            dtype=dtype
        )
        self.v_cache = torch.zeros(
            1, n_heads, max_seq_len, head_dim, 
            dtype=dtype
        )
        self.current_len = 0
    
    def update(self, k_new, v_new):
        """增量更新 KV Cache"""
        seq_len = k_new.size(2)
        
        # 写入缓存
        self.k_cache[:, :, self.current_len:self.current_len + seq_len] = k_new
        self.v_cache[:, :, self.current_len:self.current_len + seq_len] = v_new
        
        self.current_len += seq_len
    
    def get(self):
        """获取完整的 KV Cache"""
        return self.k_cache[:, :, :self.current_len], self.v_cache[:, :, :self.current_len]
    
    def reset(self):
        """重置 Cache"""
        self.current_len = 0
    
    def get_valid_length(self):
        return self.current_len

"""
KV Cache 的内存优化策略：

1. PagedAttention（vLLM）：将 KV Cache 分页管理，支持非连续内存分配
   - 解决 KV Cache 内存碎片问题
   - 支持更高的 batch size

2. INT8 KV Cache：将 KV Cache 从 fp16 量化到 int8
   - 内存减半
   - 对生成质量影响很小（< 0.5% perplexity 变化）

3. KV Cache Eviction：淘汰不重要的 KV 块
   - 基于注意力权重的淘汰策略
   - 支持超长上下文（但可能影响质量）
"""
```

### 5.1.2 带 KV Cache 的自回归生成

```python
class KVCacheTransformer:
    """带 KV Cache 的推理优化 Transformer"""
    
    def __init__(self, base_model):
        self.model = base_model
        self.kv_caches = []
    
    def init_kv_caches(self, batch_size=1):
        """初始化 KV Cache"""
        self.kv_caches = []
        for layer in self.model.layers:
            # 每个 Transformer block 一个 KV Cache
            cache = KVCache(
                n_heads=layer.attn.n_heads,
                head_dim=layer.attn.head_dim,
                max_seq_len=self.model.max_seq_len,
            )
            self.kv_caches.append(cache)
    
    def generate(self, input_ids, max_new_tokens=256, temperature=1.0,
                 top_p=0.9, top_k=0):
        """自回归生成（带 KV Cache 优化）"""
        batch_size = input_ids.size(0)
        self.init_kv_caches(batch_size)
        
        generated = []
        
        for step in range(max_new_tokens):
            if step == 0:
                # 第一步：正常前向传播，计算所有 token 的 KV
                with torch.no_grad():
                    logits = self.model(input_ids)
                    next_token_logits = logits[:, -1, :]
            else:
                # 后续步骤：只计算最后一个 token
                last_token = input_ids[:, -1:]
                with torch.no_grad():
                    logits = self.model(last_token, kv_caches=self.kv_caches)
                    next_token_logits = logits[:, -1, :]
            
            # 采样
            next_token = self.sample(
                next_token_logits, 
                temperature=temperature,
                top_p=top_p,
                top_k=top_k
            )
            
            if next_token.item() == self.model.config.eos_token_id:
                break
            
            input_ids = torch.cat([input_ids, next_token.unsqueeze(-1)], dim=-1)
            generated.append(next_token.item())
        
        return input_ids, generated
    
    def sample(self, logits, temperature=1.0, top_p=0.9, top_k=0):
        """采样策略"""
        if temperature != 1.0:
            logits = logits / temperature
        
        if top_k > 0:
            # Top-k 过滤
            top_k_values, _ = torch.topk(logits, top_k)
            logits[logits < top_k_values[:, -1:]] = float('-inf')
        
        probs = torch.softmax(logits, dim=-1)
        
        if top_p < 1.0:
            # Top-p (nucleus) 采样
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            mask = cumulative_probs - sorted_probs > top_p
            sorted_indices[mask] = -1
            valid_indices = sorted_indices[sorted_indices != -1]
            valid_probs = probs[valid_indices]
            valid_probs /= valid_probs.sum()
            return torch.multinomial(valid_probs, 1)
        
        return torch.multinomial(probs, 1)
```

---

## 5.2 PagedAttention — vLLM 的核心创新

```python
"""
PagedAttention（vLLM 的核心创新）

问题：KV Cache 内存管理低效
- 传统方法：预分配连续内存 → 内存碎片严重
- LLaMA-7B, batch=32, seq_len=2048: 需要 ~26GB KV Cache 内存
- 实际使用可能只有 5GB → 70% 内存浪费

PagedAttention 的解决方案：
1. 将 KV Cache 分为固定大小的 block（通常 16 tokens/block）
2. 每个 request 的 KV Cache 映射到非连续的 block
3. 类似操作系统的虚拟内存分页管理
4. block 可以在物理内存中非连续分布

优势：
- 内存利用率从 ~30% 提升到 ~90%+
- 支持更高的 batch size
- 自动处理内存碎片

实现细节：
- Block size: 16 tokens（可配置）
- 每个 block 存储 n_heads × head_dim × 16 × 2 bytes 的 KV
- 使用物理块索引表管理分配
"""

class PagedKVCache:
    """简化的 PagedAttention KV Cache 实现"""
    
    def __init__(self, block_size=16, n_blocks=1024):
        self.block_size = block_size
        self.n_blocks = n_blocks
        
        # 物理内存块
        self.physical_blocks = torch.zeros(
            n_blocks,  # 物理块数量
            1,         # n_heads (简化)
            block_size,  # 每块的 token 数
            64,        # head_dim (简化)
            dtype=torch.float16
        )
        
        # 每个 request 的逻辑块映射
        self.request_blocks = {}  # request_id → list of physical block indices
    
    def allocate_blocks(self, n_tokens_needed):
        """为新 request 分配物理块"""
        n_blocks_needed = (n_tokens_needed + self.block_size - 1) // self.block_size
        allocated = []
        
        for i in range(self.n_blocks):
            if i not in self.request_blocks:
                allocated.append(i)
                if len(allocated) >= n_blocks_needed:
                    break
        
        if len(allocated) < n_blocks_needed:
            raise RuntimeError("No enough blocks")
        
        return allocated
    
    def write(self, request_id, token_indices, k_values, v_values):
        """写入 KV 到物理块"""
        block_indices = token_indices // self.block_size
        offsets = token_indices % self.block_size
        
        for idx, (block_idx, offset, k, v) in enumerate(
            zip(block_indices, offsets, k_values, v_values)
        ):
            self.physical_blocks[block_idx][0][offset] = k
            # v 类似
    
    def read(self, request_id, token_indices):
        """从物理块读取 KV"""
        block_indices = token_indices // self.block_size
        offsets = token_indices % self.block_size
        
        k_values = self.physical_blocks[block_indices][0][offsets]
        return k_values
```

---

## 5.3 Speculative Decoding — 推测解码

```python
"""
Speculative Decoding（推测解码）

核心思想：用小模型快速生成多个 token，大模型并行验证

传统自回归：
Token 1 → Token 2 → Token 3 → Token 4 → Token 5
（5 步，每步 1 个 forward）

Speculative Decoding：
1. 小模型生成 n 个候选 token: [t1, t2, t3, t4, t5]
2. 大模型并行验证这 n 个 token
3. 如果全部通过 → n 倍加速
4. 如果部分失败 → 回退到正确位置

数学分析：
- 接受率 p：小模型生成的 token 被大模型接受的比例
- 期望加速 = 1 / (1 - p × (n-1)/n)
- 当 p=0.9, n=5 时 → 约 2.5x 加速
- 当 p=0.5, n=5 时 → 约 1.4x 加速

代表工作：
- Medusa (2024): 训练多个解码头并行预测
- EAGLE (2024): 训练轻量级推测器
- Speculative Decoding (2023): 原始论文
"""
```

---

## 5.4 量化推理

```python
"""
权重量化推理（INT4/INT8）

量化方法对比：

| 方法 | 精度 | 速度 | 质量损失 | 代表 |
|------|------|------|---------|------|
| FP16 | 16-bit | 基准 | 0% | 原始模型 |
| INT8 | 8-bit | 2-4x | <1% | AWQ, GPTQ |
| INT4 | 4-bit | 4-8x | 1-5% | GPTQ-4bit, AWQ-4bit |
| NF4 | 4-bit | 4-8x | <1% | QLoRA |

AWQ (Activation-aware Weight Quantization):
- 关键洞察：不是所有权重都同等重要
- 基于激活值的重要性，保护重要权重
- 4-bit 量化下质量损失 < 1%

GPTQ (Generative Post-Training Quantization):
- 逐层量化，每层优化量化误差
- 使用二阶导数信息（Hessian）
- 工业界最广泛使用的 4-bit 量化方法
"""

import auto_gptq

def load_quantized_model(model_path, bits=4):
    """加载 GPTQ 量化模型"""
    from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
    
    quantize_config = BaseQuantizeConfig(
        bits=bits,  # 4-bit
        group_size=128,  # 每组 128 个权重
        damp_percent=0.01,
        desc_act=False,  # False = 更快，但可能质量略低
    )
    
    model = AutoGPTQForCausalLM.from_quantized(
        model_path,
        quantize_config=quantize_config,
        device_map="auto",
    )
    
    return model
```

---

## 📋 阶段学习清单

### 从零实现
- [ ] KV Cache（增量更新 + 获取）
- [ ] 带 KV Cache 的自回归生成
- [ ] PagedAttention 简化实现
- [ ] 量化推理（INT4/INT8）

### 实践项目
- [ ] 对比有/无 KV Cache 的推理速度（10x+ 加速）
- [ ] 部署一个 vLLM 推理服务
- [ ] 实现 AWQ 4-bit 量化
- [ ] 实现 Speculative Decoding 原型

### 论文精读
- [ ] PagedAttention (vLLM, 2023)
- [ ] AWQ (2023)
- [ ] GPTQ (2022)
- [ ] Speculative Decoding (2023)

---

> **参考来源**：本阶段基于 vLLM、TensorRT-LLM、AWQ、GPTQ 的工程实践深度定制。
