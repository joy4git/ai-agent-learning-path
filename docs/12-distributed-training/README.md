# 阶段十二：分布式训练

> **目标**：掌握 LLM 分布式训练的全套技术，在多台 GPU 上训练大模型  
> **时长**：4-6 周（全职）  
> **核心产出**：在 4 GPU 上训练 LLaMA-7B，掌握 DeepSpeed ZeRO 和 Tensor Parallelism

---

## 🏗️ 分布式训练全景

```
LLM 分布式训练技术
├── 数据并行 (Data Parallelism) ⭐⭐⭐
│   ├── DDP (Distributed Data Parallel)
│   ├── FSDP (Fully Sharded Data Parallel) ⭐⭐⭐
│   └── DeepSpeed ZeRO ⭐⭐⭐
├── 模型并行 (Model Parallelism) ⭐⭐
│   ├── Tensor Parallelism (TP) ⭐⭐⭐
│   ├── Pipeline Parallelism (PP) ⭐⭐
│   └── Sequence Parallelism ⭐
├── 混合并行 (Hybrid) ⭐⭐⭐
│   ├── DP + TP + PP
│   └── DP + PP + TP + ZeRO
└── 通信优化
    ├── AllReduce 优化
    ├── Gradient Compression
    └── Communication-Computation Overlap
```

---

## 8.1 数据并行 vs 模型并行

### 8.1.1 数据并行（DDP）

```
DDP (Distributed Data Parallel)

架构：
- 每台 GPU 持有完整的模型副本
- 每个 batch 切分到多台 GPU
- 梯度同步：AllReduce

内存占用：每台 GPU = 模型权重 + 梯度 + 优化器状态
- 模型权重 (FP16): 7B × 2 bytes = 14 GB
- 梯度 (FP16): 14 GB
- 优化器状态 (Adam: 2× FP32): 7B × 8 bytes = 56 GB
- 总计: ~84 GB per GPU

LLaMA-7B 需要 84 GB → 单张 A100-80GB 不够！

解决方案：ZeRO（将模型状态分片到多台 GPU）
"""

"""
DDP 实现（PyTorch 原生）：
"""
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def setup_ddp(rank, world_size):
    """初始化分布式环境"""
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup_ddp():
    dist.destroy_process_group()

# 使用
model = DDP(model, device_ids=[rank])
```

### 8.1.2 ZeRO — 零冗余优化器

```
DeepSpeed ZeRO (Zero Redundancy Optimizer)

核心思想：将模型状态分片到多台 GPU，而非每台 GPU 都保存完整副本

ZeRO Stage 1: 优化器状态分片
- Adam 的 momentum 和 variance 分片到不同 GPU
- 内存节省: 4x（Adam 状态从 8 bytes/param → 2 bytes/param）

ZeRO Stage 2: + 梯度分片
- 梯度也分片，AllReduce 后只在自己的 shard 上更新
- 内存节省: 8x

ZeRO Stage 3: + 参数分片
- 参数也分片，前向传播时 gather，反向传播后 scatter
- 内存节省: 16x+（理论上）

LLaMA-7B 显存需求对比：
| Stage | 每 GPU 显存 | 所需 A100-80GB |
|-------|-----------|---------------|
| DDP   | ~84 GB    | 2 GPU         |
| ZeRO-1| ~42 GB    | 4 GPU         |
| ZeRO-2| ~21 GB    | 8 GPU         |
| ZeRO-3| ~8 GB     | 21 GPU        |
"""

"""
ZeRO-3 实现（DeepSpeed）：
"""
import deepspeed

ds_config = {
    "zero_optimization": {
        "stage": 3,
        "offload_optimizer": {
            "device": "cpu",  # 优化器状态 offload 到 CPU
        },
        "offload_param": {
            "device": "cpu",  # 参数 offload 到 CPU
        },
        "overlap_comm": True,
        "contiguous_gradients": True,
        "reduce_bucket_size": 5e7,
        "stage3_prefetch_bucket_size": 5e7,
        "stage3_param_persistence_threshold": 1e6,
    },
    "amp": {
        "enabled": True,
        "opt_level": "O2",
    },
    "steps_per_print": 100,
    "wall_clock_breakdown": False,
}

model = deepspeed.initialize(
    config=ds_config,
    model=model,
    optimizer=optimizer,
)[0]
```

---

## 8.2 Tensor Parallelism — 张量并行

```
Tensor Parallelism（张量并行）

核心思想：将单个层的权重矩阵切分到多台 GPU

以矩阵乘法 C = AB 为例：
- A 的形状: (out_features, in_features)
- 将 A 按行切分到 n 台 GPU
- 每台 GPU 计算 C_i = A_i @ B
- 最后 AllReduce 合并结果

LLaMA 中的 TP 切分：
1. Attention 层：
   - QKV 投影: 按 head 维度切分
   - Output projection: 按输出维度切分

2. FFN 层：
   - Gate/Up 投影: 按输出维度切分
   - Down 投影: 按输入维度切分

Megatron-LM 实现：
"""

from megatron.core import parallel_state
from megatron.core.tensor_parallel import ColumnParallelLinear, RowParallelLinear

class ParallelTransformerBlock(nn.Module):
    """Tensor Parallel Transformer Block"""
    
    def __init__(self, d_model, n_heads, d_ff, tp_size=4):
        super().__init__()
        
        # Attention
        self.attn = ParallelMultiHeadAttention(
            d_model, n_heads, tp_size=tp_size
        )
        
        # FFN（ColumnParallel + RowParallel）
        self.ffn_up = ColumnParallelLinear(d_model, d_ff, tp_size=tp_size)
        self.ffn_down = RowParallelLinear(d_ff, d_model, tp_size=tp_size)
    
    def forward(self, x):
        # Attention（需要 AllReduce）
        h = self.attn(x)
        x = x + h
        
        # FFN
        h = F.silu(self.ffn_up(x)) * self.ffn_gate(x)
        h = self.ffn_down(h)
        x = x + h
        
        return x
```

---

## 8.3 混合并行策略

```
实际 LLM 训练的混合并行策略

LLaMA-7B (32 layers, 4096 dim):
- 4xA100-80GB: DP=4, TP=1, ZeRO-3
- 8xA100-80GB: DP=2, TP=2, ZeRO-3
- 16xA100-80GB: DP=2, TP=4, ZeRO-3

LLaMA-70B (80 layers, 8192 dim):
- 16xA100-80GB: DP=2, TP=4, ZeRO-3
- 32xA100-80GB: DP=4, TP=4, ZeRO-3
- 64xA100-80GB: DP=4, TP=8, ZeRO-3

关键优化：
1. Activation Checkpointing: 只保存部分 activation，反向时重新计算
   - 内存节省: 2-4x
   - 计算增加: 2-4x（trade-off）

2. Gradient Accumulation: 积累多个 micro-batch 的梯度再更新
   - 模拟大 batch size
   - 减少通信次数

3. FlashAttention: 减少 attention 的内存占用
   - 内存节省: 4-8x
   - 速度提升: 2-4x
"""
```

---

## 📋 阶段学习清单

### 从零实现
- [ ] DDP 数据并行（含 AllReduce）
- [ ] ZeRO Stage 1-3（参数/梯度/优化器分片）
- [ ] Tensor Parallelism（矩阵切分）
- [ ] Activation Checkpointing

### 实践项目
- [ ] 在 4xA100 上用 ZeRO-3 训练 LLaMA-7B
- [ ] 对比 DDP / ZeRO-1 / ZeRO-2 / ZeRO-3 的显存和速度
- [ ] 实现 Megatron-LM 风格的 TP + ZeRO 混合并行

### 论文精读
- [ ] DeepSpeed ZeRO (2021)
- [ ] Megatron-LM (2021)
- [ ] FSDP (PyTorch, 2023)
- [ ] GPipe (2019)

---

> **参考来源**：本阶段基于 DeepSpeed、Megatron-LM、FSDP 的工程实践深度定制。
