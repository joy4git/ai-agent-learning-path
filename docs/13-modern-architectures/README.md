# 阶段十三：现代架构专题

> **目标**：掌握 Transformer 之外的最新架构范式，理解每种架构的设计哲学  
> **时长**：4-6 周（全职）  
> **核心产出**：从零实现 Mamba/SSM、MoE 路由、RWKV 核心模块

---

## 🏗️ 架构全景

```
现代 LLM 架构谱系
├── Transformer 变体 ⭐⭐⭐⭐⭐
│   ├── MoE（Mixture of Experts）⭐⭐⭐⭐⭐
│   ├── Dense Transformer（标准）⭐⭐⭐⭐⭐
│   └── Sparse Transformer ⭐⭐
├── SSM（状态空间模型）⭐⭐⭐⭐⭐
│   ├── Mamba ⭐⭐⭐⭐⭐
│   ├── S4 / S5 ⭐⭐⭐
│   └── RWKV ⭐⭐⭐⭐
├── 其他新架构 ⭐⭐⭐
│   ├── RetNet ⭐⭐⭐
│   ├── LRU-based ⭐⭐
│   └── Hybrid 架构 ⭐⭐⭐⭐
└── 架构对比与选型
    ├── 推理速度对比
    ├── 训练稳定性对比
    └── 适用场景分析
```

---

## 1.1 Mamba — 状态空间模型

### 1.1.1 SSM 理论基础

```python
"""
状态空间模型（State Space Model, SSM）—— RNN 的现代复兴

连续 SSM：
h'(t) = A·h(t) + B·x(t)    ← 状态方程
y(t) = C·h(t)               ← 输出方程

其中 A ∈ R^{N×N}, B ∈ R^N, C ∈ R^N 是 SSM 参数
N 是状态维度（通常 >> 隐藏维度）

离散化（Zero-Order Hold）：
h(t+Δ) = Ã·h(t) + B̃·x(t)
y(t) = C·h(t)

其中 Ã = exp(Δ·A), B̃ = (Δ·A)⁻¹·(exp(Δ·A) - I)·Δ·B

关键洞察：
- SSM 本质上是无限长度的 RNN
- 但训练时可以并行（类似 Transformer）
- 推理时是 O(1) 的 RNN 形式（与序列长度无关！）
- 这就是 Mamba 比 Transformer 推理快的原因
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class SSMBlock(nn.Module):
    """简化的 SSM 块"""
    
    def __init__(self, d_model, d_state=16, d_conv=4, expand_factor=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand_factor
        
        # 投影到内部维度
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        
        # 卷积层（捕获局部模式）
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
        )
        
        # SSM 参数
        self.dt_bias = nn.Linear(self.d_inner, self.d_inner, bias=False)
        self.A_log = nn.Parameter(torch.log(torch.ones(self.d_inner, d_state)))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        
        # 输出投影
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model)
        """
        batch, seq_len, _ = x.shape
        
        # Step 1: 投影 + 激活
        x_and_res = self.in_proj(x)  # (batch, seq_len, d_inner * 2)
        x, res = x_and_res.split([self.d_inner, self.d_inner], dim=-1)
        
        # Step 2: 卷积
        x = x.transpose(-1, -2)  # (batch, d_inner, seq_len)
        x = self.conv1d(x)[:, :, :seq_len]  # 截断 padding
        x = x.transpose(-1, -2)  # (batch, seq_len, d_inner)
        
        # Step 3: SSM（简化：使用扫描形式）
        x = self._ssm_scan(x)
        
        # Step 4: 激活 + 输出
        x = F.silu(x)
        x = x * F.silu(res)
        
        output = self.out_proj(x)
        return output + x  # 残差连接
    
    def _ssm_scan(self, x):
        """
        SSM 扫描（训练时并行，推理时 RNN）
        
        简化实现：使用选择性 SSM 的扫描形式
        """
        # 离散化参数
        dt = F.softplus(self.dt_bias(x) + 1e-3)  # (batch, seq_len, d_inner)
        dA = torch.exp(dt * torch.exp(self.A_log))  # (batch, seq_len, d_inner, d_state)
        
        # S 参数
        B = torch.tanh(self.conv1d.weight.squeeze()).unsqueeze(0).unsqueeze(-1)
        C = torch.tanh(self.conv1d.bias).unsqueeze(0).unsqueeze(-1)
        
        # 扫描（简化：只保留关键维度）
        # 完整实现需要高效的 scan 算子
        h = torch.zeros(x.shape[0], x.shape[1], self.d_inner, self.d_state, 
                       device=x.device, dtype=x.dtype)
        
        for t in range(x.shape[1]):
            h = dA[:, t] * h + B * x[:, t:t+1]  # (batch, d_inner, d_state)
        
        y = (C * h).sum(dim=-1)  # (batch, seq_len, d_inner)
        return y + self.D * x
```

### 1.1.2 选择性 SSM（Selective Scan）

```python
"""
选择性 SSM（Selective Scan）—— Mamba 的核心创新

传统 SSM 的问题：
- 参数 A, B, C 是固定的，不依赖输入
- 无法"记住"或"遗忘"特定信息

选择性 SSM 的改进：
- A, B, C 都依赖于输入 x
- 模型可以动态选择保留或丢弃信息
- 类似于注意力机制的选择性，但计算效率更高

选择性 SSM 公式：
A(x), B(x), C(x) = f(x)  ← 通过线性层从输入计算
h'(t) = A(x(t))·h(t) + B(x(t))·x(t)
y(t) = C(x(t))·h(t)

关键：虽然参数依赖输入，但扫描仍然是 O(n) 的
"""

class SelectiveSSM(nn.Module):
    """选择性 SSM"""
    
    def __init__(self, d_model, d_state=16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        
        # 从输入计算 SSM 参数
        self.x_proj = nn.Linear(d_model, d_state * 4 + d_model, bias=False)
        self.dt_proj = nn.Linear(d_model, d_model, bias=True)
        
        # 固定参数
        self.A = nn.Parameter(torch.log(torch.ones(d_model, d_state)))
        self.D = nn.Parameter(torch.ones(d_model))
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model)
        """
        batch, seq_len, _ = x.shape
        
        # Step 1: 计算选择性参数
        x_proj = self.x_proj(x)  # (batch, seq_len, d_state*4 + d_model)
        dt, B, C = torch.split(x_proj, [self.d_model, self.d_state, self.d_state], dim=-1)
        
        # Step 2: 离散化
        dt = F.softplus(dt + self.dt_bias)
        dA = torch.exp(dt * torch.exp(self.A))  # (batch, seq_len, d_model, d_state)
        
        # Step 3: 扫描
        # 完整实现需要 scan 算子
        # 简化：使用循环扫描
        h = torch.zeros(batch, self.d_model, self.d_state, device=x.device)
        outputs = []
        
        for t in range(seq_len):
            h = dA[:, t] * h + B[:, t:t+1] * x[:, t:t+1]
            y = (C[:, t:t+1] * h).sum(dim=-1, keepdim=True)
            outputs.append(y + self.D * x[:, t:t+1])
        
        return torch.cat(outputs, dim=1)
```

---

## 1.2 MoE — Mixture of Experts

### 1.2.1 MoE 架构与路由

```python
"""
MoE（Mixture of Experts）—— 稀疏激活的超大模型

核心思想：
- 每个样本只激活一小部分"专家"
- 总参数量大，但每次推理的计算量小
- 实现"模型大小"和"计算成本"的解耦

MoE 架构：
1. 门控网络（Gating Network）：决定每个 token 激活哪些专家
2. 专家网络（Expert Network）：多个独立的 MLP
3. 路由：top-k 路由，选择 k 个专家（通常 k=2）

参数量对比（LLaMA-7B vs Mixtral-8x7B）：
- LLaMA-7B: 7B 参数，每次推理计算 7B
- Mixtral-8x7B: 47B 总参数，每次推理计算 ~2×7B = 14B
  （激活 8 个专家中的 2 个）

关键挑战：
1. 负载均衡：避免所有 token 都去少数专家
2. 路由稳定性：门控网络的训练
3. 通信开销：多卡训练时的专家数据分布
"""

class MoELayer(nn.Module):
    """MoE 层"""
    
    def __init__(self, d_model, num_experts=8, top_k=2, hidden_dim=4*d_model):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_dim = hidden_dim
        
        # 门控网络
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        
        # 专家网络（每个专家是一个独立的 MLP）
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, hidden_dim, bias=False),
                nn.GELU(),
                nn.Linear(hidden_dim, d_model, bias=False),
            )
            for _ in range(num_experts)
        ])
        
        # 负载均衡损失系数
        self.load_balance_lambda = 0.01
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model)
        """
        batch, seq_len, _ = x.shape
        
        # Step 1: 门控（计算每个 token 对每个专家的得分）
        gate_logits = self.gate(x)  # (batch, seq_len, num_experts)
        
        # Step 2: top-k 路由
        top_k_logits, top_k_indices = torch.topk(gate_logits, self.top_k, dim=-1)
        top_k_probs = torch.softmax(top_k_logits, dim=-1)  # (batch, seq_len, top_k)
        
        # Step 3: 专家计算
        output = torch.zeros_like(x)  # (batch, seq_len, d_model)
        importance = top_k_probs  # 用于加权
        
        for expert_idx in range(self.num_experts):
            # 找到选择该专家的 token
            mask = (top_k_indices == expert_idx)  # (batch, seq_len, top_k)
            if mask.any():
                # 提取该专家负责的 token
                expert_input = x[mask.any(dim=-1)]  # 简化：所有 token
                expert_output = self.experts[expert_idx](expert_input)
                
                # 加权累加
                expert_importance = importance[:, mask.any(dim=-1), :]
                # ... 累加逻辑
                
        # Step 4: 负载均衡损失
        # 鼓励所有专家被均匀使用
        # ... 计算 load balance loss
        
        return output
    
    def load_balance_loss(self, gate_logits):
        """
        负载均衡损失
        
        目标：所有专家被均匀使用
        P(j) = 选择专家 j 的 token 比例
        L_lb = |P(j) · E[x_j]| （向量点积）
        
        其中 E[x_j] 是专家 j 的期望负载
        """
        # 计算每个专家被选中的概率
        prob = torch.softmax(gate_logits, dim=-1).mean(dim=0)  # (seq_len, num_experts)
        prob = prob.mean(dim=0)  # (num_experts,)
        
        # 均匀分布
        uniform = torch.ones_like(prob) / self.num_experts
        
        # 负载均衡损失
        lb_loss = torch.dot(prob, prob)  # ||P||^2
        lb_loss *= self.num_experts  # 归一化
        
        return lb_loss
```

---

## 📋 阶段学习清单

### 从零实现
- [ ] SSM 块（含扫描）
- [ ] 选择性 SSM
- [ ] MoE 层（含路由 + 负载均衡）
- [ ] RWKV 核心模块

### 实践项目
- [ ] 在相同参数量下对比 Transformer vs Mamba 的训练速度
- [ ] 实现 MoE 路由，验证负载均衡
- [ ] 对比不同 k 值对 MoE 效果的影响

### 论文精读
- [ ] Mamba (2024) — 线性时间 Transformer
- [ ] S4 (2021) — 结构化状态空间
- [ ] Mixtral of Experts (2024) — 工业级 MoE
- [ ] RWKV (2023) — RNN × Transformer

---

> **参考来源**：本阶段基于 Mamba、Mixtral、RWKV 的架构设计深度定制。
