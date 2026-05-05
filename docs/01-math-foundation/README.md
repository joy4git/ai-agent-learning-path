# 阶段一：数学基础深化

> **目标**：建立 LLM 设计所需的完整数学体系，不仅是会用，而是能推导  
> **时长**：4-6 周（全职）  
> **核心原则**：每个公式都要手写推导，每个算法都要用 NumPy 从零实现

---

## 📐 数学体系全景

LLM 涉及的数学领域：

```
线性代数 ──→ 张量运算、矩阵分解、特征值
    ↓
概率统计 ──→ 分布、贝叶斯、MLE/MAP、KL 散度
    ↓
微积分 ──→ 梯度、Hessian、链式法则、雅可比
    ↓
优化理论 ──→ 凸优化、梯度下降变体、收敛性
    ↓
信息论 ──→ 熵、交叉熵、困惑度、互信息
    ↓
图论 ──→ 图搜索、图神经网络（Agent 场景）
```

---

## 1.1 线性代数（核心中的核心）

### 1.1.1 张量运算

**为什么重要**：LLM 的所有数据都是张量。理解张量的形状变换（reshape、transpose、view）是调试模型的基础。

**核心概念**：
- 张量的形状（shape）、维度（dimension）、轴（axis）
- 广播机制（Broadcasting）
- 张量运算：乘法、点积、外积、张量积
- 张量切片与索引

**数学推导**：
```
矩阵乘法 C = AB 的复杂度：O(n³)
张量收缩（Tensor Contraction）：爱因斯坦求和约定
einsum('ij,jk->ik', A, B) 等价于 matmul(A, B)
```

**从零实现**：
```python
import numpy as np

# 1. 手写矩阵乘法（三层循环 → 优化）
def matmul_naive(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """O(n^3) 朴素矩阵乘法"""
    m, n = A.shape
    n2, p = B.shape
    assert n == n2
    C = np.zeros((m, p), dtype=A.dtype)
    for i in range(m):
        for j in range(p):
            s = 0.0
            for k in range(n):
                s += A[i, k] * B[k, j]
            C[i, j] = s
    return C

# 2. 使用分块矩阵乘法优化缓存命中率
def matmul_blocked(A, B, block_size=64):
    """分块矩阵乘法，减少缓存未命中"""
    m, n = A.shape
    _, p = B.shape
    C = np.zeros((m, p), dtype=A.dtype)
    for ii in range(0, m, block_size):
        for jj in range(0, p, block_size):
            for kk in range(0, n, block_size):
                i_end = min(ii + block_size, m)
                j_end = min(jj + block_size, p)
                k_end = min(kk + block_size, n)
                C[ii:i_end, jj:j_end] += np.dot(
                    A[ii:i_end, kk:k_end],
                    B[kk:k_end, jj:j_end]
                )
    return C

# 3. 验证正确性
A = np.random.randn(128, 128).astype(np.float32)
B = np.random.randn(128, 128).astype(np.float32)
np.testing.assert_allclose(
    matmul_blocked(A, B), np.matmul(A, B), atol=1e-5
)
```

**性能基准**：
```
128×128 float32 矩阵乘法:
  - naive:   ~2ms
  - blocked: ~0.3ms (快 7x，缓存友好)
  - numpy:   ~0.02ms (BLAS 库，快 100x)
  - GPU:     ~0.001ms (快 2000x)
```

### 1.1.2 矩阵分解

**为什么重要**：SVD 用于降维和初始化，QR 用于优化，分解是理解低秩近似的基础。

**核心分解**：

| 分解方法 | 公式 | LLM 中的应用 |
|---------|------|-------------|
| SVD | A = UΣV^T | 权重矩阵低秩近似、LoRA |
| QR | A = QR | Adam 优化器的二阶近似 |
| Cholesky | A = LL^T | 协方差矩阵、贝叶斯推断 |
| Eigendecomposition | A = QΛQ^{-1} | 注意力矩阵的特征分析 |

**LoRA 的数学本质**：
```
原始权重更新: W' = W + ΔW
LoRA 假设: ΔW ≈ BA，其中 B∈R^{d×r}, A∈R^{r×d}，r << d
参数量: d² → 2dr（当 r=8, d=4096 时，从 16M 降到 65K）
前向传播: h = Wx + BAx = Wx + ΔWx
```

**从零实现 SVD**：
```python
def svd_power_iteration(A, num_svs=1, tol=1e-10, max_iter=1000):
    """幂迭代法计算 SVD（奇异值分解）"""
    U, S, Vt = [], [], []
    A_rest = A.copy().astype(np.float64)
    
    for _ in range(num_svs):
        # 初始化随机向量
        b = np.random.randn(A_rest.shape[0])
        b = b / np.linalg.norm(b)
        
        # 幂迭代
        for _ in range(max_iter):
            a = A_rest.T @ b
            sigma = np.linalg.norm(a)
            if sigma < tol:
                break
            a = a / sigma
            b_new = A_rest @ a
            sigma_new = np.linalg.norm(b_new)
            if abs(sigma_new - sigma) < tol:
                break
            b = b_new / sigma_new
            sigma = sigma_new
        
        U.append(a)
        S.append(sigma)
        Vt.append(b)
        
        # 降秩：减去已找到的奇异值分量
        A_rest = A_rest - sigma * np.outer(a, b)
    
    return np.column_stack(U), np.array(S), np.column_stack(Vt).T

# 验证
A = np.random.randn(100, 80).astype(np.float64)
U_np, S_np, Vt_np = np.linalg.svd(A, full_matrices=False)
U_my, S_my, Vt_my = svd_power_iteration(A, num_svs=10)

# 奇异值排序后比较
print(f"numpy SVD top-5: {S_np[:5]}")
print(f"power iter top-5: {np.sort(S_my)[::-1][:5]}")
```

### 1.1.3 张量操作与注意力

**为什么重要**：注意力机制的本质就是张量操作。理解 `einsum` 是阅读 Transformer 源码的关键。

**注意力机制的 einsum 表达**：
```python
# 多头注意力的完整 einsum 表达式
# QK^T / sqrt(d_k) → softmax → 乘以 V
attn_scores = np.einsum('bhnd,bhmd->bhnm', Q, K) / np.sqrt(d_k)
attn_probs = np.exp(attn_scores - np.max(attn_scores, axis=-1, keepdims=True))
attn_probs = attn_probs / attn_probs.sum(axis=-1, keepdims=True)
output = np.einsum('bhnm,bhmd->bhnd', attn_probs, V)
```

**评估标准**：
- ✅ 能推导矩阵乘法的复杂度分析
- ✅ 能手写 SVD 幂迭代算法
- ✅ 理解 einsum 的张量收缩语义
- ✅ 能用 NumPy 实现注意力机制的完整计算图

---

## 1.2 概率统计

### 1.2.1 分布与采样

**为什么重要**：LLM 的输出是概率分布，采样策略决定生成质量。

**核心分布**：

| 分布 | 公式 | LLM 中的应用 |
|------|------|-------------|
| 多项分布 | P(x_i) = θ_i, Σθ_i=1 | token 概率输出 |
| 伯努利分布 | P(x=1) = p | dropout、二分类 |
| 高斯分布 | N(μ, σ²) | 变分自编码器、奖励模型 |
| Gumbel 分布 | G ~ Gumbel(0,1) | Gumbel-Softmax 可微采样 |

**采样策略的数学**：
```python
# 1. Top-k 采样
def top_k_sampling(logits, k=50):
    """只从概率最高的 k 个 token 中采样"""
    top_values, top_indices = torch.topk(logits, k)
    probs = torch.softmax(top_values, dim=-1)
    probs /= probs.sum()
    return torch.multinomial(probs, 1), top_indices

# 2. Top-p (nucleus) 采样
def top_p_sampling(logits, p=0.9):
    """只从累积概率 > p 的最小 token 集合中采样"""
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    mask = cumulative_probs - sorted_probs > p
    sorted_indices[mask] = -1
    valid_indices = sorted_indices[sorted_indices != -1]
    valid_probs = probs[valid_indices]
    valid_probs /= valid_probs.sum()
    return torch.multinomial(valid_probs, 1)

# 3. Temperature 采样
def temperature_sampling(logits, temperature=1.0):
    """温度控制采样分布的平滑程度"""
    scaled_logits = logits / temperature
    probs = torch.softmax(scaled_logits, dim=-1)
    return torch.multinomial(probs, 1)

# Temperature 的数学效果：
# T → 0: 分布变尖锐 → 趋向贪心解码
# T → ∞: 分布变平坦 → 趋向均匀随机
# T = 1: 原始分布
```

### 1.2.2 信息论

**为什么重要**：交叉熵是 LLM 的损失函数，困惑度是评估指标。

**核心公式**：
```
熵: H(p) = -Σ p(x) log p(x)
交叉熵: H(p, q) = -Σ p(x) log q(x)
KL 散度: D_KL(p||q) = Σ p(x) log(p(x)/q(x)) = H(p,q) - H(p)
困惑度: Perplexity = exp(H(p)) = exp(-log P(x)/N)
```

**从零实现交叉熵损失**：
```python
def cross_entropy_loss(logits, targets):
    """
    交叉熵损失（数值稳定版）
    logits: (batch_size, vocab_size)
    targets: (batch_size,) — token IDs
    """
    # 数值稳定：减去最大值防止 exp 溢出
    log_probs = logits - logits.max(dim=-1, keepdim=True).values
    nll = -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return nll.mean()

# 与 PyTorch 原生实现对比
import torch.nn.functional as F
loss_manual = cross_entropy_loss(logits, targets)
loss_native = F.cross_entropy(logits, targets)
assert torch.allclose(loss_manual, loss_native, atol=1e-6)
```

**评估标准**：
- ✅ 能推导交叉熵与 NLL 的关系
- ✅ 理解 KL 散度的非对称性及其在 RLHF 中的作用
- ✅ 能分析不同采样策略对生成质量的影响
- ✅ 能计算困惑度并解释其含义

---

## 1.3 微积分与梯度

### 1.3.1 链式法则与反向传播

**为什么重要**：反向传播是训练的核心，理解它才能调试梯度消失/爆炸。

**注意力机制的反向传播**：
```python
# 正向传播
# Q = XW_q, K = XW_k, V = XW_v
attn = softmax(QK^T / sqrt(d))
output = attn @ V

# 反向传播（从 L 对 output 的梯度开始）
d_output = dL/d_output          # 上游梯度
d_attn = d_output @ V.T         # attn 的梯度
d_V = attn.T @ d_output         # V 的梯度
d_QK = d_attn @ V.T             # QK^T 的梯度（注意维度）
d_softmax = d_attn * attn * (1 - attn)  # softmax 的梯度
d_QK_raw = d_softmax / sqrt(d)     # 除以 sqrt(d_k)
d_K = Q.T @ d_QK_raw
d_Q = K @ d_QK_raw
# 然后对 W_q, W_k, W_v 传播
```

### 1.3.2 梯度诊断

**为什么重要**：训练 LLM 时，梯度分析是调试的第一手段。

```python
# 梯度分析工具
def analyze_gradients(model, grad_clip=1.0):
    """分析模型梯度分布"""
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad = param.grad.data
            print(f"{name:40s} | mean={grad.mean():.6f} | "
                  f"std={grad.std():.6f} | "
                  f"norm={grad.norm():.4f} | "
                  f"zero_pct={ (grad == 0).sum().item() / grad.numel():.2%}")
```

**评估标准**：
- ✅ 能手写注意力机制的正向和反向传播
- ✅ 理解梯度消失/爆炸的原因和解决方案
- ✅ 能用梯度范数诊断训练问题
- ✅ 理解梯度裁剪的原理

---

## 1.4 优化理论（新增深度内容）

### 1.4.1 梯度下降变体

**为什么重要**：AdamW 是 LLM 训练的默认优化器，理解其推导才能调参。

**Adam 优化器的完整推导**：
```python
class AdamW:
    """
    AdamW 优化器（带解耦权重衰减）
    
    Adam 的原始公式:
    m_t = β1 * m_{t-1} + (1-β1) * g_t          # 一阶矩估计（梯度均值）
    v_t = β2 * v_{t-1} + (1-β2) * g_t²         # 二阶矩估计（梯度平方均值）
    m_hat = m_t / (1 - β1^t)                    # 偏差修正
    v_hat = v_t / (1 - β2^t)                    # 偏差修正
    θ = θ - lr * m_hat / (sqrt(v_hat) + ε)      # 参数更新
    
    AdamW 的改进（解耦权重衰减）:
    θ = θ - lr * m_hat / (sqrt(v_hat) + ε) - lr * weight_decay * θ
    （而非原始 Adam 的 θ = θ - lr * (m_hat/(sqrt(v_hat)+ε) + weight_decay*θ)）
    """
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), 
                 eps=1e-8, weight_decay=0.01):
        self.params = list(params)
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        # 初始化矩估计
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
    
    def step(self):
        self.t += 1
        for p, mg, vg in zip(self.params, self.m, self.v):
            g = p.grad
            # 矩估计更新
            self.m[p] = self.betas[0] * self.m[p] + (1 - self.betas[0]) * g
            self.v[p] = self.betas[1] * self.v[p] + (1 - self.betas[1]) * g**2
            # 偏差修正
            m_hat = self.m[p] / (1 - self.betas[0]**self.t)
            v_hat = self.v[p] / (1 - self.betas[1]**self.t)
            # 参数更新（解耦权重衰减）
            p.data = p.data - self.lr * (m_hat / (v_hat.sqrt() + self.eps) 
                                           + self.weight_decay * p.data)
```

**学习率调度**：
```python
# 1. 线性 warmup + cosine decay（LLM 训练标配）
def lr_scheduler(step, warmup_steps, total_steps, base_lr):
    if step < warmup_steps:
        return base_lr * step / warmup_steps
    else:
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return base_lr * (0.5 * (1.0 + np.cos(np.pi * progress)))
```

### 1.4.2 收敛性分析

**为什么重要**：理解为什么 LLM 训练需要巨大的 batch size 和学习率 warmup。

**关键理论**：
```
1. 大 Batch 训练的问题：
   - 泛化间隙：batch_size 越大，收敛到越尖锐的最小值
   - 线性缩放规则：lr ∝ sqrt(batch_size) 或 lr ∝ batch_size

2. 学习率 Warmup 的原因：
   - 训练初期梯度方向不稳定
   - 防止早期梯度爆炸
   - 实证：LLaMA、BLOOM 等所有现代 LLM 都使用 warmup

3. 梯度裁剪：
   - 目的：防止梯度爆炸
   - 方法：global_norm = ||g||_2，若 global_norm > max_norm，则 g = g * max_norm / global_norm
```

---

## 📋 阶段学习清单

### 数学推导（手写笔记）
- [ ] 矩阵乘法复杂度分析（朴素 vs 分块 vs BLAS vs GPU）
- [ ] SVD 幂迭代算法的收敛性证明
- [ ] 注意力机制的正向和反向传播推导
- [ ] 交叉熵损失的数学推导
- [ ] KL 散度与交叉熵的关系
- [ ] Adam 优化器的完整推导
- [ ] 学习率 warmup + cosine decay 的数学分析

### 从零实现（NumPy）
- [ ] 分块矩阵乘法
- [ ] SVD 幂迭代
- [ ] 多头注意力（完整）
- [ ] 交叉熵损失（数值稳定版）
- [ ] Top-k / Top-p / Temperature 采样
- [ ] AdamW 优化器
- [ ] 梯度裁剪

### 论文精读
- [ ] LoRA (2021) — 低秩适应的数学分析
- [ ] FlashAttention (2022) — I/O 感知的 Attention

### 综合项目
- [ ] **项目**：从零实现一个小型深度学习框架（Tensor + Autograd + Optimizer + NN layers）

---

## 📊 阶段评估

### 理论测试
1. 推导 Transformer 中 Self-Attention 的完整反向传播公式
2. 解释为什么 CrossEntropyLoss 在 PyTorch 中结合了 LogSoftmax + NLLLoss
3. 分析为什么大 batch size 训练会导致泛化性能下降

### 代码测试
```python
# 1. 实现带数值稳定的交叉熵
# 2. 实现完整的注意力机制（含多头）
# 3. 实现 AdamW 优化器
# 4. 实现 Top-p 采样
```

### 项目评审
- 数学推导笔记的完整性和正确性
- 从零实现代码的测试覆盖
- 性能基准对比（与 NumPy/PyTorch 原生）

---

## ⚠️ 常见误区

1. ❌ **只学公式不写代码**：数学必须通过代码验证
2. ❌ **跳过优化理论**：LLM 训练 80% 的时间在调优化器和学习率
3. ❌ **忽视信息论**：交叉熵和困惑度是 LLM 的核心评估指标
4. ❌ **只调包不理解**：HuggingFace 的 Trainer 很 convenient，但不知道它做了什么

---

## 🎯 下一步

完成本阶段后，进入 [阶段二：从零实现深度学习](../02-deep-learning-from-scratch/README.md)

---

> **参考来源**：本阶段基于 Berkeley CS182、Stanford CS224N 的数学要求，结合 LLM 训练的实际需求深度定制。