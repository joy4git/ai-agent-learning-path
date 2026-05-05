# 阶段九：模型压缩

> **目标**：掌握模型压缩的全套技术，实现 INT8/INT4 量化、剪枝、知识蒸馏  
> **时长**：3-4 周（全职）  
> **核心产出**：实现 INT8/INT4 量化，将模型体积压缩 4-8 倍

---

## 🏗️ 压缩技术全景

```
模型压缩技术栈
├── 量化（Quantization）⭐⭐⭐⭐⭐
│   ├── PTQ（训练后量化）⭐⭐⭐
│   ├── QAT（量化感知训练）⭐⭐⭐⭐
│   ├── INT8 量化（通用）⭐⭐⭐⭐
│   ├── INT4 量化（极致压缩）⭐⭐⭐⭐
│   └── 混合精度量化 ⭐⭐
├── 剪枝（Pruning）⭐⭐⭐
│   ├── 结构化剪枝（通道/层）⭐⭐⭐⭐
│   ├── 非结构化剪枝（权重级）⭐⭐
│   └── 迭代剪枝 ⭐⭐
├── 知识蒸馏（Knowledge Distillation）⭐⭐⭐⭐
│   ├── 黑盒蒸馏（Logits）⭐⭐⭐⭐
│   ├── 白盒蒸馏（特征/关系）⭐⭐⭐⭐⭐
│   ├── 逐层蒸馏 ⭐⭐⭐
│   └── 多教师蒸馏 ⭐⭐
└── 低秩分解（Low-Rank Decomposition）⭐⭐
    ├── 矩阵分解 ⭐⭐⭐
    └── Tensor 分解 ⭐⭐
```

---

## 1.1 量化原理与实现

### 1.1.1 INT8 量化数学

```python
"""
INT8 量化：将 FP32 权重映射到 INT8 范围 [-128, 127]

量化公式：
W_INT8 = round(W_FP32 / scale)
W_FP32_approx = W_INT8 × scale

其中 scale = max(|W_FP32|) / 127（对称量化）

反量化：
W_FP32_approx = W_INT8 × scale

量化误差：
ε = W_FP32 - W_FP32_approx = W_FP32 - round(W_FP32/scale) × scale
ε ≤ scale/2（均匀量化误差上界）

关键洞察：
- 量化误差与权重范围成正比
- 权重范围越小，量化误差越小
- 这就是为什么 LayerNorm 之后量化效果更好的原因
"""

import torch
import torch.nn as nn

def symmetric_quantize(tensor, bits=8):
    """
    对称量化
    
    Args:
        tensor: FP32 张量
        bits: 量化位数（8 或 4）
    
    Returns:
        quantized: 量化后的 INT 张量
        scale: 缩放因子
    """
    q_max = 2**(bits-1) - 1  # INT8: 127, INT4: 7
    q_min = -2**(bits-1)     # INT8: -128, INT4: -8
    
    abs_max = torch.max(torch.abs(tensor))
    scale = abs_max / q_max
    
    # 量化
    quantized = torch.clamp(torch.round(tensor / scale), q_min, q_max)
    
    return quantized, scale

def dequantize(quantized, scale):
    """反量化"""
    return quantized * scale

class QuantizedLinear(nn.Module):
    """量化线性层"""
    
    def __init__(self, in_features, out_features, bits=8):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.bits = bits
        self.q_max = 2**(bits-1) - 1
        self.q_min = -2**(bits-1)
        
        # 每通道量化（更精细）
        self.scale = nn.Parameter(torch.ones(out_features))
    
    def forward(self, x):
        # 权重量化
        weight = self.linear.weight
        weight_abs_max = weight.abs().max(dim=1, keepdim=True).values
        scale = weight_abs_max / self.q_max
        
        # 量化权重
        weight_int = torch.clamp(
            torch.round(weight / scale), 
            self.q_min, self.q_max
        )
        
        # INT8 矩阵乘法（需要 GPU 支持 INT8 GEMM）
        weight_fp = weight_int * scale
        return nn.functional.linear(x, weight_fp)
```

### 1.1.2 GPTQ — 4-bit 量化

```python
"""
GPTQ（Generative Post-Training Quantization）—— 工业级 4-bit 量化

核心创新：
1. 逐层量化，每层独立优化
2. 使用 Hessian 矩阵（二阶导数）加权量化误差
3. 贪心算法逐列选择最优量化值

量化误差最小化：
min ||diag(H)^{1/2} (W - W_q)||_F^2

其中 H 是激活的 Hessian 矩阵，捕获每个权重的重要性

关键洞察：
- 不是所有权重同等重要
- 基于激活值的重要性，保护重要权重
- 4-bit 量化下质量损失 < 1%
"""

import numpy as np

class GPTQQuantizer:
    """GPTQ 量化器（简化版）"""
    
    def __init__(self, weight, hessian, bits=4):
        """
        Args:
            weight: (out_features, in_features) 原始权重
            hessian: (in_features, in_features) Hessian 矩阵
            bits: 量化位数
        """
        self.weight = weight
        self.hessian = hessian
        self.bits = bits
        self.q_max = 2**(bits-1) - 1
        self.q_min = -2**(bits-1)
    
    def quantize(self):
        """逐列量化"""
        out_features, in_features = self.weight.shape
        quantized = np.zeros_like(self.weight)
        
        for col in range(in_features):
            # 计算当前列的最优量化值
            best_error = float('inf')
            best_quant = None
            
            # 贪心搜索（简化：只搜索几个候选值）
            w_col = self.weight[:, col]
            h_diag = np.diag(self.hessian)[col]
            
            # 简化：均匀量化
            w_abs_max = np.max(np.abs(w_col))
            if w_abs_max == 0:
                continue
            
            scale = w_abs_max / self.q_max
            quant_col = np.clip(np.round(w_col / scale), self.q_min, self.q_max)
            quant_col = quant_col * scale
            
            quantized[:, col] = quant_col
        
        return quantized
    
    def quantization_error(self, quantized):
        """计算量化误差（加权 Hessian）"""
        error = self.weight - quantized
        weighted_error = error @ self.hessian @ error.T
        return weighted_error
```

---

## 1.2 知识蒸馏

### 1.2.1 黑盒蒸馏（Logits Distillation）

```python
"""
知识蒸馏（Knowledge Distillation）—— 小模型学习大模型

核心思想：
- 大模型（教师）的输出包含"暗知识"（dark knowledge）
- 小模型（学生）不仅学习真实标签，还学习教师的输出分布
- 温度参数 T 控制输出的平滑程度

损失函数：
L = α · L_CE(y, ŷ_student) + (1-α) · T² · L_CE(softmax(T·z_teacher), softmax(T·z_student))

其中：
- L_CE: 交叉熵损失
- z: logits（未归一化的输出）
- T: 温度参数（T > 1 时输出更平滑）
- α: 权重平衡参数（通常 0.1-0.3）

为什么 T > 1 有效？
- T=1 时：softmax 输出尖锐，大部分概率集中在正确类别
- T=10 时：softmax 输出平滑，所有类别都有非零概率
- 平滑输出包含类别之间的关系信息（"这个样本像猫但不像狗"）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class DistillationLoss(nn.Module):
    """蒸馏损失"""
    
    def __init__(self, alpha=0.3, temperature=4.0):
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
    
    def forward(self, student_logits, teacher_logits, labels):
        """
        Args:
            student_logits: (batch, num_classes) 学生 logits
            teacher_logits: (batch, num_classes) 教师 logits
            labels: (batch,) 真实标签
        
        Returns:
            loss: 蒸馏损失
        """
        # 标准交叉熵（只看标签）
        ce_loss = F.cross_entropy(student_logits, labels)
        
        # 蒸馏损失（学习教师分布）
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=-1)
        student_probs = F.log_softmax(student_logits / self.temperature, dim=-1)
        
        distill_loss = (self.temperature ** 2) * F.kl_div(
            student_probs, teacher_probs, reduction='batchmean'
        )
        
        # 加权组合
        loss = self.alpha * ce_loss + (1 - self.alpha) * distill_loss
        
        return loss
```

### 1.2.2 白盒蒸馏（Feature Distillation）

```python
"""
白盒蒸馏 —— 不仅学习输出，还学习中间特征

两种白盒蒸馏：
1. 特征对齐：学生中间层输出 ≈ 教师中间层输出
2. 关系蒸馏：学生样本间关系 ≈ 教师样本间关系

关系蒸馏（Attention Transfer）：
- 提取教师 attention map
- 学生 attention map 学习匹配教师
- 捕获模型的"注意力模式"
"""

class FeatureDistillation(nn.Module):
    """特征蒸馏"""
    
    def __init__(self, student_layers, teacher_layers):
        super().__init__()
        # 投影层：将学生特征映射到教师特征维度
        self.projection = nn.ModuleDict({
            f'student_{i}': nn.Linear(student_dim, teacher_dim)
            for i, (student_dim, teacher_dim) in zip(student_layers, teacher_layers)
        })
    
    def forward(self, student_features, teacher_features):
        """
        Args:
            student_features: dict[str, Tensor] 学生各层特征
            teacher_features: dict[str, Tensor] 教师各层特征
        
        Returns:
            loss: 特征蒸馏损失
        """
        loss = 0.0
        for key in student_features:
            # 投影学生特征到教师维度
            student_feat = self.projection[f'student_{key}'](student_features[key])
            teacher_feat = teacher_features[key]
            
            # MSE 损失
            loss += F.mse_loss(student_feat, teacher_feat.detach())
        
        return loss
```

---

## 📋 阶段学习清单

### 从零实现
- [ ] INT8 对称量化
- [ ] INT4 GPTQ 量化（简化版）
- [ ] 结构化剪枝（通道级）
- [ ] 知识蒸馏（黑盒 + 白盒）

### 实践项目
- [ ] 对 LLaMA-7B 做 INT8 PTQ，评估 perplexity 变化
- [ ] 对 LLaMA-7B 做 GPTQ INT4 量化，评估推理速度提升
- [ ] 用蒸馏将 7B 模型压缩到 350M 参数

### 论文精读
- [ ] AWQ (2023) — 激活感知权重量化
- [ ] GPTQ (2022) — 生成式后训练量化
- [ ] Knowledge Distillation (Hinton et al., 2015)

---

> **参考来源**：本阶段基于 AWQ、GPTQ、TinyLlama 的压缩实践深度定制。
