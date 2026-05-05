# 阶段三：经典神经网络架构

> **目标**：深入理解 CNN、RNN、Attention 三大经典架构，从零实现核心组件  
> **时长**：4-6 周（全职）  
> **核心产出**：从零实现 ResNet、LSTM、Self-Attention

---

## 🏗️ 架构全景

```
经典神经网络架构
├── CNN（卷积神经网络）⭐⭐⭐
│   ├── 卷积层 / 池化层
│   ├── BatchNorm / LayerNorm
│   ├── ResNet / DenseNet
│   └── 感受野与卷积核设计
├── RNN（循环神经网络）⭐⭐⭐
│   ├── LSTM / GRU
│   ├── 双向 RNN
│   └── 序列建模理论
├── Attention 机制 ⭐⭐⭐⭐⭐
│   ├── Scaled Dot-Product Attention
│   ├── Multi-Head Attention
│   ├── Relative Position Encoding
│   └── Sparse Attention
└── 架构对比
    ├── 计算复杂度分析
    ├── 表达能力理论
    └── 适用场景分析
```

---

## 1.1 CNN — 卷积神经网络

### 1.1.1 卷积层的完整实现

```python
"""
卷积层（Conv2d）—— 从零实现

关键设计决策：
1. 使用 im2col 将卷积转换为矩阵乘法（性能优化）
2. 支持多种 padding、stride、dilation
3. 反向传播需要计算权重梯度、输入梯度、偏置梯度
"""
import numpy as np

class Conv2d:
    """二维卷积层"""
    
    def __init__(self, in_channels, out_channels, kernel_size, 
                 stride=1, padding=0, dilation=1, bias=True):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        
        # Kaiming 初始化
        limit = np.sqrt(6.0 / (in_channels * np.prod(self.kernel_size) + out_channels))
        self.weight = np.random.uniform(-limit, limit, 
                                         (out_channels, in_channels, *self.kernel_size))
        
        if bias:
            self.bias = np.zeros(out_channels)
        else:
            self.bias = None
        
        # 缓存用于反向传播
        self._cache = {}
    
    def forward(self, x):
        """
        前向传播：使用 im2col 优化
        
        Args:
            x: (batch, in_channels, H, W)
        Returns:
            (batch, out_channels, H', W')
        """
        batch_size, C, H, W = x.shape
        kH, kW = self.kernel_size
        sH, sW = self.stride, self.stride
        dH, dW = self.dilation, self.dilation
        
        # 计算输出尺寸
        H_out = (H + 2 * self.padding - dH * (kH - 1) - 1) // sH + 1
        W_out = (W + 2 * self.padding - dW * (kW - 1) - 1) // sW + 1
        
        # im2col：将输入展平为矩阵
        col = self._im2col(x, kH, kW, sH, sW, self.padding, dH, dW)
        
        # 矩阵乘法：col @ weight_flat.T
        weight_flat = self.weight.reshape(out_channels, -1)
        out_col = col @ weight_flat.T
        
        # 重塑输出
        output = out_col.reshape(batch_size, H_out, W_out, out_channels).transpose(0, 3, 1, 2)
        
        if self.bias is not None:
            output += self.bias.reshape(1, -1, 1, 1)
        
        # 缓存
        self._cache = {
            'input': x, 'col': col, 'weight_flat': weight_flat,
            'output': output, 'input_shape': (batch_size, C, H, W)
        }
        
        return output
    
    def backward(self, grad_output):
        """
        反向传播
        
        Returns:
            grad_input: 输入梯度
        """
        x = self._cache['input']
        col = self._cache['col']
        weight_flat = self._cache['weight_flat']
        batch_size, C, H, W = self._cache['input_shape']
        kH, kW = self.kernel_size
        
        # 权重梯度
        grad_weight = grad_output.transpose(0, 2, 3, 1).flatten() @ col
        grad_weight = grad_weight.reshape(self.weight.shape)
        
        # 偏置梯度
        if self.bias is not None:
            grad_bias = grad_output.sum(axis=(0, 2, 3))
        
        # 输入梯度
        grad_col = grad_output.transpose(0, 2, 3, 1).flatten() @ weight_flat
        grad_input = self._col2im(grad_col, x.shape, kH, kW, self.stride, 
                                   self.padding, self.dilation)
        
        self.grad_weight = grad_weight
        if self.bias is not None:
            self.grad_bias = grad_bias
        self.grad_input = grad_input
        
        return grad_input
    
    def _im2col(self, x, kH, kW, sH, sW, padding, dH, dW):
        """im2col 转换"""
        pad_x = np.pad(x, ((0,0), (0,0), (padding,padding), (padding,padding)), mode='constant')
        batch, C, H, W = pad_x.shape
        H_out = (H - dH * (kH - 1) - 1) // sH + 1
        W_out = (W - dW * (kW - 1) - 1) // sW + 1
        
        col = np.zeros((batch * H_out * W_out, C * kH * kW))
        
        for i in range(H_out):
            for j in range(W_out):
                h_start = i * sH
                w_start = j * sW
                col_block = pad_x[:, :, h_start:h_start+dH*kH:dH, w_start:w_start+dW*kW:dW]
                col[i * W_out + j] = col_block.reshape(-1)
        
        return col
    
    def _col2im(self, col, x_shape, kH, kW, sH, sW, padding, dH, dW):
        """col2im 逆转换"""
        batch, C, H, W = x_shape
        H_out = (H + 2 * padding - dH * (kH - 1) - 1) // sH + 1
        W_out = (W + 2 * padding - dW * (kW - 1) - 1) // sW + 1
        
        grad = np.zeros(x_shape)
        
        for i in range(H_out):
            for j in range(W_out):
                h_start = i * sH
                w_start = j * sW
                col_block = col[i * W_out + j].reshape(C, kH, kW)
                grad[:, :, h_start:h_start+dH*kH:dH, w_start:w_start+dW*kW:dW] += col_block
        
        return grad
```

### 1.1.2 ResNet 残差连接

```python
"""
残差连接（Residual Connection）—— Transformer 的基石

核心思想：H(x) = F(x) + x

数学推导：
- 传统网络：y = f(Wx)，梯度 dy/dx = f'(Wx) · W
- 残差网络：y = x + f(Wx)，梯度 dy/dx = I + f'(Wx) · W
  → 梯度始终包含 I（单位矩阵），缓解梯度消失
"""

class ResidualBlock(nn.Module):
    """ResNet 残差块"""
    
    def __init__(self, channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.downsample = downsample
    
    def forward(self, x):
        identity = x
        if self.downsample:
            identity = self.downsample(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += identity  # 残差连接
        out = self.relu(out)
        
        return out
```

---

## 1.2 RNN — 循环神经网络

### 1.2.1 LSTM 完整实现

```python
"""
LSTM（Long Short-Term Memory）—— 解决 RNN 梯度消失

LSTM 门控机制：
- 遗忘门 f_t = σ(W_f · [h_{t-1}, x_t] + b_f)
- 输入门 i_t = σ(W_i · [h_{t-1}, x_t] + b_i)
- 候选记忆 C̃_t = tanh(W_C · [h_{t-1}, x_t] + b_C)
- 记忆细胞 C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t
- 输出门 o_t = σ(W_o · [h_{t-1}, x_t] + b_o)
- 隐藏状态 h_t = o_t ⊙ tanh(C_t)

参数量：4 × (input_size + hidden_size) × hidden_size
（比 vanilla RNN 的 2× 多，但梯度更稳定）
"""

class LSTMCell:
    """单个 LSTM 细胞"""
    
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # 四个门共享权重矩阵（优化：合并计算）
        # [f, i, C̃, o] = W · [h_{t-1}, x_t] + b
        total_size = input_size + hidden_size
        self.W = np.random.randn(4 * hidden_size, total_size) * 0.01
        self.b = np.zeros(4 * hidden_size)
        
        # 缓存
        self._cache = {}
    
    def forward(self, x, h_prev, c_prev):
        """
        Args:
            x: (batch, input_size)
            h_prev: (batch, hidden_size)
            c_prev: (batch, hidden_size)
        Returns:
            h_t, c_t
        """
        combined = np.concatenate([h_prev, x], axis=1)
        gates = combined @ self.W.T + self.b  # (batch, 4*hidden_size)
        
        # 分割为四个门
        f = self._sigmoid(gates[:, :self.hidden_size])  # 遗忘门
        i = self._sigmoid(gates[:, self.hidden_size:2*self.hidden_size])  # 输入门
        c_tilde = np.tanh(gates[:, 2*self.hidden_size:3*self.hidden_size])  # 候选
        o = self._sigmoid(gates[:, 3*self.hidden_size:])  # 输出门
        
        # 更新记忆细胞和隐藏状态
        c_t = f * c_prev + i * c_tilde
        h_t = o * np.tanh(c_t)
        
        self._cache = {
            'x': x, 'h_prev': h_prev, 'c_prev': c_prev,
            'combined': combined, 'gates': gates,
            'f': f, 'i': i, 'c_tilde': c_tilde, 'o': o,
            'c_t': c_t, 'h_t': h_t
        }
        
        return h_t, c_t
    
    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -20, 20)))
```

---

## 1.3 Attention 机制

### 1.3.1 Scaled Dot-Product Attention

```python
"""
Scaled Dot-Product Attention —— Transformer 的核心

公式：Attention(Q, K, V) = softmax(QK^T / √d_k) V

为什么需要 √d_k 缩放？
- 当 d_k 很大时，QK^T 的点积方差 ≈ d_k
- 大的点积进入 softmax 后梯度趋近于 0（饱和区）
- 缩放后方差 ≈ 1，梯度稳定
- 数学推导：Var(QK^T) = Σ Var(q_i · k_i) = d_k · 1 = d_k
  所以除以 √d_k 使 Var ≈ 1
"""

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    缩放点积注意力
    
    Args:
        Q: (batch, heads, seq_len, head_dim)
        K: (batch, heads, seq_len, head_dim)
        V: (batch, heads, seq_len, head_dim)
        mask: 可选的掩码（防止看到未来 token）
    
    Returns:
        output: (batch, heads, seq_len, head_dim)
        attention_weights: (batch, heads, seq_len, seq_len)
    """
    d_k = Q.shape[-1]
    
    # 计算注意力分数
    scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(d_k)  # (batch, heads, seq, seq)
    
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    
    # Softmax
    attn_weights = torch.softmax(scores, dim=-1)  # (batch, heads, seq, seq)
    
    # 加权求和
    output = torch.matmul(attn_weights, V)  # (batch, heads, seq, head_dim)
    
    return output, attn_weights
```

### 1.3.2 Multi-Head Attention

```python
"""
Multi-Head Attention —— 让模型在不同表示子空间中联合注意力

核心思想：
- 将 d_model 维度拆分为 h 个 head，每个 head 在 d_model/h 维空间中做注意力
- 每个 head 学习不同的"视角"
- 最后线性组合所有 head 的输出

参数量：4 × d_model²（vs single-head: 3 × d_model²）
但表达能力更强，因为每个 head 可以专注于不同的模式
"""

class MultiHeadAttention(nn.Module):
    """多头注意力"""
    
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        # 四个线性层：Q, K, V 投影 + 输出投影
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
    
    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)
        
        # Step 1: 线性投影
        Q = self.W_q(Q)  # (batch, seq, d_model)
        K = self.W_k(K)
        V = self.W_v(V)
        
        # Step 2: 拆分为多头
        Q = Q.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)  # (batch, heads, seq, d_k)
        K = K.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        # Step 3: 注意力计算
        attn_output, attn_weights = scaled_dot_product_attention(Q, K, V, mask)
        
        # Step 4: 合并多头
        attn_output = attn_output.transpose(1, 2).contiguous()  # (batch, seq, heads, d_k)
        attn_output = attn_output.view(batch_size, -1, self.d_model)  # (batch, seq, d_model)
        
        # Step 5: 输出投影
        output = self.W_o(attn_output)
        
        return output, attn_weights
```

---

## 📋 阶段学习清单

### 从零实现
- [ ] Conv2d（含 im2col 优化）
- [ ] BatchNorm / LayerNorm
- [ ] ResNet 残差块
- [ ] LSTM Cell
- [ ] Scaled Dot-Product Attention
- [ ] Multi-Head Attention

### 论文精读
- [ ] Deep Residual Learning (ResNet, 2015)
- [ ] LSTM (1997) — 原始论文
- [ ] Attention Is All You Need (2017)

### 理论分析
- [ ] 为什么残差连接能缓解梯度消失
- [ ] 为什么 Attention