# 阶段二：从零实现深度学习框架

> **目标**：不依赖 PyTorch/TensorFlow，从零实现一个支持自动微分的深度学习框架  
> **时长**：6-8 周（全职）  
> **核心产出**：一个完整的微型深度学习框架（Tensor + Autograd + Optimizer + NN Layers）

---

## 🏗️ 框架架构设计

```
深度学习框架架构
├── Tensor（张量核心）⭐⭐⭐
│   ├── 多维数组存储
│   ├── 自动微分（Autograd）⭐⭐⭐
│   ├── 运算符重载
│   └── GPU 支持（可选）
├── Autograd（自动微分引擎）⭐⭐⭐
│   ├── 计算图（Computational Graph）
│   ├── 反向传播（Backpropagation）
│   ├── 梯度累积
│   └── 梯度检查（Gradient Checking）
├── Optimizer（优化器）⭐⭐⭐
│   ├── SGD with Momentum
│   ├── Adam / AdamW
│   ├── Learning Rate Scheduler
│   └── 梯度裁剪
├── NN Layers（神经网络层）⭐⭐⭐
│   ├── Linear / Dense
│   ├── Conv2d
│   ├── LayerNorm / GroupNorm
│   ├── Activation（ReLU, GELU, SwiGLU）
│   ├── Embedding
│   └── MultiHeadAttention
├── Loss Functions（损失函数）⭐⭐
│   ├── CrossEntropyLoss
│   ├── MSE / L1
│   └── Label Smoothing
└── Training Loop（训练循环）⭐⭐
    ├── DataLoader
    ├── Batch Normalization
    └── Checkpoint 管理
```

---

## 1.1 Tensor — 张量核心

### 1.1.1 张量实现

```python
"""
Tensor 类 — 深度学习框架的核心

设计原则：
1. 支持多维数组操作（shape, reshape, transpose 等）
2. 支持运算符重载（+ - * /）
3. 支持链式求导（autograd）
4. 支持 GPU 加速（可选）
"""
import numpy as np
from typing import Optional, Tuple, List
import math

class Tensor:
    """深度学习张量（支持自动微分）"""
    
    def __init__(self, data: np.ndarray, requires_grad: bool = False):
        """
        初始化 Tensor
        
        Args:
            data: numpy 数组或标量
            requires_grad: 是否需要计算梯度
        """
        self.data = np.asarray(data, dtype=np.float32)
        self.requires_grad = requires_grad
        self.grad: Optional['Tensor'] = None  # 梯度
        self._grad_fn = None  # 梯度函数（反向传播时调用）
        self._children = []  # 用于构建计算图
    
    def __repr__(self):
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"
    
    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape
    
    @property
    def ndim(self) -> int:
        return self.data.ndim
    
    @property
    def numel(self) -> int:
        return self.data.size
    
    # ==================== 基本操作 ====================
    
    def sum(self, axis=None, keepdims=False):
        """求和"""
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), 
                     requires_grad=self.requires_grad)
        out._grad_fn = lambda grad: _sum_grad(self, grad, axis, keepdims)
        if self.requires_grad:
            self._register_grad_fn(out)
        return out
    
    def mean(self, axis=None, keepdims=False):
        """求均值"""
        out = Tensor(self.data.mean(axis=axis, keepdims=keepdims),
                     requires_grad=self.requires_grad)
        out._grad_fn = lambda grad: _mean_grad(self, grad, axis, keepdims)
        if self.requires_grad:
            self._register_grad_fn(out)
        return out
    
    def reshape(self, *shape):
        """重塑张量形状"""
        out = Tensor(self.data.reshape(shape), requires_grad=self.requires_grad)
        out._grad_fn = lambda grad: _reshape_grad(self, grad, self.shape)
        if self.requires_grad:
            self._register_grad_fn(out)
        return out
    
    def transpose(self, *axes):
        """转置"""
        out = Tensor(self.data.transpose(axes), requires_grad=self.requires_grad)
        out._grad_fn = lambda grad: _transpose_grad(self, grad, axes)
        if self.requires_grad:
            self._register_grad_fn(out)
        return out
    
    def squeeze(self, axis=None):
        """压缩维度"""
        out = Tensor(self.data.squeeze(axis), requires_grad=self.requires_grad)
        out._grad_fn = lambda grad: _squeeze_grad(self, grad, axis)
        if self.requires_grad:
            self._register_grad_fn(out)
        return out
    
    # ==================== 算术运算 ====================
    
    def __add__(self, other):
        other = self._to_tensor(other)
        out = Tensor(self.data + other.data, requires_grad=True)
        out._grad_fn = lambda grad: _add_grad(self, other, grad)
        self._register_grad_fn(out)
        other._register_grad_fn(out)
        return out
    
    def __radd__(self, other):
        return self.__add__(other)
    
    def __sub__(self, other):
        other = self._to_tensor(other)
        out = Tensor(self.data - other.data, requires_grad=True)
        out._grad_fn = lambda grad: _sub_grad(self, other, grad)
        self._register_grad_fn(out)
        other._register_grad_fn(out)
        return out
    
    def __rsub__(self, other):
        other = self._to_tensor(other)
        return other.__sub__(self)
    
    def __mul__(self, other):
        other = self._to_tensor(other)
        out = Tensor(self.data * other.data, requires_grad=True)
        out._grad_fn = lambda grad: _mul_grad(self, other, grad)
        self._register_grad_fn(out)
        other._register_grad_fn(out)
        return out
    
    def __rmul__(self, other):
        return self.__mul__(other)
    
    def __matmul__(self, other):
        """矩阵乘法 @"""
        other = self._to_tensor(other)
        out = Tensor(np.matmul(self.data, other.data), requires_grad=True)
        out._grad_fn = lambda grad: _matmul_grad(self, other, grad)
        self._register_grad_fn(out)
        other._register_grad_fn(out)
        return out
    
    def __truediv__(self, other):
        other = self._to_tensor(other)
        out = Tensor(self.data / other.data, requires_grad=True)
        out._grad_fn = lambda grad: _div_grad(self, other, grad)
        self._register_grad_fn(out)
        other._register_grad_fn(out)
        return out
    
    def __pow__(self, power):
        out = Tensor(self.data ** power, requires_grad=True)
        out._grad_fn = lambda grad: _pow_grad(self, grad, power)
        self._register_grad_fn(out)
        return out
    
    def __neg__(self):
        out = Tensor(-self.data, requires_grad=True)
        out._grad_fn = lambda grad: _neg_grad(self, grad)
        self._register_grad_fn(out)
        return out
    
    def __getitem__(self, idx):
        out = Tensor(self.data[idx], requires_grad=self.requires_grad)
        if self.requires_grad:
            out._grad_fn = lambda grad: _getitem_grad(self, grad, idx)
            self._register_grad_fn(out)
        return out
    
    def __setitem__(self, idx, value):
        self.data[idx] = self._to_tensor(value).data
    
    # ==================== 工具方法 ====================
    
    @staticmethod
    def zeros(*shape, requires_grad=False):
        return Tensor(np.zeros(shape, dtype=np.float32), requires_grad)
    
    @staticmethod
    def ones(*shape, requires_grad=False):
        return Tensor(np.ones(shape, dtype=np.float32), requires_grad)
    
    @staticmethod
    def randn(*shape, requires_grad=False):
        return Tensor(np.random.randn(*shape).astype(np.float32), requires_grad)
    
    @staticmethod
    def eye(size, requires_grad=False):
        return Tensor(np.eye(size, dtype=np.float32), requires_grad)
    
    def detach(self):
        """脱离计算图"""
        return Tensor(self.data.copy(), requires_grad=False)
    
    def numpy(self) -> np.ndarray:
        """转换为 numpy 数组"""
        return self.data.copy()
    
    def to(self, device='cpu'):
        """移动到指定设备（简化版）"""
        return self  # 简化实现，暂不支持 GPU
    
    def _to_tensor(self, other):
        """将 other 转换为 Tensor"""
        if isinstance(other, Tensor):
            return other
        return Tensor(np.array(other, dtype=np.float32), requires_grad=False)
    
    def _register_grad_fn(self, out):
        """注册梯度函数"""
        if out._grad_fn is not None:
            out._children.append(self)
    
    def backward(self, grad_output: Optional['Tensor'] = None):
        """
        反向传播：计算所有参数的梯度
        
        Args:
            grad_output: 输出梯度（默认为 1.0）
        
        算法：拓扑排序 + 链式法则
        """
        if self.grad is not None:
            raise RuntimeError("Gradient already computed")
        
        # 初始化梯度
        self.grad = grad_output if grad_output is not None else Tensor(np.ones_like(self.data))
        
        # 拓扑排序（反向遍历计算图）
        topo_order = self._topological_sort()
        
        # 反向传播
        for node in topo_order:
            if node._grad_fn is None:
                continue
            grad = node.grad
            if grad is None:
                continue
            grad = node._grad_fn(grad)
            # 累加梯度（因为一个节点可能被多次使用）
            if node is not self:
                if node.grad is None:
                    node.grad = grad
                else:
                    node.grad = Tensor(node.grad.data + grad.data, requires_grad=False)
    
    def _topological_sort(self) -> List['Tensor']:
        """对计算图进行拓扑排序（反向）"""
        visited = set()
        result = []
        
        def visit(tensor):
            if id(tensor) in visited:
                return
            visited.add(id(tensor))
            for child in tensor._children:
                visit(child)
            result.append(tensor)
        
        visit(self)
        return result[::-1]  # 反向：从输出到输入
    
    def zero_grad(self):
        """清零梯度"""
        if self.grad is not None:
            self.grad = Tensor(np.zeros_like(self.grad.data))
    
    def norm(self, p=2):
        """计算 Lp 范数"""
        if p == 2:
            return Tensor(np.sqrt(np.sum(self.data ** 2)), requires_grad=False)
        elif p == 1:
            return Tensor(np.sum(np.abs(self.data)), requires_grad=False)
        else:
            raise ValueError(f"Unsupported norm: {p}")
```

### 1.1.2 梯度函数实现

```python
"""
梯度函数：每个操作的反向传播规则

核心原则：链式法则
- 如果 z = f(x)，则 dz/dx = df/dx
- 如果 z = x + y，则 dz/dx = 1, dz/dy = 1
"""

def _add_grad(self: Tensor, other: Tensor, grad: Tensor) -> Tensor:
    """加法梯度：dz/dx = 1, dz/dy = 1"""
    # 广播梯度到 self 的形状
    grad_self = np.broadcast_to(grad.data, self.shape).copy()
    grad_other = np.broadcast_to(grad.data, other.shape).copy()
    return Tensor(grad_self), Tensor(grad_other)

def _sub_grad(self: Tensor, other: Tensor, grad: Tensor) -> Tensor:
    """减法梯度：dz/dx = 1, dz/dy = -1"""
    grad_self = np.broadcast_to(grad.data, self.shape).copy()
    grad_other = np.broadcast_to(-grad.data, other.shape).copy()
    return Tensor(grad_self), Tensor(grad_other)

def _mul_grad(self: Tensor, other: Tensor, grad: Tensor) -> Tensor:
    """乘法梯度：d(x*y)/dx = y, d(x*y)/dy = x"""
    grad_self = np.broadcast_to(other.data * grad.data, self.shape).copy()
    grad_other = np.broadcast_to(self.data * grad.data, other.shape).copy()
    return Tensor(grad_self), Tensor(grad_other)

def _matmul_grad(self: Tensor, other: Tensor, grad: Tensor) -> Tensor:
    """矩阵乘法梯度：d(A@B)/dA = dB^T, d(A@B)/dB = A^T"""
    grad_self = grad.data @ self.data.T  # d(L)/dA = dL/dZ @ dZ/dA = g @ B^T
    grad_other = self.data.T @ grad.data  # d(L)/dB = A^T @ dL/dZ = A^T @ g
    return Tensor(grad_self), Tensor(grad_other)

def _reshape_grad(self: Tensor, grad: Tensor, original_shape: Tuple[int, ...]) -> Tensor:
    """reshape 梯度：reshape 的逆操作"""
    return Tensor(grad.data.reshape(original_shape))

def _transpose_grad(self: Tensor, grad: Tensor, axes: Tuple[int, ...]) -> Tensor:
    """转置梯度：逆转置"""
    inv_axes = np.argsort(axes)
    return Tensor(grad.data.transpose(inv_axes))

def _sum_grad(self: Tensor, grad: Tensor, axis=None, keepdims=False) -> Tensor:
    """sum 梯度：广播"""
    if axis is None:
        return Tensor(np.broadcast_to(grad.data, self.shape))
    new_axis = axis if keepdims else None
    return Tensor(np.broadcast_to(grad.data, self.shape).reshape(self.shape))

def _mean_grad(self: Tensor, grad: Tensor, axis=None, keepdims=False) -> Tensor:
    """mean 梯度：sum 梯度 / 元素数"""
    if axis is None:
        n = self.numel
    else:
        n = self.shape[axis] if keepdims else self.shape[axis]
    return Tensor(grad.data / n)

def _div_grad(self: Tensor, other: Tensor, grad: Tensor) -> Tensor:
    """除法梯度：d(x/y)/dx = 1/y, d(x/y)/dy = -x/y^2"""
    grad_self = grad.data / other.data
    grad_other = -self.data * grad.data / (other.data ** 2)
    return Tensor(np.broadcast_to(grad_self, self.shape)), \
           Tensor(np.broadcast_to(grad_other, other.shape))

def _neg_grad(self: Tensor, grad: Tensor) -> Tensor:
    """取反梯度：d(-x)/dx = -1"""
    return Tensor(-grad.data)
```

---

## 1.2 神经网络层实现

### 1.2.1 Linear 层

```python
"""
Linear 层：y = xW^T + b

这是所有神经网络的基础构建块。
理解它的反向传播是理解整个框架的关键。
"""

class Linear:
    """全连接层"""
    
    def __init__(self, in_features: int, out_features: int, 
                 weight_init='kaiming', bias=True):
        """
        初始化 Linear 层
        
        Args:
            in_features: 输入维度
            out_features: 输出维度
            weight_init: 权重初始化方式 ('kaiming', 'xavier', 'zero')
            bias: 是否使用偏置
        """
        if weight_init == 'kaiming':
            # Kaiming 初始化：适合 ReLU 系列激活
            limit = math.sqrt(6.0 / (in_features + out_features))
            self.weight = Tensor(np.random.uniform(-limit, limit, (out_features, in_features)), 
                                 requires_grad=True)
        elif weight_init == 'xavier':
            # Xavier 初始化：适合 tanh/sigmoid
            limit = math.sqrt(6.0 / (in_features + out_features))
            self.weight = Tensor(np.random.uniform(-limit, limit, (out_features, in_features)),
                                 requires_grad=True)
        else:
            self.weight = Tensor(np.zeros((out_features, in_features)), requires_grad=True)
        
        if bias:
            self.bias = Tensor(np.zeros(out_features), requires_grad=True)
        else:
            self.bias = None
    
    def forward(self, x: Tensor) -> Tensor:
        """前向传播：y = xW^T + b"""
        # x: (batch, in_features) → (batch, out_features)
        output = x @ self.weight.T
        if self.bias is not None:
            output = output + self.bias
        return output
    
    def parameters(self) -> List[Tensor]:
        """返回所有可训练参数"""
        params = [self.weight]
        if self.bias is not None:
            params.append(self.bias)
        return params
    
    def __repr__(self):
        return f"Linear(in={self.weight.shape[1]}, out={self.weight.shape