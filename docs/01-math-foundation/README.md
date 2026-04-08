# 阶段一：数学与编程基础

> **目标**: 建立坚实的数学基础和 Python 编程能力  
> **时长**: 1-2 个月（全职）或 2-3 个月（兼职）  
> **前置要求**: 无（从零开始）

---

## 📐 数学基础

### 1.1 线性代数

#### 核心概念
- 向量、矩阵、张量运算
- 特征值与特征向量
- 矩阵分解（SVD、QR、Cholesky）
- 线性变换

#### 学习资源

| 资源类型 | 名称 | 链接 | 说明 |
|---------|------|------|------|
| 📺 视频课程 | 3Blue1Brown - 线性代数 | [3Blue1Brown](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) | 直观理解，强烈推荐 |
| 📖 教材 | Linear Algebra Done Right | [Amazon](https://www.amazon.com/Linear-Algebra-Done-Right/dp/3319110788) | 理论扎实 |
| 📚 在线课程 | MIT 18.06 | [MIT OCW](https://ocw.mit.edu/courses/mathematics/18-06-linear-algebra-spring-2010/) | 经典课程 |
| 💻 实践 | NumPy 官方文档 | [NumPy Docs](https://numpy.org/doc/stable/user/index.html) | 代码实践 |

#### 必做练习
```python
# 1. 实现矩阵乘法（不使用 numpy）
def matrix_multiply(A, B):
    pass

# 2. 实现特征值计算（使用幂迭代法）
def power_iteration(A, num_iterations=1000):
    pass

# 3. 使用 numpy 验证结果
import numpy as np
A = np.random.rand(5, 5)
```

#### 评估标准
- ✅ 能手动计算矩阵运算
- ✅ 理解特征值/特征向量的几何意义
- ✅ 熟练使用 NumPy 进行矩阵操作

---

### 1.2 概率与统计

#### 核心概念
- 概率分布（正态、二项、泊松等）
- 条件概率与贝叶斯定理
- 期望、方差、协方差
- 最大似然估计
- 假设检验

#### 学习资源

| 资源类型 | 名称 | 链接 | 说明 |
|---------|------|------|------|
| 📺 视频课程 | Khan Academy 概率统计 | [Khan Academy](https://www.khanacademy.org/math/statistics-probability) | 入门友好 |
| 📖 教材 | Introduction to Probability | [MIT OCW](https://ocw.mit.edu/courses/mathematics/18-05-introduction-to-probability-and-statistics-spring-2014/) | MIT 经典教材 |
| 📚 在线课程 | Stanford CS109 | [CS109](https://online.stat.psu.edu/stat414) | 进阶学习 |
| 💻 实践 | SciPy 统计模块 | [SciPy Docs](https://docs.scipy.org/doc/scipy/reference/stats.html) | 代码实践 |

#### 必做练习
```python
# 1. 实现贝叶斯定理
def bayes_theorem(p_a, p_b, p_b_given_a):
    pass

# 2. 从正态分布采样并可视化
import numpy as np
import matplotlib.pyplot as plt
data = np.random.normal(0, 1, 10000)
plt.hist(data, bins=100, density=True)

# 3. 计算置信区间
from scipy import stats
data = np.random.randn(100)
mean = np.mean(data)
ci = stats.t.interval(0.95, len(data)-1, loc=mean, scale=stats.sem(data))
```

#### 评估标准
- ✅ 理解条件概率和贝叶斯定理
- ✅ 能计算常见分布的期望和方差
- ✅ 熟练使用 SciPy 进行统计分析

---

### 1.3 微积分

#### 核心概念
- 导数与偏导数
- 链式法则
- 梯度与方向导数
- 积分基础

#### 学习资源

| 资源类型 | 名称 | 链接 | 说明 |
|---------|------|------|------|
| 📺 视频课程 | 3Blue1Brown - 微积分 | [3Blue1Brown](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr) | 直观理解 |
| 📚 在线课程 | MIT 18.01 | [MIT OCW](https://ocw.mit.edu/courses/mathematics/18-01sc-single-variable-calculus-fall-2010/) | 系统学习 |
| 💻 实践 | PyTorch Autograd | [PyTorch Docs](https://pytorch.org/docs/stable/autograd.html) | 自动微分 |

#### 必做练习
```python
# 1. 手动计算导数
def derivative(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

# 2. 使用 PyTorch 自动微分
import torch
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2
y.backward()
print(x.grad)  # 输出 4.0
```

---

## 💻 编程基础

### 2.1 Python 精通

#### 核心能力
- 数据结构（列表、字典、集合、元组）
- 函数式编程
- 面向对象编程
- 装饰器与生成器
- 异常处理
- 文件操作

#### 学习资源

| 资源类型 | 名称 | 链接 | 说明 |
|---------|------|------|------|
| 📖 官方文档 | Python Tutorial | [Python Docs](https://docs.python.org/3/tutorial/) | 必读 |
| 📚 书籍 | Fluent Python | [O'Reilly](https://www.oreilly.com/library/view/fluent-python-2nd/9781492056348/) | Python 进阶 |
| 📖 书籍 | Effective Python | [Addison-Wesley](https://effectivepython.com/) | 最佳实践 |
| 💻 练习 | LeetCode Python | [LeetCode](https://leetcode.com/problemset/all/) | 算法练习 |

#### 必做练习
```python
# 1. 实现装饰器
def timer(func):
    def wrapper(*args, **kwargs):
        import time
        start = time.time()
        result = func(*args, **kwargs)
        print(f"Time: {time.time() - start}")
        return result
    return wrapper

# 2. 实现生成器
def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        yield a
        a, b = b, a + b

# 3. 实现上下文管理器
from contextlib import contextmanager

@contextmanager
def open_file(path):
    f = open(path, 'w')
    try:
        yield f
    finally:
        f.close()
```

#### 评估标准
- ✅ 能熟练使用 Python 标准库
- ✅ 理解装饰器、生成器、上下文管理器
- ✅ 能编写优雅、可维护的代码

---

### 2.2 数据结构与算法

#### 核心内容
- 时间复杂度与空间复杂度
- 数组、链表、栈、队列
- 树与图
- 排序与搜索算法
- 动态规划

#### 学习资源

| 资源类型 | 名称 | 链接 | 说明 |
|---------|------|------|------|
| 📚 书籍 | Introduction to Algorithms | [MIT Press](https://mitpress.mit.edu/9780262033848/introduction-to-algorithms/) | CLRS 经典教材 |
| 📺 视频课程 | MIT 6.006 | [MIT OCW](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-fall-2011/) | 算法经典 |
| 💻 练习 | LeetCode | [LeetCode](https://leetcode.com/) | 至少完成 100 题 |
| 📚 书籍 | Grokking Algorithms | [Manning](https://www.manning.com/books/grokking-algorithms) | 入门友好 |

#### 必做练习
```python
# 1. 实现快速排序
def quicksort(arr):
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + middle + quicksort(right)

# 2. 实现二叉树遍历
class TreeNode:
    def __init__(self, val=0):
        self.val = val
        self.left = None
        self.right = None

def inorder_traversal(root):
    result = []
    def dfs(node):
        if node:
            dfs(node.left)
            result.append(node.val)
            dfs(node.right)
    dfs(root)
    return result
```

#### 评估标准
- ✅ 能分析算法复杂度
- ✅ 掌握常见排序和搜索算法
- ✅ 能实现树与图的基本操作

---

## 📋 阶段一学习清单

### 数学基础
- [ ] 完成线性代数学习（3Blue1Brown + NumPy 实践）
- [ ] 完成概率统计学习（MIT 18.05 + SciPy 实践）
- [ ] 完成微积分学习（链式法则、梯度）
- [ ] 完成 3 个数学相关编程项目

### 编程基础
- [ ] 掌握 Python 核心特性（装饰器、生成器、OOP）
- [ ] 完成 LeetCode 100 题（至少 50 道中等难度）
- [ ] 阅读并理解 2 本 Python 进阶书籍
- [ ] 完成 2 个算法相关项目

### 综合项目
- [ ] **项目 1**: 实现一个小型机器学习库（从零实现线性回归、逻辑回归）
- [ ] **项目 2**: 实现一个数据分析工具（使用 Pandas、NumPy）
- [ ] **项目 3**: 实现一个图算法可视化工具（使用 NetworkX）

---

## 📊 阶段评估

### 理论测试
1. 解释特征值与特征向量的几何意义
2. 推导贝叶斯定理
3. 计算给定函数的梯度

### 代码测试
```python
# 测试题 1: 实现矩阵乘法
def matrix_multiply(A, B):
    """实现两个矩阵的乘法"""
    pass

# 测试题 2: 实现快速排序
def quicksort(arr):
    """实现快速排序算法"""
    pass

# 测试题 3: 实现贝叶斯分类器
class NaiveBayesClassifier:
    def fit(self, X, y):
        pass
    def predict(self, X):
        pass
```

### 项目评审
- 代码质量（可读性、可维护性）
- 功能完整性
- 测试覆盖
- 文档完善度

---

## 📚 推荐阅读顺序

1. **第 1-2 周**: 3Blue1Brown 线性代数 + NumPy 基础
2. **第 3-4 周**: 概率统计 + SciPy 实践
3. **第 5-6 周**: Python 核心特性 + LeetCode 基础题
4. **第 7-8 周**: 算法学习 + LeetCode 进阶题
5. **第 9-10 周**: 综合项目实践
6. **第 11-12 周**: 复习与评估

---

## ⚠️ 常见误区

1. ❌ **跳过数学直接学 AI**: 数学是理解 AI 的基础
2. ❌ **只看不练**: 必须动手写代码
3. ❌ **贪多嚼不烂**: 每个概念要彻底理解
4. ❌ **忽视代码质量**: 从一开始就培养良好习惯

---

## 🎯 下一步

完成本阶段后，进入 [阶段二：机器学习与深度学习](../02-ml-dl/README.md)

---

> **参考来源**: 本学习路径基于 MIT、Stanford 等顶尖高校课程要求，结合业界 AI 工程师技能要求制定。
