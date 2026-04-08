# 阶段二：机器学习与深度学习

> **目标**: 掌握机器学习原理、深度学习框架和核心算法  
> **时长**: 2-3 个月（全职）或 3-4 个月（兼职）  
> **前置要求**: 完成阶段一（数学与编程基础）

---

## 📚 机器学习基础

### 1.1 核心概念

#### 监督学习
- 线性回归与逻辑回归
- 支持向量机（SVM）
- 决策树与随机森林
- 梯度提升树（XGBoost、LightGBM）

#### 无监督学习
- K-Means 聚类
- 层次聚类
- 主成分分析（PCA）
- 高斯混合模型

#### 模型评估
- 交叉验证
- 混淆矩阵
- ROC 曲线与 AUC
- 过拟合与欠拟合

#### 学习资源

| 资源类型 | 名称 | 链接 | 说明 |
|---------|------|------|------|
| 📺 视频课程 | Andrew Ng ML | [Coursera](https://www.coursera.org/learn/machine-learning) | 经典入门 |
| 📚 书籍 | Pattern Recognition and Machine Learning | [Springer](https://www.springer.com/gp/book/9780387310732) | Bishop 经典教材 |
| 📚 书籍 | The Elements of Statistical Learning | [Springer](https://statweb.stanford.edu/~tibs/ElemStatLearn/) | Hastie 经典 |
| 💻 实践 | scikit-learn 文档 | [scikit-learn](https://scikit-learn.org/stable/) | 官方文档 |

#### 必做练习
```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. 实现完整的机器学习流程
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
print(confusion_matrix(y_test, y_pred))

# 2. 实现交叉验证
from sklearn.model_selection import cross_val_score
scores = cross_val_score(model, X, y, cv=5)
print(f"CV scores: {scores}")
```

---

### 1.2 深度学习基础

#### 神经网络基础
- 感知机与多层感知机（MLP）
- 反向传播算法
- 激活函数（ReLU、Sigmoid、Tanh）
- 损失函数（交叉熵、MSE）
- 优化算法（SGD、Adam）

#### 卷积神经网络（CNN）
- 卷积层、池化层
- 经典架构（LeNet、AlexNet、VGG、ResNet）
- 迁移学习

#### 学习资源

| 资源类型 | 名称 | 链接 | 说明 |
|---------|------|------|------|
| 📚 书籍 | Deep Learning | [MIT Press](https://www.deeplearningbook.org/) | Goodfellow 圣经 |
| 📺 视频课程 | Fast.ai | [fast.ai](https://course.fast.ai/) | 实践优先 |
| 📚 在线课程 | Stanford CS231n | [CS231n](http://cs231n.stanford.edu/) | CNN 经典 |
| 💻 实践 | PyTorch 教程 | [PyTorch](https://pytorch.org/tutorials/) | 官方教程 |

#### 必做练习
```python
import torch
import torch.nn as nn
import torch.optim as optim

# 1. 实现简单的 MLP
class MLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size):
        super().__init__()
        layers = []
        for i in range(len(hidden_sizes) - 1):
            layers.extend([
                nn.Linear(hidden_sizes[i], hidden_sizes[i+1]),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
        layers.append(nn.Linear(hidden_sizes[-1], output_size))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

# 2. 实现训练循环
def train_model(model, train_loader, criterion, optimizer):
    model.train()
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()

# 3. 实现 ResNet 残差块
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
    
    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = nn.functional.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        return nn.functional.relu(out)
```

---

## 🧠 深度学习框架

### 2.1 PyTorch 精通

#### 核心模块
- Tensor 操作与自动微分
- 自定义 Dataset 与 DataLoader
- 模型定义与训练循环
- 模型保存与加载
- GPU 加速

#### 学习资源

| 资源类型 | 名称 | 链接 | 说明 |
|---------|------|------|------|
| 📚 官方教程 | PyTorch Tutorials | [PyTorch](https://pytorch.org/tutorials/) | 必读 |
| 📚 书籍 | Deep Learning with PyTorch | [Packt](https://www.packtpub.com/product/deep-learning-with-pythorch-second-edition/9781838828968) | 实战指南 |
| 💻 实践 | PyTorch Lightning | [Lightning](https://lightning.ai/) | 高级用法 |

#### 必做练习
```python
from torch.utils.data import Dataset, DataLoader

# 1. 实现自定义 Dataset
class CustomDataset(Dataset):
    def __init__(self, data, targets):
        self.data = data
        self.targets = targets
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]

# 2. 实现数据增强
import torchvision.transforms as transforms
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2)
])

# 3. 使用 DataLoader 加速
dataset = CustomDataset(X_train, y_train)
loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=4)
```

---

### 2.2 实战项目

#### 项目 1: 图像分类
```python
# 目标：在 CIFAR-10 上达到 70%+ 准确率
# 要求：
# 1. 实现数据加载与增强
# 2. 构建 CNN 模型
# 3. 训练并评估
# 4. 可视化训练曲线
# 5. 使用迁移学习提升性能
```

#### 项目 2: 文本情感分析
```python
# 目标：在 IMDB 数据集上达到 85%+ 准确率
# 要求：
# 1. 实现文本预处理
# 2. 使用 Word2Vec 或 GloVe
# 3. 实现 LSTM/GRU 模型
# 4. 对比不同模型效果
```

#### 项目 3: 目标检测
```python
# 目标：使用 YOLO 或 Faster R-CNN
# 要求：
# 1. 数据标注与预处理
# 2. 模型训练
# 3. 推理与可视化
# 4. 性能优化
```

---

## 📊 阶段二学习清单

### 机器学习
- [ ] 完成 Andrew Ng ML 课程作业
- [ ] 实现 5 种以上经典 ML 算法（从零）
- [ ] 完成 scikit-learn 官方教程
- [ ] 完成 3 个 Kaggle 入门竞赛

### 深度学习
- [ ] 阅读 Deep Learning 教材（Goodfellow）
- [ ] 完成 Fast.ai 课程
- [ ] 实现 3 种以上经典 CNN 架构
- [ ] 完成 2 个深度学习项目

### PyTorch
- [ ] 完成 PyTorch 官方教程
- [ ] 理解自动微分机制
- [ ] 实现自定义 Dataset 与 DataLoader
- [ ] 掌握 GPU 加速训练

### 综合项目
- [ ] **项目 1**: 图像分类系统（CIFAR-10）
- [ ] **项目 2**: 文本情感分析系统（IMDB）
- [ ] **项目 3**: 目标检测系统（自定义数据集）

---

## 📚 必读论文

| 论文 | 年份 | 重要性 | 链接 |
|------|------|--------|------|
| Backpropagation | 1986 | ⭐⭐⭐⭐⭐ | [Nature](https://www.nature.com/articles/323533a0) |
| AlexNet | 2012 | ⭐⭐⭐⭐⭐ | [NIPS](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) |
| ResNet | 2015 | ⭐⭐⭐⭐⭐ | [CVPR](https://arxiv.org/abs/1512.03385) |
| Attention Is All You Need | 2017 | ⭐⭐⭐⭐⭐ | [NeurIPS](https://arxiv.org/abs/1706.03762) |

---

## 📊 阶段评估

### 理论测试
1. 解释反向传播算法的数学原理
2. 比较不同优化算法的优缺点
3. 解释过拟合现象及解决方法

### 代码测试
```python
# 测试题 1: 实现交叉熵损失函数
class CrossEntropyLoss:
    def forward(self, predictions, targets):
        pass
    def backward(self, predictions, targets):
        pass

# 测试题 2: 实现 CNN 卷积层
class Conv2d:
    def __init__(self, in_channels, out_channels, kernel_size):
        pass
    def forward(self, x):
        pass
    def backward(self, grad_output):
        pass

# 测试题 3: 实现训练循环
def train_epoch(model, loader, criterion, optimizer):
    pass
```

### 项目评审
- 模型性能（准确率、F1 分数等）
- 代码质量（模块化、可复用性）
- 实验设计（对比实验、消融实验）
- 文档完整性

---

## 🎯 下一步

完成本阶段后，进入 [阶段三：大语言模型基础](../03-llm/README.md)

---

> **参考来源**: 
> - Bishop, C. (2006). Pattern Recognition and Machine Learning. Springer.
> - Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.
> - PyTorch Official Documentation: https://pytorch.org/docs/
> - scikit-learn Documentation: https://scikit-learn.org/stable/
