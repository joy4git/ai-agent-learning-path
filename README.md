# 🎓 AI & Agent 领域专家学习路径

> **科学严谨的系统化学习资源集合**  
> 本路径基于业界共识、经典教材、权威论文和主流框架文档构建，涵盖从数学基础到 Agent 专家的全流程学习。

---

## 📋 目录结构

```
ai-agent-learning-path/
├── README.md                    # 本文件：学习路径总览
├── docs/
│   ├── 01-math-foundation/      # 阶段一：数学与编程基础
│   ├── 02-ml-dl/                # 阶段二：机器学习与深度学习
│   ├── 03-llm/                  # 阶段三：大语言模型基础
│   ├── 04-agent-core/           # 阶段四：AI Agent 核心
│   ├── 05-advanced/             # 阶段五：高级主题
│   └── 06-production/           # 阶段六：生产部署
├── resources/
│   ├── papers/                  # 必读论文清单
│   ├── courses/                 # 推荐课程
│   ├── frameworks/              # 框架文档与教程
│   └── projects/                # 实战项目指南
└── assessments/                 # 阶段评估与验证
```

---

## 🗺️ 学习路径总览

| 阶段 | 主题 | 时长 | 核心目标 |
|------|------|------|---------|
| **阶段 1** | 数学与编程基础 | 1-2 月 | 掌握线性代数、概率统计、Python 编程 |
| **阶段 2** | 机器学习与深度学习 | 2-3 月 | 理解 ML/DL 原理，掌握 PyTorch |
| **阶段 3** | 大语言模型基础 | 2-3 月 | Transformer 架构、Prompt Engineering |
| **阶段 4** | AI Agent 核心 | 3-4 月 | LangChain、AutoGen、CrewAI 实战 |
| **阶段 5** | 高级主题 | 4-6 月 | 多模态、记忆系统、自主进化 |
| **阶段 6** | 生产部署 | 2-3 月 | 架构设计、监控、优化 |

**总周期**: 14-21 个月（全职学习）或 24-36 个月（兼职学习）

---

## 🎯 学习原则

1. **理论 + 实践并重**: 每个概念必须通过代码验证
2. **循序渐进**: 严格按阶段顺序学习，不跳级
3. **源码阅读**: 深入理解主流框架实现
4. **持续输出**: 写笔记、做分享、写博客
5. **社区参与**: 参与开源项目、阅读 Issue/PR

---

## 📚 核心资源清单

### 必读 GitHub 仓库

| 仓库 | Star | 用途 | 优先级 |
|------|------|------|--------|
| [dair-ai/Prompt-Engineering-Guide](https://github.com/dair-ai/Prompt-Engineering-Guide) | 70K+ | Prompt Engineering 圣经 | ⭐⭐⭐⭐⭐ |
| [langchain-ai/langchain](https://github.com/langchain-ai/langchain) | 85K+ | LangChain 框架源码 | ⭐⭐⭐⭐⭐ |
| [microsoft/autogen](https://github.com/microsoft/autogen) | 40K+ | AutoGen 多 Agent 框架 | ⭐⭐⭐⭐⭐ |
| [huggingface/transformers](https://github.com/huggingface/transformers) | 130K+ | Transformers 库 | ⭐⭐⭐⭐⭐ |
| [bytedance/openclaw](https://github.com/bytedance/openclaw) | 350K+ | OpenClaw Agent 框架 | ⭐⭐⭐⭐ |
| [infiniflow/ragflow](https://github.com/infiniflow/ragflow) | 77K+ | RAG 引擎 | ⭐⭐⭐⭐ |
| [brandonhimpfen/awesome-ai-agents](https://github.com/brandonhimpfen/awesome-ai-agents) | 5K+ | AI Agent 资源汇总 | ⭐⭐⭐ |

### 经典教材

1. **机器学习**: 《Pattern Recognition and Machine Learning》(Bishop)
2. **深度学习**: 《Deep Learning》(Goodfellow et al.)
3. **强化学习**: 《Reinforcement Learning: An Introduction》(Sutton & Barto)
4. **NLP**: 《Speech and Language Processing》(Jurafsky & Martin)

### 权威课程

1. **Andrew Ng 机器学习**: [Coursera](https://www.coursera.org/learn/machine-learning)
2. **Fast.ai 实践课程**: [course.fast.ai](https://course.fast.ai/)
3. **Stanford CS224N**: [CS224N](https://web.stanford.edu/class/cs224n/)
4. **Stanford CS324A**: [AI Agents](https://web.stanford.edu/class/cs324a/)

---

## 📊 阶段评估标准

每个阶段完成后，需通过以下验证：

- ✅ **理论测试**: 完成相关课程作业或考试
- ✅ **代码实践**: 至少完成 3 个相关项目
- ✅ **源码阅读**: 深入理解 1 个核心框架源码
- ✅ **论文复现**: 复现 1 篇经典论文
- ✅ **技术输出**: 撰写至少 2 篇技术博客

---

## 🛠️ 开发环境要求

```bash
# 基础环境
Python 3.10+
Git 2.0+
Docker 20+

# 核心库
PyTorch 2.0+
Transformers 4.30+
LangChain 0.1+
```

完整环境配置指南见 [`docs/00-setup.md`](docs/00-setup.md)

---

## 📝 学习记录

### 当前进度：阶段一完成 ✅

- [x] 阶段一：数学与编程基础 - 已完成
- [ ] 阶段二：机器学习与深度学习 - 进行中
- [ ] 阶段三：大语言模型基础 - 待开始
- [ ] 阶段四：AI Agent 核心 - 待开始
- [ ] 阶段五：高级主题 - 待开始
- [ ] 阶段六：生产部署 - 待开始

### 下一步计划

1. 完成阶段二文档编写
2. 创建 resources 资源目录
3. 创建 assessments 评估模板
4. 开始实践项目

### 学习日志模板

使用以下模板记录学习进度：

```markdown
## [YYYY-MM-DD] 学习日志

### 学习内容
- [ ] 完成阶段 X 第 Y 节
- [ ] 阅读论文：XXX
- [ ] 代码实践：XXX

### 问题与思考
- 问题 1: ...
- 解决方案：...

### 下一步计划
- ...
```

---

## 🤝 贡献指南

欢迎贡献学习资源！请遵循以下规范：

1. 新增资源需包含：**标题、作者、链接、简介、适用阶段**
2. 资源需验证有效性（链接可访问、内容质量）
3. 提交 PR 前请先创建 Issue 讨论

---

## 📚 版本历史

- **v1.0** (2026-04-08): 初始版本，基于业界共识构建学习路径

---

## 📧 联系方式

如有问题或建议，请通过 GitHub Issues 反馈。

---

> **免责声明**: 本学习路径基于公开资源和业界共识构建，建议结合自身情况调整。所有资源链接均为公开可访问的官方资源。
