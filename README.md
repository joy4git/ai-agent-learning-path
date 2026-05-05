# 🎓 LLM 与大模型系统设计 — 从原理到独立设计的全栈课程

> **目标**：学完本课程后，你对大模型设计有系统性认知，能够独立设计、训练、微调、部署、优化一个 LLM  
> **适合人群**：全栈工程师（Java/Go/Python/Vue），有编程基础，希望深入 AI/LLM 底层  
> **总周期**：18-26 个月（全职）或 28-40 个月（兼职）  
> **学习原则**：理论推导 + 从零实现 + 论文精读 + 持续输出

---

## 🗺️ 课程总览（16 阶段）

| 阶段 | 主题 | 时长 | 核心目标 | 产出 |
|------|------|------|---------|------|
| **阶段 0** | 环境搭建 | 1 周 | GPU 环境、基础工具链 | 可运行的开发环境 |
| **阶段 1** | 数学基础深化 | 4-6 周 | 线性代数、概率、优化、信息论、数值计算 | 数学推导笔记 + NumPy 实现 |
| **阶段 2** | 从零实现深度学习 | 6-8 周 | Tensor、Autograd、CNN、RNN、Attention | 手写微型深度学习框架 |
| **阶段 3** | 经典神经网络架构 | 4-6 周 | CNN、RNN、Attention 机制深入 | 从零实现 ResNet/LSTM/Attention |
| **阶段 4** | Tokenizer 实现 | 3-4 周 | BPE、WordPiece、SentencePiece、BPE-Dropout | 从零实现 BPE Tokenizer + 训练 |
| **阶段 5** | Transformer 深入剖析 | 6-8 周 | 完整 Transformer、RoPE、GQA、SwiGLU、MoE、FlashAttention | 从零实现完整 Transformer |
| **阶段 6** | LLM 预训练 | 6-8 周 | 数据流水线、训练循环、CheckPoint、Scaling Laws | 预训练一个 100M 参数的小模型 |
| **阶段 7** | 微调技术 | 4-6 周 | LoRA、QLoRA、DPO、全参数微调 | 对开源模型做 SFT + DPO |
| **阶段 8** | 对齐技术 | 4-6 周 | RLHF、奖励模型、PPO、DPO、ORPO、KTO | 从零训练奖励模型 + RLHF |
| **阶段 9** | 模型压缩 | 3-4 周 | INT8/INT4 量化、剪枝、知识蒸馏、低秩分解 | 实现 INT8/INT4 量化 + 蒸馏 |
| **阶段 10** | 推理优化 | 4-6 周 | KV Cache、PagedAttention、Speculative Decoding | 实现带 KV Cache 的推理引擎 |
| **阶段 11** | Agent 系统 | 4-6 周 | 工具调用、规划、反思、多 Agent 通信 | 从零实现 Agent 框架 |
| **阶段 12** | 分布式训练 | 4-6 周 | Data/Model/TP 并行、ZeRO、DeepSpeed | 在 4 GPU 上训练 LLaMA-7B |
| **阶段 13** | 现代架构专题 | 4-6 周 | Mamba、SSM、RWKV、MoE、Mixtral | 实现 Mamba/SSM 核心模块 |
| **阶段 14** | 模型部署与服务 | 4-6 周 | vLLM、TGI、TensorRT-LLM、量化部署 | 部署一个高性能推理服务 |
| **阶段 15** | 综合实战 | 8-12 周 | 端到端设计一个 LLM 项目 | 完整项目 + 论文级报告 |
| **阶段 16** | 前沿专题 | 4-8 周 | RAG、多模态、RLAIF、评估体系 | 前沿技术研究报告 |

---

## 🎯 学习原则

1. **理论推导优先**：每个核心概念先手写数学推导，再写代码验证
2. **从零实现**：不依赖高级 API，先手写核心组件，再理解框架实现
3. **论文精读**：每个阶段精读 2-5 篇核心论文，写解读笔记
4. **持续输出**：每个模块写技术博客/笔记，录制讲解视频
5. **社区参与**：参与开源项目 PR，阅读 Issue，跟踪前沿

---

## 📚 核心资源清单

### 必读论文（按阶段排序）

| 阶段 | 论文 | 年份 | 核心贡献 |
|------|------|------|---------|
| 阶段 2 | Berkeley CS182 | 2023 | 重新发明深度学习 |
| 阶段 3 | Attention Is All You Need | 2017 | Transformer 架构 |
| 阶段 3 | Deep Residual Learning (ResNet) | 2015 | 残差连接 |
| 阶段 3 | LSTM | 1997 | 长短期记忆网络 |
| 阶段 4 | Neural Machine Translation of Rare Words | 2015 | BPE Tokenizer |
| 阶段 4 | SentencePiece | 2018 | 语言无关的 Tokenizer |
| 阶段 5 | RoPE | 2021 | 旋转位置编码 |
| 阶段 5 | GQA | 2023 | 分组查询注意力 |
| 阶段 5 | FlashAttention | 2022 | I/O 感知的 Attention |
| 阶段 6 | BLOOM / LLaMA | 2023 | 大规模预训练 |
| 阶段 6 | Scaling Laws | 2020 | 模型规模与性能关系 |
| 阶段 7 | LoRA | 2021 | 低秩微调 |
| 阶段 7 | QLoRA | 2023 | 4-bit 量化微调 |
| 阶段 8 | RLHF (InstructGPT) | 2022 | 人类反馈强化学习 |
| 阶段 8 | DPO | 2023 | 直接偏好优化 |
| 阶段 8 | ORPO | 2024 |  odds ratio 偏好优化 |
| 阶段 9 | AWQ | 2023 | 权重量化 |
| 阶段 9 | GPTQ | 2022 | 生成式后训练量化 |
| 阶段 9 | Knowledge Distillation | 2015 | 知识蒸馏 |
| 阶段 10 | PagedAttention (vLLM) | 2023 | 推理内存管理 |
| 阶段 10 | Speculative Decoding | 2023 | 推测解码 |
| 阶段 11 | ReAct | 2022 | 推理+行动 |
| 阶段 11 | Tree of Thoughts | 2023 | 树状规划 |
| 阶段 11 | AutoGen | 2023 | 多 Agent 协作 |
| 阶段 12 | DeepSpeed ZeRO | 2021 | 零冗余优化器 |
| 阶段 13 | Mamba | 2024 | 状态空间模型 |
| 阶段 13 | Mixtral of Experts | 2024 | 工业级 MoE |
| 阶段 13 | RWKV | 2023 | RNN × Transformer |
| 阶段 14 | TensorRT-LLM | 2023 | NVIDIA 推理引擎 |
| 阶段 16 | RAG | 2020 | 检索增强生成 |
| 阶段 16 | RLAIF | 2022 | AI 反馈强化学习 |

### 经典教材

1. **深度学习**：《Deep Learning》(Ian Goodfellow) — 理论圣经
2. **自然语言处理**：《Speech and Language Processing》(Jurafsky & Martin) — 第 5 版草稿
3. **强化学习**：《Reinforcement Learning: An Introduction》(Sutton & Barto) — RLHF 基础
4. **优化理论**：《Convex Optimization》(Boyd) — 凸优化理论
5. **信息论**：《Elements of Information Theory》(Cover & Thomas) — 交叉熵/困惑度基础
6. **数值计算**：《Numerical Linear Algebra》(Trefethen & Bau) — 矩阵分解与数值稳定性

### 权威课程

1. **Stanford CS224N**：NLP with Deep Learning — Transformer 最佳课程
2. **Stanford CS324A**：AI Agents — Agent 系统设计
3. **Stanford CS326P**：LLM Systems — LLM 工程实践
4. **Berkeley CS182**：Deep Learning Reinvention — 重新发明深度学习
5. **Berkeley DS100**：Principles and Techniques of Data Science

### 必读 GitHub 仓库

| 仓库 | Star | 用途 | 精读优先级 |
|------|------|------|-----------|
| [pytorch/pytorch](https://github.com/pytorch/pytorch) | 80K+ | PyTorch 源码 | ⭐⭐⭐⭐⭐ |
| [huggingface/transformers](https://github.com/huggingface/transformers) | 130K+ | Transformer 实现 | ⭐⭐⭐⭐⭐ |
| [pytorch/fairseq](https://github.com/pytorch/fairseq) | 26K+ | 预训练框架 | ⭐⭐⭐⭐⭐ |
| [EleutherAI/gpt-neox](https://github.com/EleutherAI/gpt-neox) | 9K+ | GPT-NeoX 预训练 | ⭐⭐⭐⭐ |
| [microsoft/DeepSpeed](https://github.com/microsoft/DeepSpeed) | 33K+ | 分布式训练 | ⭐⭐⭐⭐ |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) | 50K+ | 推理引擎 | ⭐⭐⭐⭐ |
| [lmsys/fastchat](https://github.com/lmsys/fastchat) | 35K+ | Chatbot 平台 | ⭐⭐⭐ |
| [openmmlab/InternLM](https://github.com/openmmlab/InternLM) | 15K+ | 中文 LLM 完整流程 | ⭐⭐⭐⭐ |
| [State-Space/Mamba](https://github.com/state-spaces/mamba) | 25K+ | Mamba 实现 | ⭐⭐⭐⭐ |
| [mistralai/mixtral](https://github.com/mistralai/mixtral) | 15K+ | MoE 实现 | ⭐⭐⭐ |

---

## 📊 阶段评估标准

每个阶段完成后，需通过以下验证：

- ✅ **数学推导**：手写核心公式推导（注意力、反向传播、优化器）
- ✅ **从零实现**：不依赖高级 API，从零实现核心组件
- ✅ **论文复现**：复现论文中的核心实验（至少一个指标）
- ✅ **源码阅读**：深入阅读并理解 1 个核心框架的源码
- ✅ **技术输出**：撰写至少 1 篇深度技术博客（3000+ 字）
- ✅ **代码审查**：代码通过 lint + 测试 + 性能基准

---

## 🛠️ 开发环境要求

```bash
# 基础环境
Python 3.10+
CMake 3.20+
CUDA 12.1+ (推荐 NVIDIA 4090 / A100)
Docker 24+

# 核心库
PyTorch 2.2+
Transformers 4.40+
Accelerate 0.27+
bitsandbytes 0.43+
peft 0.10+
trl 0.8+
vllm 0.4+
```

---

## 📝 学习路线建议

### 路线 A：全栈工程师 → LLM 工程师（推荐）

```
阶段 0 → 阶段 1 → 阶段 2 → 阶段 3 → 阶段 4 → 阶段 5
→ 阶段 6 → 阶段 7 → 阶段 10 → 阶段 14 → 阶段 15
```

**特点**：侧重模型设计 → 预训练 → 微调 → 部署，适合全栈工程师转型 LLM 方向

### 路线 B：全栈工程师 → LLM 研究员

```
阶段 0 → 阶段 1 → 阶段 2 → 阶段 3 → 阶段 4 → 阶段 5
→ 阶段 6 → 阶段 7 → 阶段 8 → 阶段 9 → 阶段 12 → 阶段 13 → 阶段 15
```

**特点**：侧重研究，覆盖预训练 → 对齐 → 压缩 → 分布式 → 新架构

### 路线 C：全栈工程师 → Agent 工程师

```
阶段 0 → 阶段 1 → 阶段 2 → 阶段 5 → 阶段 7 → 阶段 10
→ 阶段 11 → 阶段 14 → 阶段 15
```

**特点**：快速进入 Agent 开发，先掌握 LLM 核心，再扩展到 Agent 系统

---

## 📚 版本历史

- **v3.0** (2026-05-05): 深度重构版 — 新增阶段 16（前沿专题）、补全所有缺失阶段、深化数学与工程内容
- **v2.0** (2026-05-05): 深度重构版 — 从调包课程升级为系统设计课程
- **v1.0** (2026-04-08): 初始版本（偏应用层）

---

> **设计哲学**：不要只学怎么用，要学怎么设计。每一个你使用的 API，都应该知道它背后发生了什么。
