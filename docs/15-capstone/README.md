# 阶段十五：综合实战

> **目标**：端到端设计一个完整的 LLM 项目，从数据到部署  
> **时长**：8-12 周（全职）  
> **核心产出**：一个完整的 LLM 项目 + 论文级技术报告

---

## 🏗️ 项目架构

```
端到端 LLM 项目架构
├── 数据层
│   ├── 数据收集与清洗
│   ├── Tokenizer 训练
│   └── 数据集构建
├── 训练层
│   ├── 预训练
│   ├── SFT 微调
│   ├── DPO 对齐
│   └── 模型评估
├── 部署层
│   ├── 量化
│   ├── 推理服务
│   └── API 设计
└── 应用层
    ├── Agent 系统
    ├── RAG 检索
    └── 用户界面
```

---

## 1.1 项目选择

### 推荐项目（按难度排序）

| 项目 | 难度 | 周期 | 关键技术 |
|------|------|------|---------|
| A. 中文领域 LLM 微调 | ⭐⭐ | 4-6 周 | SFT + LoRA |
| B. 垂直领域 Agent | ⭐⭐⭐ | 6-8 周 | Agent + RAG |
| C. 从零预训练小模型 | ⭐⭐⭐⭐ | 8-12 周 | 预训练 + 微调 |
| D. 多模态 LLM | ⭐⭐⭐⭐⭐ | 12+ 周 | 视觉 + 语言 |

---

## 1.2 项目 A：中文领域 LLM 微调

### 1.2.1 完整流程

```python
"""
中文医疗领域 LLM 微调项目

目标：在通用 LLM 基础上，微调一个医疗领域专用模型

流程：
1. 数据收集：医疗问答、病历、论文
2. 数据清洗：去噪、标准化、脱敏
3. SFT 指令微调
4. DPO 偏好对齐
5. 评估与部署
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, DPOTrainer

# Step 1: 加载基座模型
model_name = "Qwen/Qwen2.5-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto",
)

# Step 2: 配置 LoRA
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                   'gate_proj', 'up_proj', 'down_proj'],
    lora_dropout=0.05,
    bias='none',
    task_type='CAUSAL_LM',
)

model = get_peft_model(model, lora_config)
print(f"Trainable parameters: {model.trainable_parameters_count()}")

# Step 3: 加载医疗数据
# 格式：{"instruction": "...", "input": "...", "output": "..."}
from datasets import load_dataset
train_dataset = load_dataset("json", data_files="medical_sft.json")

# Step 4: SFT 训练
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset["train"],
    dataset_text_field="text",
    max_seq_length=2048,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=3,
    logging_steps=10,
    output_dir="./medical-lora",
)

trainer.train()
trainer.save_model("./medical-lora")

# Step 5: DPO 对齐（可选）
dpo_dataset = load_dataset("json", data_files="medical_dpo.json")
dpo_trainer = DPOTrainer(
    model=model,
    ref_model=None,
    args=DPOConfig(
        output_dir="./medical-dpo",
        beta=0.1,
        learning_rate=5e-5,
        num_train_epochs=1,
    ),
    train_dataset=dpo_dataset["train"],
    tokenizer=tokenizer,
)

dpo_trainer.train()

# Step 6: 评估
# - 医疗 QA 准确率
# - 领域知识覆盖率
# - 生成连贯性（人工评估）
```

### 1.2.2 评估体系

```python
"""
LLM 评估体系设计

多维度评估：
1. 领域知识：医疗术语准确率、诊断正确率
2. 生成质量：连贯性、逻辑性、专业性
3. 安全性：禁忌症检查、剂量建议准确性
4. 效率：推理延迟、吞吐量
"""

def evaluate_model(model, eval_set):
    """
    评估指标：
    - Exact Match（精确匹配）
    - F1 Score（词级匹配）
    - BLEU（n-gram 匹配）
    - 人工评分（专业性、准确性、连贯性）
    """
    results = {
        "exact_match": 0.0,
        "f1_score": 0.0,
        "bleu": 0.0,
        "human_score": 0.0,
    }
    
    for item in eval_set:
        # 模型生成
        prompt = f"问题：{item['question']}\n回答："
        response = model.generate(prompt, max_length=512)
        
        # 自动评估
        results["exact_match"] += exact_match(response, item['answer'])
        results["f1_score"] += f1_score(response, item['answer'])
        results["bleu"] += bleu_score(response, item['answer'])
    
    # 平均
    n = len(eval_set)
    for key in results:
        results[key] /= n
    
    return results
```

---

## 1.3 技术报告模板

```markdown
# [项目名称] 技术报告

## 1. 摘要
- 项目目标
- 核心方法
- 主要成果

## 2. 相关工作
- 领域现状
- 已有方法对比

## 3. 方法设计
- 架构设计
- 数据流程
- 训练策略

## 4. 实验
- 数据集描述
- 训练细节
- 评估结果

## 5. 分析
- 消融实验
- 错误分析
- 局限性

## 6. 结论与展望
- 主要贡献
- 未来方向

## 附录
- 超参数表
- 推理代码
- 更多实验结果
```

---

## 📋 阶段检查清单

- [ ] 完成项目方案设计和评审
- [ ] 数据收集与预处理完成
- [ ] 模型训练完成并收敛
- [ ] 评估指标达到预期
- [ ] 部署上线
- [ ] 撰写技术报告

---

> **参考来源**：本阶段基于 LLaMA、ChatGLM、Qwen 的端到端实践深度定制。
