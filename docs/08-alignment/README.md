# 阶段八：对齐技术

> **目标**：掌握 RLHF 和 DPO 的对齐全流程，让 LLM 安全、有用、诚实  
> **时长**：4-6 周（全职）  
> **核心产出**：从零训练奖励模型，完成 RLHF 或 DPO 对齐

---

## 🏗️ 对齐技术全景

```
LLM 对齐方法
├── RLHF (Reinforcement Learning from Human Feedback) ⭐⭐⭐
│   ├── 步骤 1: 收集人类偏好数据
│   ├── 步骤 2: 训练奖励模型 (Reward Model)
│   ├── 步骤 3: 用 PPO 优化策略模型
│   └── 代表: InstructGPT, ChatGPT, Claude
├── DPO (Direct Preference Optimization) ⭐⭐⭐
│   ├── 不需要奖励模型
│   ├── 不需要 PPO
│   └── 训练更稳定，效果更好
├── ORPO (Odds Ratio Preference Optimization) ⭐⭐
│   ├── DPO + SFT 的联合优化
│   └── 一步完成 SFT + 对齐
└── KTO (Kahneman-Tversky Optimization) ⭐⭐
    ├── 不需要成对偏好数据
    └── 基于期望效用理论
```

---

## 6.1 RLHF 全流程

### 6.1.1 步骤 1: 收集人类偏好数据

```python
"""
人类偏好数据格式：
{
    "prompt": "解释量子计算",
    "chosen": "量子计算利用量子比特的叠加态...（更好的回答）",
    "rejected": "量子计算是一种使用量子力学原理的计算方式...（较差的回答）"
}

数据来源：
1. 人工标注（Anthropic HH）：标注员对两个回答排序
2. 模型自生成（OpenOrca）：用更强模型判断哪个回答更好
3. 混合方式（UltraFeedback）：人工 + 模型混合

数据量要求：
- RLHF: 1K-10K 对偏好数据
- DPO: 10K-100K 对偏好数据（越多越好）
"""

def build_preference_dataset():
    """构建偏好数据集"""
    # 推荐数据集：
    # - Anthropic HH (Helpful Harmless): 17K 对
    # - OpenOrca: 100K+ 对
    # - UltraFeedback: 50K+ 对
    # - Anthropic's WebGPT comparison
    pass
```

### 6.1.2 步骤 2: 训练奖励模型

```python
"""
奖励模型 (Reward Model)

架构：
- 基于 Transformer（通常用 LLaMA 架构）
- 在最后一个 token 的输出上接一个标量头
- 输出: R(x, y) → 标量奖励值

训练目标：
- 二分类：预测 chosen 的奖励是否大于 rejected
- 损失函数: -log σ(R(x, y_chosen) - R(x, y_rejected))

关键：奖励模型只学习区分好坏，不学习生成
"""

class RewardModel(nn.Module):
    """奖励模型"""
    
    def __init__(self, base_model, hidden_size):
        super().__init__()
        self.base_model = base_model  # 冻结的 Transformer
        self.reward_head = nn.Linear(hidden_size, 1)
        
        # 冻结 base model 参数
        for param in self.base_model.parameters():
            param.requires_grad = False
    
    def forward(self, input_ids, attention_mask):
        """
        input_ids: (batch, seq_len)
        attention_mask: (batch, seq_len)
        返回: 标量奖励 (batch,)
        """
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        
        # 取最后一个有效 token 的 hidden state
        # 使用 attention_mask 找到最后一个 1 的位置
        last_valid_positions = attention_mask.sum(dim=1) - 1
        last_hidden = outputs.hidden_states[-1][
            torch.arange(input_ids.size(0)), last_valid_positions
        ]
        
        reward = self.reward_head(last_hidden).squeeze(-1)
        return reward

def train_reward_model(model, prompts, chosen, rejected, optimizer, device):
    """训练奖励模型"""
    model.train()
    
    # 计算 chosen 和 rejected 的奖励
    chosen_reward = model(prompts, chosen)
    rejected_reward = model(prompts, rejected)
    
    # 奖励模型的损失：chosen 的奖励应该大于 rejected
    loss = -F.logsigmoid(chosen_reward - rejected_reward).mean()
    
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    
    return loss.item(), chosen_reward.mean().item(), rejected_reward.mean().item()
```

### 6.1.3 步骤 3: PPO 优化

```python
"""
PPO (Proximal Policy Optimization) 优化策略模型

PPO 的核心公式：
L^CLIP(θ) = E[min(r_θ(t)·A(t), clip(r_θ(t), 1-ε, 1+ε)·A(t))]

其中：
- r_θ(t) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)（概率比）
- A(t) = advantage（优势函数）
- ε = 0.2（裁剪范围）

RLHF 的 PPO 修改：
- 奖励 = 奖励模型输出 - β × KL(π_θ || π_ref)
- KL 惩罚防止策略偏离参考模型太远

训练流程：
1. 用当前策略生成 response
2. 用奖励模型打分
3. 计算 PPO 损失
4. 更新策略模型（多轮 epoch）
5. 更新奖励模型（可选）
"""

class PPOTrainer:
    """简化的 PPO 训练器"""
    
    def __init__(self, policy_model, reference_model, reward_model, config):
        self.policy = policy_model
        self.reference = reference_model
        self.reward_model = reward_model
        self.beta = config.kl_penalty_beta  # KL 惩罚系数
    
    def compute_rewards(self, input_ids, generated_ids):
        """计算奖励 = 奖励模型分数 - KL 惩罚"""
        # 奖励模型分数
        reward = self.reward_model(input_ids, generated_ids)
        
        # KL 惩罚（防止偏离参考模型）
        with torch.no_grad():
            ref_logits = self.reference(input_ids, generated_ids)
            policy_logits = self.policy(input_ids, generated_ids)
            kl = torch.distributions.kl_divergence(
                torch.softmax(ref_logits, dim=-1),
                torch.softmax(policy_logits, dim=-1)
            ).mean(dim=-1)
        
        return reward - self.beta * kl
```

---

## 6.2 DPO — 更简单的对齐

```python
"""
DPO 的完整训练流程

优势：
1. 不需要奖励模型
2. 不需要 PPO
3. 单阶段训练（SFT → DPO）
4. 训练稳定，不需要调 PPO 超参数

DPO 损失：
L_DPO(π_θ; π_ref) = -log σ( β * log(π_θ(y_w|x)/π_ref(y_w|x)) 
                              - β * log(π_θ(y_l|x)/π_ref(y_l|x)) )

实现：使用 transformers + trl 库
"""

from trl import DPOTrainer, DPOConfig

def train_dpo(model, tokenizer, train_dataset, output_dir):
    """DPO 训练"""
    config = DPOConfig(
        output_dir=output_dir,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=5e-5,
        num_train_epochs=3,
        beta=0.1,  # DPO 的 temperature
        warmup_ratio=0.05,
        weight_decay=0.01,
        logging_steps=10,
        save_steps=100,
        evaluation_strategy="steps",
        eval_steps=100,
    )
    
    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # None = 使用当前模型作为参考（训练开始冻结）
        args=config,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        beta=0.1,
    )
    
    trainer.train()
    trainer.save_model(output_dir)
```

---

## 📋 阶段学习清单

### 从零实现
- [ ] 奖励模型（含训练循环）
- [ ] KL 惩罚计算
- [ ] DPO 损失函数
- [ ] PPO 训练循环（简化版）

### 实践项目
- [ ] 在 OpenOrca 上训练奖励模型
- [ ] 完成 RLHF 全流程（RM + PPO）
- [ ] 完成 DPO 对齐
- [ ] 对比 RLHF vs DPO 的效果和训练稳定性

### 论文精读
- [ ] InstructGPT / RLHF (2022)
- [ ] DPO (2023)
- [ ] ORPO (2024)
- [ ] KTO (2024)

---

> **参考来源**：本阶段基于 InstructGPT、DPO、TRL 库的工程实践深度定制。
