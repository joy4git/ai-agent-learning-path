# 阶段七：微调技术

> **目标**：掌握从全参数微调到参数高效微调的完整技术栈  
> **时长**：4-6 周（全职）  
> **核心产出**：对开源模型完成 SFT + LoRA + DPO 的完整微调流程

---

## 🏗️ 微调技术全景

```
微调方法谱系
├── 全参数微调 (Full Fine-tuning)
│   ├── 更新所有参数
│   ├── 需要 GPU 内存 ≈ 3× 模型大小
│   └── 效果最佳，成本最高
├── 低秩微调 (LoRA) ⭐
│   ├── 只更新低秩矩阵 ΔW = BA
│   ├── GPU 内存 ≈ 原始 10-20%
│   └── LLaMA-Adapter, AdaLoRA, LoRA+
├── QLoRA ⭐⭐
│   ├── LoRA + 4-bit NF4 量化
│   ├── 单张 24GB GPU 即可微调 70B 模型
│   └── 目前性价比最高的微调方案
├── Prefix/Prompt Tuning
│   ├── 只优化 prefix 参数
│   └── 适合多任务场景
└── Adapter
    ├── 在每层插入小型 adapter
    └── 比 LoRA 参数量大，但更稳定
```

---

## 4.1 LoRA — 低秩自适应

### 4.1.1 数学原理

```
LoRA 的核心假设：权重更新 ΔW 的秩远小于原始维度

原始前向:    h = Wx
微调后:      h = (W + ΔW)x = Wx + ΔWx

LoRA 约束:   ΔW = BA, 其中 B ∈ R^{d×r}, A ∈ R^{r×d}, r << d

参数量对比:
- 全参数: d²
- LoRA:   2dr（当 r=8, d=4096 时：16M → 65K，减少 246x）

推理时合并:
- 训练时: h = Wx + BAx（两条路径）
- 推理时: W' = W + BA，合并为一个矩阵，零额外开销
```

### 4.1.2 从零实现 LoRA

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LoRALinear(nn.Module):
    """LoRA 线性层
    
    实现细节：
    1. A 用 Xavier 均匀初始化（从零开始）
    2. B 初始化为零（保证训练初期 ΔW = 0，不破坏预训练权重）
    3. scale = lora_alpha / r（缩放因子）
    """
    def __init__(self, base_layer, r=8, lora_alpha=1, lora_dropout=0.0, **kwargs):
        super().__init__()
        self.base_layer = base_layer  # 原始的 nn.Linear（冻结）
        self.base_layer.weight.requires_grad = False
        
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r if r else 0
        
        # 低秩矩阵 A 和 B
        if r > 0:
            self.lora_A = nn.Linear(base_layer.in_features, r, bias=False)
            self.lora_B = nn.Linear(r, base_layer.out_features, bias=False)
            # B 初始化为零
            nn.init.zeros_(self.lora_B.weight)
            # A 用 Xavier 均匀初始化
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        
        # Dropout
        self.lora_dropout = nn.Dropout(lora_dropout) if lora_dropout > 0 else nn.Identity()
    
    def forward(self, x):
        # 原始路径
        base_output = self.base_layer(x)
        # LoRA 路径
        lora_output = self.lora_B(self.lora_A(self.lora_dropout(x)))
        # 合并
        return base_output + lora_output * self.scaling
    
    def merge(self):
        """合并 LoRA 权重到原始层（推理时调用）"""
        with torch.no_grad():
            merged_weight = self.base_layer.weight + self.lora_B.weight @ self.lora_A.weight * self.scaling
            self.base_layer.weight.copy_(merged_weight)

class LoRAModel:
    """为整个模型注入 LoRA
    
    策略：只对 Linear 层注入 LoRA，不对 LayerNorm 和 Embedding 注入
    """
    def __init__(self, model, lora_rank=8, lora_alpha=16, target_modules=None):
        self.model = model
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        
        # 找到所有需要注入 LoRA 的 Linear 层
        if target_modules is None:
            # LLaMA 风格：对 q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj 注入
            target_modules = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 
                            'gate_proj', 'up_proj', 'down_proj']
        
        self.target_modules = target_modules
        self._inject_lora()
    
    def _inject_lora(self):
        """递归注入 LoRA 到所有匹配的 Linear 层"""
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear) and any(
                mod in name for mod in self.target_modules
            ):
                # 替换为 LoRALinear
                lora_layer = LoRALinear(
                    module, 
                    r=self.lora_rank, 
                    lora_alpha=self.lora_alpha
                )
                # 替换模块
                parent = self._get_parent_module(name)
                leaf = name.split('.')[-1]
                setattr(parent, leaf, lora_layer)
    
    def _get_parent_module(self, full_name):
        """获取模块的父模块"""
        parts = full_name.split('.')
        parent = self.model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        return parent
    
    def trainable_params(self):
        """返回可训练参数（只有 LoRA 参数）"""
        return [p for n, p in self.model.named_parameters() if 'lora' in n]
    
    def trainable_params_count(self):
        """可训练参数数量"""
        return sum(p.numel() for p in self.trainable_params())
    
    def merge_and_unload(self):
        """合并所有 LoRA 权重"""
        for name, module in self.model.named_modules():
            if isinstance(module, LoRALinear):
                module.merge()
    
    def unload(self):
        """恢复为原始模型（移除 LoRA）"""
        for name, module in self.model.named_modules():
            if isinstance(module, LoRALinear):
                parent = self._get_parent_module(name)
                leaf = name.split('.')[-1]
                setattr(parent, leaf, module.base_layer)
```

### 4.2 QLoRA — 4-bit 量化微调

```python
"""
QLoRA = 4-bit NormalFloat (NF4) 量化 + LoRA

核心创新：
1. NF4 量化：针对正态分布权重的最优 4-bit 量化格式
2. 双量化：先量化到 4-bit，再反量化回 float16 进行计算
3. BitsAndBytes 库：高效实现 4-bit 量化和 16-bit 计算

内存占用对比（LLaMA-7B）：
- FP16 模型权重: 14 GB
- 4-bit 量化权重: 3.5 GB
- LoRA 可训练参数: ~0.2 GB
- 总显存需求: ~8 GB（单张 RTX 3090 即可）

vs 全参数微调 7B:
- FP16 权重: 14 GB
- 梯度: 28 GB（AdamW 需要动量+方差）
- 优化器状态: 56 GB
- 总显存需求: ~100 GB（需要 4xA100-80GB）
"""

import bitsandbytes as bnb

def load_model_4bit(model_name, lora_rank=16):
    """加载 4-bit 量化模型并注入 LoRA"""
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,           # 4-bit 量化
        bnb_4bit_quant_type='nf4',   # NF4 量化格式
        bnb_4bit_compute_dtype=torch.float16,  # 计算精度
        bnb_4bit_use_double_quant=True,  # 双重量化（再量化 quant_state）
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        device_map='auto',
        torch_dtype=torch.float16,
    )
    
    # 注入 LoRA
    from peft import LoraConfig, get_peft_model
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=32,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                       'gate_proj', 'up_proj', 'down_proj'],
        lora_dropout=0.05,
        bias='none',
        task_type='CAUSAL_LM',
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()  # 打印可训练参数比例
    
    return model

"""
QLoRA 训练配置参考（4-bit 量化 + LoRA）：

- batch_size: 4（per device）
- gradient_accumulation: 8 → effective batch = 32
- seq_length: 2048
- learning_rate: 2e-4（比 LoRA 稍高）
- epochs: 3
- warmup_ratio: 0.05
- weight_decay: 0.01
- max_grad_norm: 0.3
- mixed_precision: fp16

硬件需求：
- 7B 模型: 单张 RTX 3090 (24GB) ✅
- 13B 模型: 单张 A100-80GB 或 2x RTX 4090
- 70B 模型: 4xA100-80GB 或 8x RTX 4090
"""
```

### 4.3 指令微调 (SFT)

```python
"""
指令微调（Supervised Fine-Tuning）

目标：让模型学会遵循指令格式

数据格式（Alpaca 格式）：
{
    "instruction": "解释什么是 Transformer",
    "input": "",
    "output": "Transformer 是一种基于自注意力机制的神经网络架构..."
}

Prompt 模板（Llama-2 格式）：
<s>[INST] <<SYS>>
{system_prompt}
<</SYS>>

{instruction} {input} [/INST] {output} </s>

训练时：
1. 将 prompt + response 拼接
2. 对 prompt 部分的 loss 掩码为 0（不计算梯度）
3. 只对 response 部分计算 loss（模型学习生成响应）
"""

def build_sft_prompt(instruction, input_text="", system_prompt=""):
    """构建 SFT prompt（Llama-2 格式）"""
    if system_prompt:
        prompt = f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{instruction}"
    else:
        prompt = f"<s>[INST] {instruction}"
    
    if input_text:
        prompt += f" {input_text}"
    
    prompt += " [/INST]"
    return prompt

def prepare_sft_batch(prompts, responses, tokenizer, max_length=2048):
    """准备 SFT 训练 batch"""
    input_ids_list = []
    labels_list = []
    
    for prompt, response in zip(prompts, responses):
        # 拼接 prompt + response
        full_text = prompt + response + "</s>"
        encoded = tokenizer(full_text, truncation=True, max_length=max_length)
        
        input_ids = encoded['input_ids']
        labels = input_ids.copy()
        
        # 找到 prompt 结束的位置，之前的 loss 掩码为 -100
        prompt_encoded = tokenizer(prompt, truncation=True, max_length=max_length)
        prompt_len = len(prompt_encoded['input_ids'])
        
        # prompt 部分的 labels 设为 -100（cross_entropy 会忽略）
        labels[:prompt_len] = [-100] * prompt_len
        
        input_ids_list.append(input_ids)
        labels_list.append(labels)
    
    return torch.tensor(input_ids_list), torch.tensor(labels_list)
```

---

## 4.4 DPO — 直接偏好优化

```python
"""
DPO (Direct Preference Optimization) — 不需要奖励模型的对齐方法

传统 RLHF 流程：
1. 训练奖励模型 (Reward Model)
2. 用 PPO 优化策略模型

DPO 的洞察：
- RLHF 的 PPO 优化可以解析求解
- 最优策略与奖励模型和参考模型的分布有闭式解
- 直接将这个关系代入，得到二分类损失函数

DPO 损失函数推导：
π_θ^* = argmax E[reward] - β * D_KL(π_θ || π_ref)
→ π_θ^*(y|x) ∝ π_ref(y|x) * exp(r_*(x,y)/β)

代入后得到 DPO 损失：
L_DPO(π_θ; π_ref) = -log σ( β * log(π_θ(y_w|x)/π_ref(y_w|x)) 
                              - β * log(π_θ(y_l|x)/π_ref(y_l|x)) )

其中 y_w 是偏好响应，y_l 是不偏好响应

关键性质：
1. 不需要单独的奖励模型
2. 不需要 PPO 强化学习
3. 训练更稳定，收敛更快
4. 效果与 RLHF 相当或更好
"""

import torch
import torch.nn.functional as F

class DPOLoss(nn.Module):
    """DPO 损失函数"""
    
    def __init__(self, beta=0.1):
        super().__init__()
        self.beta = beta
    
    def forward(self, policy_chosen_logps, policy_rejected_logps,
                reference_chosen_logps, reference_rejected_logps):
        """
        policy_chosen_logps: 策略模型在偏好响应上的 log prob
        policy_rejected_logps: 策略模型在不偏好响应上的 log prob
        reference_chosen_logps: 参考模型在偏好响应上的 log prob
        reference_rejected_logps: 参考模型在不偏好响应上的 log prob
        
        返回: DPO 损失
        """
        # DPO 损失的核心公式
        policy_ratio = (policy_chosen_logps - policy_rejected_logps)
        reference_ratio = (reference_chosen_logps - reference_rejected_logps)
        
        logits = self.beta * (policy_ratio - reference_ratio)
        
        # Binary cross-entropy
        loss = -F.logsigmoid(logits).mean()
        
        return loss

"""
DPO 数据格式（Anthropic 格式）：
{
    "chosen": "这是模型被认为更好的回答",
    "rejected": "这是模型被认为较差的回答"
}

数据集：
- Anthropic HH (Helpful Harmless)
- OpenOrca
- UltraFeedback
- Anthropic's WebGPT comparison

训练技巧：
1. beta 选择：0.1-0.5，越小越保守，越大越激进
2. 参考模型冻结，只训练策略模型
3. 策略模型 = SFT 后的模型（而非预训练模型）
4. 学习率比 SFT 更小（1e-5 ~ 5e-5）
"""
```

---

## 📋 阶段学习清单

### 从零实现
- [ ] LoRA 注入（含初始化策略）
- [ ] LoRA 权重合并（推理优化）
- [ ] SFT 数据预处理（prompt 模板 + loss 掩码）
- [ ] DPO 损失函数
- [ ] 完整的微调训练循环

### 实践项目
- [ ] 用 QLoRA 在单张 RTX 3090 上微调 LLaMA-7B
- [ ] 构建指令微调数据集（10K+ 条）
- [ ] 完成 SFT + DPO 完整对齐流程
- [ ] 对比全参数微调 vs LoRA vs QLoRA 的效果和成本

### 论文精读
- [ ] LoRA (2021) — 低秩自适应
- [ ] QLoRA (2023) — 4-bit 量化微调
- [ ] DPO (2023) — 直接偏好优化
- [ ] Alpaca (2023) — 指令微调实践

---

## 📊 阶段评估

### 代码测试
```python
# 1. 实现 LoRA 注入，验证可训练参数量 < 原始 5%
# 2. 实现 SFT 数据预处理，验证 prompt 部分 loss 为 0
# 3. 实现 DPO 损失，验证数值稳定性
# 4. 完成一个完整的 QLoRA 微调实验
```

---
