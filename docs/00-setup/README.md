# 阶段零：环境搭建与工具链

> **目标**：搭建完整的 LLM 开发环境，包括 GPU、Python、CUDA、Docker 等  
> **时长**：1 周  
> **核心产出**：可运行的开发环境 + 性能基准测试

---

## 🖥️ 硬件选择指南

### GPU 推荐（按预算排序）

| 显卡 | VRAM | 适合任务 | 预算 |
|------|------|---------|------|
| RTX 3060 12GB | 12GB | 微调 7B、推理 7B | ¥1500 |
| RTX 4090 24GB | 24GB | 微调 13B、预训练小模型 | ¥12000 |
| RTX A6000 48GB | 48GB | 微调 30B、推理 30B | ¥25000 |
| A100 80GB | 80GB | 预训练 70B、多卡训练 | ¥40000/月 |
| H100 80GB | 80GB | 大规模预训练、推理集群 | ¥60000/月 |

### 其他硬件要求

```bash
# 最低配置
CPU: 16 核（数据预处理需要多线程）
RAM: 64GB（预训练时需要大内存）
SSD: 1TB NVMe（数据集读取速度关键）
网络: 1Gbps+（集群训练需要高速互联）
```

---

## 🛠️ 软件环境搭建

### 1. CUDA + cuDNN 安装

```bash
# NVIDIA 驱动（必须 ≥ 535）
nvidia-smi  # 确认驱动版本

# CUDA Toolkit（推荐 12.1+）
wget https://developer.download.nvidia.com/compute/cuda/12.1.0/local_installers/cuda_12.1.0_530.30.02_linux.run
sudo sh cuda_12.1.0_530.30.02_linux.run

# 验证
nvcc --version  # 应显示 CUDA 12.1
```

### 2. PyTorch 安装

```bash
# 官方推荐方式（与 CUDA 版本匹配）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 验证 GPU 可用性
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0)}')"
```

### 3. 核心依赖库

```bash
# 训练框架
pip install transformers==4.40 accelerate==0.27 peft==0.10 trl==0.8

# 量化
pip install bitsandbytes==0.43 auto-gptq==0.7.1

# 推理引擎
pip install vllm==0.4.0 tensorrt-llm==0.10

# 数据处理
pip install datasets==2.17 tokenizers==0.19

# 监控与日志
pip install wandb==0.17 tensorboard==2.16

# 科学计算
pip install numpy==1.26 scipy==1.12 scikit-learn==1.4
```

---

## 📊 环境基准测试

### GPU 性能测试

```python
"""
GPU 基准测试脚本：测试矩阵乘法和注意力计算性能
"""
import torch
import time

def benchmark_matmul(size=4096):
    """基准测试矩阵乘法性能"""
    A = torch.randn(size, size, device='cuda', dtype=torch.float16)
    B = torch.randn(size, size, device='cuda', dtype=torch.float16)
    
    # Warmup
    for _ in range(10):
        C = torch.matmul(A, B)
    torch.cuda.synchronize()
    
    # 正式测试
    start = time.time()
    for _ in range(100):
        C = torch.matmul(A, B)
    torch.cuda.synchronize()
    elapsed = time.time() - start
    
    tflops = 100 * 2 * size**3 / elapsed / 1e12
    print(f"MatMul {size}x{size}: {tflops:.2f} TFLOPS")
    return tflops

def benchmark_attention(seq_len=2048, n_heads=32, head_dim=128):
    """基准测试注意力计算性能"""
    Q = torch.randn(1, n_heads, seq_len, head_dim, device='cuda', dtype=torch.float16)
    K = torch.randn(1, n_heads, seq_len, head_dim, device='cuda', dtype=torch.float16)
    
    warmup = torch.matmul(Q, K.transpose(-2, -1)) / (head_dim ** 0.5)
    torch.cuda.synchronize()
    
    start = time.time()
    for _ in range(100):
        attn = torch.matmul(Q, K.transpose(-2, -1)) / (head_dim ** 0.5)
        attn = torch.softmax(attn, dim=-1)
    torch.cuda.synchronize()
    elapsed = time.time() - start
    
    ops = 100 * 2 * n_heads * seq_len**2 * head_dim / elapsed / 1e12
    print(f"Attention {seq_len}x{seq_len}: {ops:.2f} TFLOPS")
    return ops

# 运行测试
print("=== GPU Benchmark ===")
benchmark_matmul()
benchmark_attention()
```

### 预期性能指标

| 显卡 | MatMul TFLOPS | Attention TFLOPS | 备注 |
|------|--------------|-----------------|------|
| RTX 3060 | ~50 | ~40 | FP16 |
| RTX 4090 | ~165 | ~130 | FP16 + Tensor Core |
| A100 80G | ~312 | ~250 | FP16 + Tensor Core |
| H100 | ~989 | ~800 | FP8 + Tensor Core |

---

## 🐳 Docker 环境（可选但推荐）

```dockerfile
# Dockerfile.llm
FROM nvidia/cuda:12.1.0-devel-ubuntu22.04

# Python
RUN apt-get update && apt-get install -y python3.10 python3.10-venv
RUN python3.10 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 工作目录
WORKDIR /workspace
```

```bash
# 构建镜像
docker build -f Dockerfile.llm -t llm-dev .

# 运行容器
docker run --gpus all -it --rm \
  -v $(pwd):/workspace \
  -v ~/.cache:/root/.cache \
  llm-dev bash
```

---

## 📋 阶段检查清单

- [ ] CUDA 12.1+ 安装完成
- [ ] PyTorch 2.2+ 安装完成且 GPU 可用
- [ ] 核心依赖库安装完成
- [ ] GPU 基准测试通过（达到预期 TFLOPS 的 60%+）
- [ ] Docker 环境搭建完成（可选）

---

## ⚠️ 常见问题

1. **CUDA 版本不匹配**：确保驱动版本 ≥ CUDA 要求的最低版本
2. **GPU 内存不足**：使用 `nvidia-smi` 检查显存占用，关闭其他进程
3. **PyTorch GPU 不可用**：检查 `torch.version.cuda` 是否与系统 CUDA 匹配

---

> **参考来源**：NVIDIA CUDA 文档、PyTorch 官方安装指南
