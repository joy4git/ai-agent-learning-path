# 阶段十四：模型部署与服务

> **目标**：掌握 LLM 推理服务的全套部署技术，实现高性能推理服务  
> **时长**：4-6 周（全职）  
> **核心产出**：部署一个高性能 LLM 推理服务，支持并发请求

---

## 🏗️ 部署技术全景

```
LLM 部署服务栈
├── 推理引擎 ⭐⭐⭐⭐⭐
│   ├── vLLM ⭐⭐⭐⭐⭐（生产首选）
│   ├── TGI（HuggingFace）⭐⭐⭐⭐
│   ├── TensorRT-LLM ⭐⭐⭐⭐（NVIDIA 官方）
│   └── llama.cpp ⭐⭐⭐⭐（CPU/边缘）
├── 服务框架 ⭐⭐⭐
│   ├── FastAPI + Uvicorn ⭐⭐⭐⭐
│   ├── Triton Inference Server ⭐⭐⭐
│   └── Ray Serve ⭐⭐
├── 负载均衡与调度 ⭐⭐⭐
│   ├── Request 排队 ⭐⭐⭐
│   ├── 动态批处理 ⭐⭐⭐⭐
│   └── 自动扩缩容 ⭐⭐
└── 监控与优化 ⭐⭐⭐
    ├── 性能监控 ⭐⭐⭐⭐
    ├── A/B 测试 ⭐⭐
    └── 灰度发布 ⭐⭐
```

---

## 1.1 vLLM 深度使用

### 1.1.1 vLLM 架构解析

```python
"""
vLLM 核心架构解析

vLLM 的三大创新：
1. PagedAttention：KV Cache 分页管理
2. Continuous Batching：请求级批处理
3. CUDA Graphs：消除 Python 开销

PagedAttention 原理：
- 将 KV Cache 分为固定大小的 block（16 tokens/block）
- 每个请求的 KV Cache 映射到非连续 block
- 类似操作系统的虚拟内存
- 内存利用率从 ~30% 提升到 ~90%+

Continuous Batching：
- 传统批处理：等所有请求完成才能批处理下一个 batch
- Continuous Batching：每个请求独立完成，随时插入新请求
- 吞吐量提升 2-4x
"""

import vllm
from vllm import LLM, SamplingParams

# 加载模型
llm = LLM(
    model="meta-llama/Llama-2-7b-hf",
    tensor_parallel_size=1,  # GPU 数量
    gpu_memory_utilization=0.9,  # GPU 内存利用率
    max_num_batched_tokens=4096,  # 最大 batch token 数
    max_num_seqs=256,  # 最大并发请求数
    dtype="float16",  # 计算精度
)

# 采样参数
sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    max_tokens=512,
    stop=["\n"],
)

# 生成
prompts = [
    "解释量子计算：",
    "Python 中如何实现装饰器：",
    "Transformer 的核心思想：",
]

outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    print(f"Prompt: {output.prompt!r}")
    print(f"Generated: {output.outputs[0].text!r}")
    print("---")
```

### 1.1.2 vLLM 性能调优

```python
"""
vLLM 性能调优指南

关键参数及其影响：

| 参数 | 默认值 | 调大效果 | 调小效果 |
|------|--------|---------|---------|
| gpu_memory_utilization | 0.9 | 支持更大 batch | 减少 OOM |
| max_num_batched_tokens | 4096 | 更高吞吐 | 减少延迟 |
| max_num_seqs | 256 | 更多并发 | 减少内存 |
| tensor_parallel_size | 1 | 跨卡并行 | 单卡运行 |
| dtype | float16 | 更快 | 更准 |
| quantization | None | INT4/INT8 | FP16 |

性能基准（Llama-2-7B, A100-80GB）：
- 无量化: ~100 tokens/s/token（吞吐量）
- INT8 量化: ~150 tokens/s/token
- INT4 量化: ~200 tokens/s/token
- 延迟（TTFT）: ~50ms（首 token 延迟）
"""

# INT8 量化部署
llm_quantized = LLM(
    model="meta-llama/Llama-2-7b-hf",
    quantization="awq",  # AWQ INT4 量化
    tensor_parallel_size=1,
)

# TensorRT-LLM 部署（NVIDIA 官方，性能最优）
import tensorrt_llm

engine = tensorrt_llm.BuilderConfig(
    num_layers=32,
    num_heads=32,
    hidden_size=4096,
    vocab_size=32000,
)

# 编译引擎
builder = tensorrt_llm.Builder(engine)
builder.build_cuda_engine(builder.create_network())
```

---

## 1.2 FastAPI 推理服务

### 1.2.1 完整的推理 API

```python
"""
完整的 LLM 推理 API 服务

功能：
1. 文本生成（/generate）
2. 流式输出（/stream）
3. 批量生成（/batch-generate）
4. 健康检查（/health）
5. 性能监控（/metrics）
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import asyncio
import time
import uvicorn

app = FastAPI(title="LLM Inference Service")

# 请求模型
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 0
    stop: List[str] = []

class StreamRequest(BaseModel):
    prompt: str
    max_tokens: int = 512
    temperature: float = 0.7

class BatchRequest(BaseModel):
    prompts: List[str]
    max_tokens: int = 512
    temperature: float = 0.7

# 全局模型加载（启动时加载一次）
llm = None
model_loaded = False

@app.on_event("startup")
async def startup_event():
    """服务启动时加载模型"""
    global llm, model_loaded
    from vllm import LLM
    llm = LLM(model="meta-llama/Llama-2-7b-hf", tensor_parallel_size=1)
    model_loaded = True

@app.post("/generate")
async def generate(request: GenerateRequest):
    """文本生成接口"""
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    start_time = time.time()
    
    from vllm import SamplingParams
    sampling_params = SamplingParams(
        temperature=request.temperature,
        top_p=request.top_p,
        max_tokens=request.max_tokens,
        stop=request.stop,
    )
    
    output = llm.generate([request.prompt], sampling_params)
    
    elapsed = time.time() - start_time
    tokens_per_sec = request.max_tokens / elapsed if elapsed > 0 else 0
    
    return {
        "text": output[0].outputs[0].text,
        "tokens": len(output[0].outputs[0].text.split()),
        "latency_ms": elapsed * 1000,
        "tokens_per_sec": tokens_per_sec,
    }

@app.post("/stream")
async def stream(request: StreamRequest):
    """流式输出接口"""
    # 使用 SSE（Server-Sent Events）流式返回
    from vllm import SamplingParams
    sampling_params = SamplingParams(
        temperature=request.temperature,
        max_tokens=request.max_tokens,
    )
    
    async def event_generator():
        outputs = llm.generate([request.prompt], sampling_params, stream=True)
        async for output in outputs:
            token = output.outputs[0].text
            yield f"data: {token}\n\n"
    
    from fastapi.responses import StreamingResponse
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream"
    )

@app.post("/batch-generate")
async def batch_generate(request: BatchRequest):
    """批量生成接口"""
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    from vllm import SamplingParams
    sampling_params = SamplingParams(
        temperature=request.temperature,
        max_tokens=request.max_tokens,
    )
    
    outputs = llm.generate(request.prompts, sampling_params)
    
    results = []
    for output in outputs:
        results.append({
            "text": output.outputs[0].text,
            "tokens": len(output.outputs[0].text.split()),
        })
    
    return {"results": results}

@app.get("/health")
async def health():
    """健康检查"""
    return {
        "status": "healthy" if model_loaded else "unhealthy",
        "model": "Llama-2-7B",
        "gpu_memory": "available" if model_loaded else "loading",
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

---

## 📋 阶段学习清单

### 从零实现
- [ ] FastAPI 推理服务（含流式输出）
- [ ] vLLM 部署与调优
- [ ] Docker 容器化部署
- [ ] Kubernetes 部署（可选）

### 实践项目
- [ ] 部署 vLLM 服务，对比不同 batch size 的吞吐量
- [ ] 实现流式输出接口
- [ ] 压测：100 并发请求下的性能表现
- [ ] 部署量化模型（INT4/INT8）

### 论文精读
- [ ] PagedAttention (vLLM, 2023)
- [ ] TensorRT-LLM (NVIDIA, 2023)

---

> **参考来源**：本阶段基于 vLLM、TGI、TensorRT-LLM 的工程实践深度定制。
