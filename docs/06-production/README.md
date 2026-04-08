# 阶段六：生产部署

> **目标**: 掌握 AI Agent 的生产级部署和运维能力  
> **时长**: 2-3 个月（全职）或 3-4 个月（兼职）  
> **前置要求**: 完成阶段五（高级主题）

---

## 🏗️ 系统架构设计

### 1.1 微服务架构

```
┌─────────────────────────────────────────────────────────────┐
│                    Production Architecture                   │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │   API       │    │   API       │    │   API       │     │
│  │   Gateway   │───►│   Gateway   │───►│   Gateway   │     │
│  │  (负载均衡)  │    │  (负载均衡)  │    │  (负载均衡)  │     │
│  └─────────────┘    └─────────────┘    └─────────────┘     │
│         │                  │                  │             │
│         ▼                  ▼                  ▼             │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │   Agent     │    │   Agent     │    │   Agent     │     │
│  │   Service   │    │   Service   │    │   Service   │     │
│  │  (微服务 1)  │    │  (微服务 2)  │    │  (微服务 N)  │     │
│  └──────┬──────┘    └──────┬──────┘    └──────┬──────┘     │
│         │                  │                  │             │
│         └──────────────────┼──────────────────┘             │
│                            │                                │
│         ┌──────────────────┼──────────────────┐            │
│         ▼                  ▼                  ▼            │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │   Database  │    │   Cache     │    │   Queue     │     │
│  │   (MySQL)   │    │   (Redis)   │    │   (RabbitMQ)│     │
│  └─────────────┘    └─────────────┘    └─────────────┘     │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

#### 代码示例 - FastAPI 服务
```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import asyncio

app = FastAPI(
    title="AI Agent API",
    description="生产级 AI Agent 服务",
    version="1.0.0"
)

# 数据模型
class AgentRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    max_tokens: int = 512
    temperature: float = 0.7

class AgentResponse(BaseModel):
    response: str
    tokens_used: int
    latency_ms: float
    session_id: str

# Agent 服务
class AgentService:
    def __init__(self):
        self.llm = None
        self.memory = None
    
    async def process(self, request: AgentRequest) -> AgentResponse:
        """处理请求"""
        import time
        start_time = time.time()
        
        try:
            # 检索记忆
            if request.session_id:
                context = await self.memory.retrieve(request.session_id, request.query)
            else:
                context = []
            
            # 生成响应
            response = await self.llm.generate(
                query=request.query,
                context=context,
                max_tokens=request.max_tokens,
                temperature=request.temperature
            )
            
            # 更新记忆
            if request.session_id:
                await self.memory.store(
                    request.session_id,
                    request.query,
                    response
                )
            
            latency = (time.time() - start_time) * 1000
            
            return AgentResponse(
                response=response,
                tokens_used=len(response.split()),
                latency_ms=latency,
                session_id=request.session_id or self._generate_session_id()
            )
        
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    def _generate_session_id(self) -> str:
        import uuid
        return str(uuid.uuid4())

# API 端点
@app.post("/api/v1/agent", response_model=AgentResponse)
async def agent_endpoint(request: AgentRequest):
    service = AgentService()
    return await service.process(request)

@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "1.0.0"}
```

---

## 🐳 Docker 容器化

### 2.1 Dockerfile 编写

```dockerfile
# 多阶段构建优化
FROM python:3.10-slim as builder

# 安装构建依赖
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 创建虚拟环境
WORKDIR /app
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# 安装 Python 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 生产环境
FROM python:3.10-slim

# 安装运行时依赖
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 复制虚拟环境
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# 工作目录
WORKDIR /app

# 复制应用代码
COPY --chown=app:app . .

# 非 root 用户运行
RUN useradd -m -u 1000 app && chown -R app:app /app
USER app

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

### 2.2 Docker Compose 配置

```yaml
version: '3.8'

services:
  # API 服务
  api:
    build:
      context: .
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
    environment:
      - DATABASE_URL=postgresql://user:pass@db:5432/agent_db
      - REDIS_URL=redis://redis:6379
      - LLM_API_KEY=${LLM_API_KEY}
    depends_on:
      - db
      - redis
    restart: unless-stopped
    deploy:
      resources:
        limits:
          cpus: '2.0'
          memory: 4G
        reservations:
          cpus: '1.0'
          memory: 2G

  # 数据库
  db:
    image: postgres:15-alpine
    environment:
      - POSTGRES_DB=agent_db
      - POSTGRES_USER=user
      - POSTGRES_PASSWORD=pass
    volumes:
      - postgres_data:/var/lib/postgresql/data
    restart: unless-stopped

  # 缓存
  redis:
    image: redis:7-alpine
    command: redis-server --appendonly yes
    volumes:
      - redis_data:/data
    restart: unless-stopped

  # 消息队列
  rabbitmq:
    image: rabbitmq:3-management-alpine
    ports:
      - "15672:15672"
    environment:
      - RABBITMQ_DEFAULT_USER=user
      - RABBITMQ_DEFAULT_PASS=pass
    volumes:
      - rabbitmq_data:/var/lib/rabbitmq
    restart: unless-stopped

  # 监控
  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml
    restart: unless-stopped

  # 日志
  elasticsearch:
    image: elasticsearch:8.11.0
    environment:
      - discovery.type=single-node
      - xpack.security.enabled=false
    ports:
      - "9200:9200"
    volumes:
      - elasticsearch_data:/usr/share/elasticsearch/data
    restart: unless-stopped

volumes:
  postgres_data:
  redis_data:
  rabbitmq_data:
  elasticsearch_data:
```

---

## 🚀 部署策略

### 3.1 Kubernetes 部署

```yaml
# agent-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ai-agent
  labels:
    app: ai-agent
spec:
  replicas: 3
  selector:
    matchLabels:
      app: ai-agent
  template:
    metadata:
      labels:
        app: ai-agent
    spec:
      containers:
      - name: agent
        image: your-registry/ai-agent:latest
        ports:
        - containerPort: 8000
        env:
        - name: DATABASE_URL
          valueFrom:
            secretKeyRef:
              name: db-secret
              key: url
        - name: LLM_API_KEY
          valueFrom:
            secretKeyRef:
              name: llm-secret
              key: api-key
        resources:
          requests:
            memory: "2Gi"
            cpu: "1000m"
          limits:
            memory: "4Gi"
            cpu: "2000m"
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /ready
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: ai-agent-service
spec:
  selector:
    app: ai-agent
  ports:
    - protocol: TCP
      port: 80
      targetPort: 8000
  type: LoadBalancer
```

---

## 📊 监控与日志

### 4.1 指标监控

```python
from prometheus_client import Counter, Histogram, Gauge, start_http_server
import time
import asyncio

# 定义指标
REQUEST_COUNT = Counter(
    'agent_requests_total',
    'Total agent requests',
    ['method', 'endpoint', 'status']
)

REQUEST_LATENCY = Histogram(
    'agent_request_latency_seconds',
    'Request latency',
    ['endpoint'],
    buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
)

ACTIVE_SESSIONS = Gauge(
    'agent_active_sessions',
    'Number of active sessions'
)

TOKENS_USED = Counter(
    'agent_tokens_total',
    'Total tokens used',
    ['model']
)

class MonitoringMiddleware:
    def __init__(self, app):
        self.app = app
    
    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        
        start_time = time.time()
        endpoint = scope['path']
        
        try:
            await self.app(scope, receive, send)
            status = scope.get('response_status', 200)
        except Exception as e:
            status = 500
            raise
        finally:
            latency = time.time() - start_time
            
            REQUEST_COUNT.labels(
                method=scope['method'],
                endpoint=endpoint,
                status=status
            ).inc()
            
            REQUEST_LATENCY.labels(endpoint=endpoint).observe(latency)

# 启动指标服务器
start_http_server(8001)
```

---

### 4.2 日志系统

```python
import logging
import json
from datetime import datetime
from pathlib import Path

class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_record = {
            'timestamp': datetime.utcnow().isoformat(),
            'level': record.levelname,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }
        
        # 添加额外字段
        if hasattr(record, 'user_id'):
            log_record['user_id'] = record.user_id
        if hasattr(record, 'session_id'):
            log_record['session_id'] = record.session_id
        if hasattr(record, 'query'):
            log_record['query'] = record.query
        if hasattr(record, 'response'):
            log_record['response'] = record.response[:1000]  # 截断长文本
        
        return json.dumps(log_record, ensure_ascii=False)

def setup_logger(name: str, log_file: str = 'agent.log'):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # 文件处理器
    fh = logging.FileHandler(log_file)
    fh.setFormatter(JSONFormatter())
    logger.addHandler(fh)
    
    # 控制台处理器
    ch = logging.StreamHandler()
    ch.setFormatter(JSONFormatter())
    logger.addHandler(ch)
    
    return logger

# 使用示例
logger = setup_logger('agent')

# 记录日志
logger.info('请求处理开始', extra={
    'user_id': 'user123',
    'session_id': 'sess456',
    'query': '用户查询内容'
})
```

---

## 🔒 安全加固

### 5.1 认证与授权

```python
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from datetime import datetime, timedelta

SECRET_KEY = "your-secret-key"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

def create_access_token(data: dict, expires_delta: timedelta = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=15)
    
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

async def get_current_user(token: str = Depends(oauth2_scheme)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id: str = payload.get("sub")
        if user_id is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    
    return user_id

@app.get("/api/v1/agent/protected")
async def protected_endpoint(current_user: str = Depends(get_current_user)):
    return {"user_id": current_user, "message": "成功访问受保护资源"}
```

---

## 📈 性能优化

### 6.1 缓存策略

```python
import redis
from functools import wraps

class CacheManager:
    def __init__(self, redis_url: str = "redis://localhost:6379"):
        self.redis = redis.from_url(redis_url)
        self.ttl = 3600  # 1 小时
    
    def get(self, key: str):
        value = self.redis.get(key)
        return value.decode('utf-8') if value else None
    
    def set(self, key: str, value: str):
        self.redis.setex(key, self.ttl, value)
    
    def delete(self, key: str):
        self.redis.delete(key)
    
    def cache_result(self, ttl: int = None):
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                # 生成缓存键
                cache_key = f"{func.__name__}:{str(args)}:{str(kwargs)}"
                
                # 尝试从缓存获取
                cached = cache_manager.get(cache_key)
                if cached:
                    return cached
                
                # 执行函数
                result = func(*args, **kwargs)
                
                # 缓存结果
                cache_manager.set(cache_key, result)
                
                return result
            return wrapper
        return decorator

cache_manager = CacheManager()

# 使用示例
@cache_manager.cache_result(ttl=7200)  # 2 小时缓存
def generate_response(query: str):
    # 生成响应的逻辑
    return response
```

---

##