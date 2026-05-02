# ============================================================
# models/schemas.py — 数据模型定义
#
# Pydantic 模型有两个作用：
# 1. 请求体校验：自动验证前端发来的 JSON 字段类型/必填
# 2. 响应体序列化：把 Python 对象转成 JSON 返回给前端
#
# 命名规范：
#   XxxCreate  = 创建时的请求体（前端发过来）
#   XxxUpdate  = 更新时的请求体
#   XxxOut     = 响应体（返回给前端）
# ============================================================

from pydantic import BaseModel, Field
from typing import Optional, List, Any
from datetime import datetime
from enum import Enum


# ============================================================
# 枚举类型（限定字段只能是这些值之一）
# ============================================================

class AIMode(str, Enum):
    LOCAL = "local"   # 本地 Ollama
    API   = "api"     # 云端 API


class DocStatus(str, Enum):
    PENDING    = "pending"     # 等待处理
    PROCESSING = "processing"  # 处理中
    READY      = "ready"       # 已就绪，可检索
    ERROR      = "error"       # 处理失败


class APIProvider(str, Enum):
    OPENAI    = "openai"
    ANTHROPIC = "anthropic"
    QWEN      = "qwen"
    DEEPSEEK  = "deepseek"
    ZHIPU     = "zhipu"


# ============================================================
# 通用响应包装
# ============================================================

class BaseResp(BaseModel):
    """所有接口的统一响应格式"""
    code: int    = 0        # 0 = 成功，非 0 = 失败
    msg:  str    = "ok"     # 提示信息
    data: Any    = None     # 实际数据


# ============================================================
# 知识库（Knowledge Base）
# ============================================================

class KBCreate(BaseModel):
    """创建知识库 — 请求体"""
    name: str = Field(..., min_length=1, max_length=50, description="知识库名称")
    desc: str = Field("", max_length=200, description="描述（可选）")
    color: str = Field("blue", description="标识颜色：green/blue/amber/purple")

class KBOut(BaseModel):
    """知识库 — 响应体"""
    id:         int
    name:       str
    desc:       str
    color:      str
    doc_count:  int          # 文档数量
    created_at: datetime

    class Config:
        from_attributes = True  # 允许从 ORM 对象构造


# ============================================================
# 文档（Document）
# ============================================================

class DocOut(BaseModel):
    """文档 — 响应体"""
    id:          int
    kb_id:       int
    name:        str         # 原始文件名
    file_type:   str         # pdf / docx / txt / md
    file_size:   int         # 字节数
    chunk_count: int         # 切片数量
    status:      DocStatus
    error_msg:   Optional[str] = None
    created_at:  datetime

    class Config:
        from_attributes = True


class UploadResp(BaseModel):
    """上传文件接口的响应"""
    task_id:    str   # Celery 任务 ID，用于轮询进度
    file_count: int   # 本次上传的文件数量
    msg:        str   = "上传成功，正在处理中"


class TaskStatusOut(BaseModel):
    """任务进度查询响应"""
    task_id:  str
    status:   str    # pending / started / success / failure
    progress: int    # 0-100
    msg:      str    = ""


# ============================================================
# 对话（Chat）
# ============================================================

class Message(BaseModel):
    """单条消息"""
    role:    str   # "user" | "assistant" | "system"
    content: str


class ChatRequest(BaseModel):
    """
    发送消息 — 请求体
    前端发送：POST /api/chat
    """
    message:  str            = Field(..., min_length=1, description="用户问题")
    kb_id:    Optional[int]  = Field(None, description="知识库 ID，None 表示不检索")
    history:  List[Message]  = Field([], description="历史消息（最近 N 轮）")
    stream:   bool           = Field(True, description="是否流式输出")


class SourceChunk(BaseModel):
    """检索到的来源片段"""
    doc_name: str   # 文档名称
    content:  str   # 片段内容摘要
    score:    float # 相关性分数 0-1


class ChatResp(BaseModel):
    """
    非流式对话响应（stream=False 时）
    流式响应直接用 SSE，不走这个模型
    """
    answer:  str
    sources: List[SourceChunk] = []
    model:   str
    mode:    AIMode


# ============================================================
# SSE 流式响应的数据格式（前端用 EventSource 接收）
# ============================================================
# 每个 SSE event 的 data 字段是这两种之一：
#
# 1. token 事件（逐字输出）：
#    { "type": "token", "content": "你好" }
#
# 2. done 事件（结束）：
#    { "type": "done", "sources": [...], "model": "qwen2.5:7b" }
#
# 3. error 事件（出错）：
#    { "type": "error", "msg": "模型连接失败" }


# ============================================================
# 系统配置（Config）
# ============================================================

class ConfigOut(BaseModel):
    """GET /api/config 的响应"""
    ai_mode:          AIMode
    ollama_base_url:  str
    local_chat_model: str
    local_embed_model:str
    api_provider:     APIProvider
    api_model:        str
    chunk_size:       int
    chunk_overlap:    int
    top_k:            int
    # 注意：API Key 不在响应里返回，安全原则


class ConfigUpdate(BaseModel):
    """POST /api/config 的请求体"""
    ai_mode:           Optional[AIMode]       = None
    ollama_base_url:   Optional[str]          = None
    local_chat_model:  Optional[str]          = None
    local_embed_model: Optional[str]          = None
    api_provider:      Optional[APIProvider]  = None
    api_model:         Optional[str]          = None
    # API Key 单独接口处理，避免意外泄露
    api_key:           Optional[str]          = None
    chunk_size:        Optional[int]          = Field(None, ge=128, le=2048)
    chunk_overlap:     Optional[int]          = Field(None, ge=0,   le=256)
    top_k:             Optional[int]          = Field(None, ge=1,   le=20)