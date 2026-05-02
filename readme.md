requirements.txt - 项目依赖
requirements.txt

.env.example - 环境变量模板
.env.example

config.py - 全局配置读取
config.py

models/schemas.py - 所有数据模型（请求体 & 响应体）
schemas.py

services/llm_router.py - AI双模式推理核心
llm_router.py

services/rag_service.py - RAG检索服务
rag_service.py

routers/chat.py - 对话接口（核心SSE流式）
chat.py

routers/documents.py - 文档上传与管理接口
documents.py

routers/knowledge_bases.py 和 config_router.py
knowledge_bases.py

routers/config_router.py - 系统配置接口
config_router.py

main.py - FastAPI 应用入口
main.py

API对接文档 - 完整的前后端接口对照页面
api_docs.html

