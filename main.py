# ============================================================
# main.py — FastAPI 应用入口
#
# 启动命令：
#   开发模式（热重载）：uvicorn main:app --reload --port 8000
#   生产模式：         uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
#
# 启动后可访问：
#   API 文档（Swagger）：http://localhost:8000/docs
#   API 文档（ReDoc）：  http://localhost:8000/redoc
# ============================================================

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager
from loguru import logger
from pathlib import Path

from config import settings, ensure_dirs


# ============================================================
# 生命周期：应用启动 / 关闭时执行的逻辑
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---------- 启动时 ----------
    logger.info(f"🚀 {settings.app_name} 启动中...")
    ensure_dirs()   # 创建必要目录（uploads、chroma 等）

    # 预热向量模型（可选，避免第一次请求慢）
    # from services.llm_router import llm_router
    # await llm_router.embed("warmup")

    logger.info(f"✅ 启动成功 | AI 模式：{settings.ai_mode} | 端口：{settings.port}")

    yield  # 应用正常运行中...

    # ---------- 关闭时 ----------
    logger.info("👋 应用正在关闭...")


# ============================================================
# 创建 FastAPI 实例
# ============================================================

app = FastAPI(
    title="KnowledgeOS API",
    description="企业级 AI 知识库系统后端接口",
    version="0.1.0",
    lifespan=lifespan,
    # 生产环境可以关掉文档：docs_url=None, redoc_url=None
)


# ============================================================
# 跨域配置（CORS）
# 本地开发时前端在不同端口，必须配置这个才能请求成功
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        settings.frontend_url,   # 前端地址（如 http://localhost:5500）
        "http://localhost:3000",  # 常见前端开发端口
        "http://localhost:5173",  # Vite 开发端口
        "http://127.0.0.1:5500", # VS Code Live Server
        "http://127.0.0.1:8080",
    ],
    allow_credentials=True,
    allow_methods=["*"],   # 允许所有 HTTP 方法
    allow_headers=["*"],   # 允许所有请求头
)


# ============================================================
# 注册路由
# 每个路由文件处理一类接口，这里统一挂载
# ============================================================

from routers import chat, documents, knowledge_bases, config_router

app.include_router(chat.router)
app.include_router(documents.router)
app.include_router(knowledge_bases.router)
app.include_router(config_router.router)


# ============================================================
# 静态文件服务（可选）
# 如果你想让 FastAPI 直接服务前端 HTML，取消下面的注释
# 访问 http://localhost:8000 就能看到前端页面
# ============================================================

# 如果 frontend 目录存在，挂载静态文件
_frontend_dir = Path("frontend")
if _frontend_dir.exists():
    app.mount("/static", StaticFiles(directory="frontend"), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_frontend():
        """返回前端 index.html"""
        return FileResponse("frontend/index.html")


# ============================================================
# 健康检查接口
# 运维监控用，确认服务是否存活
#
# 前端对接（可选）：
# const resp = await fetch('/api/health');
# console.log((await resp.json()).data.status);  // "ok"
# ============================================================

@app.get("/api/health", tags=["系统"])
async def health_check():
    """健康检查"""
    return {
        "code": 0,
        "data": {
            "status":   "ok",
            "app":      settings.app_name,
            "ai_mode":  settings.ai_mode,
            "model":    settings.local_chat_model if settings.ai_mode == "local" else settings.openai_model,
        }
    }


# ============================================================
# 直接运行入口（python main.py）
# ============================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,   # debug 模式下热重载
        log_level="info",
    )