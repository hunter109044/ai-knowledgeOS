# ============================================================
# config.py — 全局配置
# 使用 pydantic-settings 自动从 .env 文件读取配置
# 好处：改配置只需改 .env，代码不用动
# ============================================================

from pydantic_settings import BaseSettings
from functools import lru_cache
from pathlib import Path


class Settings(BaseSettings):
    """
    所有配置项都在这里定义。
    字段名对应 .env 文件里的 KEY（大小写不敏感）。
    等号后面是默认值，.env 里有值时会自动覆盖。
    """

    # --- 基础 ---
    app_name: str = "KnowledgeOS"
    app_env: str = "development"
    debug: bool = True
    secret_key: str = "dev-secret-key"  # 生产环境必须在 .env 里改掉！

    # --- 服务 ---
    host: str = "0.0.0.0"
    port: int = 8000
    frontend_url: str = "http://localhost:5500"  # 前端地址，用于 CORS

    # --- 数据库 ---
    database_url: str = "sqlite+aiosqlite:///./data/knowledge_os.db"

    # --- AI 模式 ---
    ai_mode: str = "local"  # "local" | "api"

    # --- 本地 Ollama ---
    ollama_base_url: str = "http://localhost:11434"
    local_chat_model: str = "qwen2.5:7b"
    local_embed_model: str = "nomic-embed-text"

    # --- OpenAI ---
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o"

    # --- Anthropic ---
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-6"

    # --- 通义千问 ---
    dashscope_api_key: str = ""
    qwen_model: str = "qwen-plus"

    # --- DeepSeek ---
    deepseek_api_key: str = ""
    deepseek_model: str = "deepseek-chat"

    # --- 当前 API 服务商（ai_mode=api 时生效）---
    api_provider: str = "openai"  # openai | anthropic | qwen | deepseek

    # --- 向量数据库 ---
    chroma_path: str = "./data/chroma"
    chroma_collection_prefix: str = "kb_"

    # --- 文件存储 ---
    upload_dir: str = "./data/uploads"
    max_upload_size_mb: int = 50

    # --- RAG ---
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k: int = 5

    # --- Celery ---
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    class Config:
        env_file = ".env"           # 从 .env 文件读取
        env_file_encoding = "utf-8"
        case_sensitive = False      # KEY 大小写不敏感


@lru_cache()  # 缓存，避免重复读文件（单例模式）
def get_settings() -> Settings:
    """获取全局配置，整个项目通过这个函数取配置"""
    return Settings()


# 快捷引用，在其他文件里 from config import settings 即可
settings = get_settings()


def ensure_dirs():
    """确保必要的目录存在，启动时调用一次"""
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.chroma_path).mkdir(parents=True, exist_ok=True)
    Path("./data").mkdir(parents=True, exist_ok=True)