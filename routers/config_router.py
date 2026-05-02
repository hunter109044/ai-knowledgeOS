# ============================================================
# routers/config_router.py — 系统配置接口
#
# 前端设置页的所有配置读写都走这里
# ============================================================

from fastapi import APIRouter
from models.schemas import ConfigOut, ConfigUpdate, AIMode, APIProvider
from config import settings

router = APIRouter(prefix="/api/config", tags=["系统配置"])


# ============================================================
# 读取当前配置
#
# 前端对接（init() 里调用，初始化设置页 / 侧边栏状态）：
# const resp = await fetch('/api/config');
# const cfg = (await resp.json()).data;
# setMode(cfg.ai_mode);
# document.getElementById('cfg-ollama-url').value = cfg.ollama_base_url;
# ============================================================

@router.get("")
async def get_config():
    """获取当前系统配置（不含 API Key）"""
    # 从 settings 读取当前值
    api_model = {
        "openai":    settings.openai_model,
        "anthropic": settings.anthropic_model,
        "qwen":      settings.qwen_model,
        "deepseek":  settings.deepseek_model,
    }.get(settings.api_provider, settings.openai_model)

    return {
        "code": 0,
        "data": {
            "ai_mode":           settings.ai_mode,
            "ollama_base_url":   settings.ollama_base_url,
            "local_chat_model":  settings.local_chat_model,
            "local_embed_model": settings.local_embed_model,
            "api_provider":      settings.api_provider,
            "api_model":         api_model,
            "chunk_size":        settings.chunk_size,
            "chunk_overlap":     settings.chunk_overlap,
            "top_k":             settings.top_k,
        }
    }


# ============================================================
# 保存配置
#
# 前端对接（点击"保存配置"按钮）：
# await fetch('/api/config', {
#   method: 'POST',
#   headers: { 'Content-Type': 'application/json' },
#   body: JSON.stringify({
#     ai_mode: 'local',
#     ollama_base_url: 'http://localhost:11434',
#     local_chat_model: 'qwen2.5:7b',
#     ...
#   })
# });
# ============================================================

@router.post("")
async def update_config(body: ConfigUpdate):
    """
    保存配置。
    注意：这里修改的是运行时 settings，重启后会从 .env 重新加载。
    生产环境应该把配置写回 .env 或数据库。
    """
    # 遍历请求体中不为 None 的字段，更新 settings
    for field, value in body.dict(exclude_none=True).items():
        if field == "api_key":
            # API Key 特殊处理：写入对应的 env 变量
            _save_api_key(settings.api_provider, value)
        elif hasattr(settings, field):
            # 运行时修改（重启会丢失，生产环境需写回 .env）
            object.__setattr__(settings, field, value)

    return {"code": 0, "msg": "配置已保存"}


def _save_api_key(provider: str, key: str):
    """
    把 API Key 写入 .env 文件（持久化）。
    TODO: 生产环境用更安全的密钥管理（如 vault）
    """
    key_field = {
        "openai":    "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "qwen":      "DASHSCOPE_API_KEY",
        "deepseek":  "DEEPSEEK_API_KEY",
    }.get(provider)

    if not key_field:
        return

    # 简单的 .env 写入（行替换）
    env_path = ".env"
    try:
        import re
        try:
            with open(env_path, "r") as f:
                content = f.read()
        except FileNotFoundError:
            content = ""

        pattern = rf"^{key_field}=.*$"
        new_line = f"{key_field}={key}"
        if re.search(pattern, content, re.MULTILINE):
            content = re.sub(pattern, new_line, content, flags=re.MULTILINE)
        else:
            content += f"\n{new_line}"

        with open(env_path, "w") as f:
            f.write(content)
    except Exception as e:
        from loguru import logger
        logger.error(f"写入 API Key 失败: {e}")


# ============================================================
# 测试模型连接
#
# 前端对接（可选：在设置页加一个"测试连接"按钮）：
# const resp = await fetch('/api/config/test', { method: 'POST' });
# const data = await resp.json();
# showToast(data.data.ok ? '连接成功' : '连接失败：' + data.data.msg);
# ============================================================

@router.post("/test")
async def test_connection():
    """测试当前 AI 模型是否可用"""
    from services.llm_router import llm_router
    from models.schemas import Message
    try:
        answer = await llm_router.chat(
            messages=[Message(role="user", content="你好，回复'OK'即可")],
        )
        return {"code": 0, "data": {"ok": True,  "reply": answer[:100]}}
    except Exception as e:
        return {"code": 1, "data": {"ok": False, "msg": str(e)}}