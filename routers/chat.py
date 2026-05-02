# ============================================================
# routers/chat.py — 对话接口
#
# 这是前端"AI 对话"页面用到的所有接口。
# 核心是 SSE 流式输出：每生成一个 token 就立刻推给前端显示，
# 而不是等全部生成完再一次性返回。
#
# 前端对应文件：index.html 里的 sendMsg() 函数
# ============================================================

import json
import asyncio
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from loguru import logger

from models.schemas import ChatRequest, ChatResp, AIMode
from services.llm_router import llm_router
from services.rag_service import rag_service
from config import settings

router = APIRouter(prefix="/api/chat", tags=["对话"])


# ============================================================
# SSE 流式对话接口（主接口）
#
# 前端对接方式（在 index.html 的 sendMsg 函数里替换 mockReply）：
#
# async function sendMsg() {
#   const response = await fetch('/api/chat/stream', {
#     method: 'POST',
#     headers: { 'Content-Type': 'application/json' },
#     body: JSON.stringify({
#       message: userText,
#       kb_id: currentKbId,   // 当前知识库 ID，没选知识库传 null
#       history: chatHistory,  // 历史消息数组
#       stream: true
#     })
#   });
#
#   const reader = response.body.getReader();
#   const decoder = new TextDecoder();
#
#   while (true) {
#     const { done, value } = await reader.read();
#     if (done) break;
#
#     // 解析 SSE 格式：每行是 "data: {...}\n\n"
#     const text = decoder.decode(value);
#     const lines = text.split('\n').filter(l => l.startsWith('data: '));
#     for (const line of lines) {
#       const data = JSON.parse(line.replace('data: ', ''));
#       if (data.type === 'token') {
#         appendToken(data.content);    // 追加文字到气泡
#       } else if (data.type === 'done') {
#         showSources(data.sources);    // 显示来源
#         enableSendBtn();
#       } else if (data.type === 'error') {
#         showError(data.msg);
#       }
#     }
#   }
# }
# ============================================================

@router.post("/stream")
async def chat_stream(req: ChatRequest):
    """
    SSE 流式对话。
    前端每调用一次，后端就开始流式生成回答，逐 token 推给前端。
    """
    return StreamingResponse(
        _stream_generator(req),
        media_type="text/event-stream",   # SSE 的 Content-Type
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",    # 禁止 Nginx 缓冲，让 SSE 实时推
        }
    )


async def _stream_generator(req: ChatRequest) -> AsyncGenerator[str, None]:
    """
    实际的流式生成逻辑。
    yield "data: {...}\n\n" 格式就是标准 SSE。
    """
    sources = []

    try:
        # --------------------------------------------------
        # Step 1：RAG 检索（如果指定了知识库）
        # --------------------------------------------------
        system_prompt = ""
        if req.kb_id:
            # 用用户问题检索相关文档片段
            chunks = await rag_service.retrieve(
                query=req.message,
                kb_id=req.kb_id,
                top_k=settings.top_k,
            )
            # 把检索结果拼成 system prompt
            system_prompt = rag_service.build_system_prompt(chunks)
            sources = [c.dict() for c in chunks]

        # --------------------------------------------------
        # Step 2：流式调用 LLM，逐 token yield 给前端
        # --------------------------------------------------
        async for token in llm_router.chat_stream(req.history, system_prompt):

            # 检测到错误标记，停止输出
            if token == "[ERROR]":
                yield _sse({"type": "error", "msg": "模型调用失败，请检查配置"})
                return

            # 正常 token，推给前端
            yield _sse({"type": "token", "content": token})

        # --------------------------------------------------
        # Step 3：全部生成完毕，推送结束事件（含来源）
        # --------------------------------------------------
        yield _sse({
            "type":    "done",
            "sources": sources,
            "model":   llm_router.current_model_name(),
            "mode":    settings.ai_mode,
        })

    except asyncio.CancelledError:
        # 前端关闭连接时会触发，正常现象
        logger.info("客户端断开 SSE 连接")

    except Exception as e:
        logger.error(f"流式对话异常: {e}")
        yield _sse({"type": "error", "msg": str(e)})


def _sse(data: dict) -> str:
    """把字典转成 SSE 格式的字符串"""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


# ============================================================
# 非流式对话（简单场景用，一次性返回）
#
# 前端对接：
# const resp = await fetch('/api/chat', { method:'POST', ... });
# const data = await resp.json();
# showMessage(data.data.answer);
# ============================================================

@router.post("")
async def chat(req: ChatRequest) -> dict:
    """非流式对话，等 LLM 全部生成完才返回"""
    sources = []
    system_prompt = ""

    if req.kb_id:
        chunks = await rag_service.retrieve(req.message, req.kb_id)
        system_prompt = rag_service.build_system_prompt(chunks)
        sources = [c.dict() for c in chunks]

    answer = await llm_router.chat(req.history, system_prompt)

    return {
        "code": 0,
        "data": {
            "answer":  answer,
            "sources": sources,
            "model":   llm_router.current_model_name(),
            "mode":    settings.ai_mode,
        }
    }