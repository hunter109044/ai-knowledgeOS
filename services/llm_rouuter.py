# ============================================================
# services/llm_router.py — AI 推理路由
#
# 这是整个项目最核心的服务之一。
# 它封装了"本地 Ollama"和"云端 API"两种模式，
# 上层代码只需调用 llm_router.chat()，不用关心底层用哪个模型。
#
# 设计模式：策略模式（Strategy Pattern）
# ============================================================

import json
from typing import AsyncGenerator, List
from loguru import logger

from config import settings
from models.schemas import Message, AIMode


class LLMRouter:
    """
    AI 推理统一入口。
    根据当前配置（settings.ai_mode）自动路由到本地或云端。
    """

    # ----------------------------------------------------------
    # 流式对话（主方法，前端用 SSE 接收）
    # 这是一个 async generator，yield 每一个 token
    # ----------------------------------------------------------
    async def chat_stream(
        self,
        messages: List[Message],
        system_prompt: str = "",
    ) -> AsyncGenerator[str, None]:
        """
        流式生成回答。
        用法：
            async for token in llm_router.chat_stream(messages):
                yield token

        参数：
            messages      : 对话历史，格式 [{"role":"user","content":"..."}]
            system_prompt : 系统提示词（RAG 检索结果会注入到这里）
        """
        # 把自定义 Message 列表转成标准 dict 格式
        msgs = self._build_messages(messages, system_prompt)

        if settings.ai_mode == AIMode.LOCAL:
            async for token in self._ollama_stream(msgs):
                yield token
        else:
            async for token in self._api_stream(msgs):
                yield token

    # ----------------------------------------------------------
    # 非流式对话（一次性返回完整答案，内部使用）
    # ----------------------------------------------------------
    async def chat(
        self,
        messages: List[Message],
        system_prompt: str = "",
    ) -> str:
        """
        一次性返回完整回答字符串（不流式）。
        适合内部调用，比如生成摘要、关键词提取等。
        """
        full = ""
        async for token in self.chat_stream(messages, system_prompt):
            full += token
        return full

    # ----------------------------------------------------------
    # 文本向量化（Embedding）
    # 把一段文字转成向量数组，用于存入向量数据库
    # ----------------------------------------------------------
    async def embed(self, text: str) -> List[float]:
        """
        把文本转成 embedding 向量。
        用于：上传文档时的向量化 / 用户提问时的查询向量化

        返回：[0.123, -0.456, ...] 这样的浮点数列表
        """
        if settings.ai_mode == AIMode.LOCAL:
            return await self._ollama_embed(text)
        else:
            return await self._openai_embed(text)

    # ----------------------------------------------------------
    # 内部方法：本地 Ollama 流式
    # ----------------------------------------------------------
    async def _ollama_stream(self, messages: list) -> AsyncGenerator[str, None]:
        """
        调用本地 Ollama API 进行流式推理。
        前提：本机要先运行 `ollama serve`，并且已拉取模型。
        命令：ollama pull qwen2.5:7b
        """
        try:
            import ollama  # 本地 import，避免没装包时崩溃

            # 流式调用 Ollama
            stream = ollama.chat(
                model=settings.local_chat_model,
                messages=messages,
                stream=True,  # 开启流式
                options={
                    "temperature": 0.7,   # 创造性（0=保守，1=随机）
                    "top_p": 0.9,
                    "num_ctx": 8192,      # 上下文窗口大小
                }
            )

            for chunk in stream:
                # chunk.message.content 是本次 token
                token = chunk.message.content
                if token:
                    yield token

        except Exception as e:
            logger.error(f"Ollama 调用失败: {e}")
            yield f"[错误] 本地模型调用失败：{str(e)}"
            yield "[ERROR]"  # 前端收到这个标记表示出错了

    # ----------------------------------------------------------
    # 内部方法：云端 API 流式（通过 OpenAI 兼容接口）
    # ----------------------------------------------------------
    async def _api_stream(self, messages: list) -> AsyncGenerator[str, None]:
        """
        调用云端 API 进行流式推理。
        使用 LiteLLM 统一代理所有供应商，格式统一。

        支持的供应商（在 .env 里配置 API_PROVIDER）：
        - openai      : gpt-4o 等
        - anthropic   : claude-sonnet-4-6 等
        - qwen        : qwen-plus 等
        - deepseek    : deepseek-chat 等
        """
        try:
            import litellm  # 统一代理层

            # LiteLLM 用模型名称前缀来区分供应商
            # 例如："anthropic/claude-sonnet-4-6"
            model_name = self._get_api_model_name()

            response = await litellm.acompletion(
                model=model_name,
                messages=messages,
                stream=True,
                temperature=0.7,
                max_tokens=2048,
                api_key=self._get_api_key(),
                api_base=settings.openai_base_url if settings.api_provider == "openai" else None,
            )

            async for chunk in response:
                # LiteLLM 统一格式，和 OpenAI 一样
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content

        except Exception as e:
            logger.error(f"云端 API 调用失败: {e}")
            yield f"[错误] 云端 API 调用失败：{str(e)}"
            yield "[ERROR]"

    # ----------------------------------------------------------
    # 内部方法：Ollama Embedding
    # ----------------------------------------------------------
    async def _ollama_embed(self, text: str) -> List[float]:
        try:
            import ollama
            resp = ollama.embeddings(
                model=settings.local_embed_model,
                prompt=text,
            )
            return resp["embedding"]
        except Exception as e:
            logger.error(f"Ollama embedding 失败: {e}")
            raise

    # ----------------------------------------------------------
    # 内部方法：OpenAI Embedding
    # ----------------------------------------------------------
    async def _openai_embed(self, text: str) -> List[float]:
        try:
            from openai import AsyncOpenAI
            client = AsyncOpenAI(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
            )
            resp = await client.embeddings.create(
                model="text-embedding-3-small",
                input=text,
            )
            return resp.data[0].embedding
        except Exception as e:
            logger.error(f"OpenAI embedding 失败: {e}")
            raise

    # ----------------------------------------------------------
    # 工具方法
    # ----------------------------------------------------------
    def _build_messages(self, messages: List[Message], system_prompt: str) -> list:
        """把 Pydantic Message 列表转成标准 dict，加上 system prompt"""
        result = []
        if system_prompt:
            result.append({"role": "system", "content": system_prompt})
        result.extend([{"role": m.role, "content": m.content} for m in messages])
        return result

    def _get_api_model_name(self) -> str:
        """根据供应商拼出 LiteLLM 格式的模型名"""
        provider = settings.api_provider
        model_map = {
            "openai":    settings.openai_model,
            "anthropic": f"anthropic/{settings.anthropic_model}",
            "qwen":      f"openai/{settings.qwen_model}",  # 通义兼容 OpenAI 格式
            "deepseek":  f"deepseek/{settings.deepseek_model}",
        }
        return model_map.get(provider, settings.openai_model)

    def _get_api_key(self) -> str:
        """根据供应商返回对应 API Key"""
        key_map = {
            "openai":    settings.openai_api_key,
            "anthropic": settings.anthropic_api_key,
            "qwen":      settings.dashscope_api_key,
            "deepseek":  settings.deepseek_api_key,
        }
        return key_map.get(settings.api_provider, "")

    def current_model_name(self) -> str:
        """返回当前使用的模型名称（用于显示）"""
        if settings.ai_mode == AIMode.LOCAL:
            return settings.local_chat_model
        return settings.api_provider + "/" + self._get_api_model_name().split("/")[-1]


# 全局单例，整个项目共用一个实例
llm_router = LLMRouter()