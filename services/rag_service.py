# ============================================================
# services/rag_service.py — RAG 检索服务
#
# RAG = Retrieval Augmented Generation（检索增强生成）
# 流程：用户问题 → 向量化 → 检索相关段落 → 拼接 Prompt → LLM 回答
#
# 这个文件负责"检索"这一步：
# 把用户的问题转成向量，在知识库里找最相关的文档片段
# ============================================================

from typing import List, Optional
from loguru import logger

from config import settings
from models.schemas import SourceChunk
from services.llm_router import llm_router


class RAGService:
    """
    RAG 检索服务。
    负责：
    1. 把用户问题转成向量（调用 llm_router.embed）
    2. 在 Chroma 向量库里检索最相似的片段
    3. 把检索结果拼成 Prompt 的 context 部分
    """

    def __init__(self):
        self._chroma_client = None   # 懒加载，第一次用到时才连接

    def _get_client(self):
        """获取 Chroma 客户端（单例懒加载）"""
        if self._chroma_client is None:
            import chromadb
            self._chroma_client = chromadb.PersistentClient(
                path=settings.chroma_path
            )
        return self._chroma_client

    def _get_collection(self, kb_id: int):
        """
        获取知识库对应的 Chroma 集合（Collection）。
        每个知识库对应一个独立的 Collection。
        集合名格式：kb_1, kb_2, kb_3 ...
        """
        client = self._get_client()
        collection_name = f"{settings.chroma_collection_prefix}{kb_id}"
        return client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},  # 使用余弦相似度
        )

    # ----------------------------------------------------------
    # 检索：核心方法
    # ----------------------------------------------------------
    async def retrieve(
        self,
        query: str,
        kb_id: int,
        top_k: Optional[int] = None,
    ) -> List[SourceChunk]:
        """
        检索与问题最相关的文档片段。

        参数：
            query : 用户的问题
            kb_id : 要检索哪个知识库
            top_k : 返回几条，默认用 settings.top_k

        返回：List[SourceChunk]，每条包含文档名、内容摘要、相关性分数
        """
        k = top_k or settings.top_k

        try:
            # Step 1: 把问题转成向量
            query_vector = await llm_router.embed(query)

            # Step 2: 在向量库里找最相似的片段
            collection = self._get_collection(kb_id)
            results = collection.query(
                query_embeddings=[query_vector],
                n_results=min(k, collection.count() or 1),
                include=["documents", "metadatas", "distances"],
            )

            # Step 3: 整理结果
            chunks: List[SourceChunk] = []
            if results["documents"] and results["documents"][0]:
                for doc, meta, dist in zip(
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0],
                ):
                    # Chroma 的 distance 越小越相似，转成 score（越大越相似）
                    score = 1.0 - dist
                    chunks.append(SourceChunk(
                        doc_name=meta.get("doc_name", "未知文档"),
                        content=doc[:300],   # 只返回前 300 字做预览
                        score=round(score, 4),
                    ))

            logger.info(f"检索 kb={kb_id} 找到 {len(chunks)} 条相关片段")
            return chunks

        except Exception as e:
            logger.error(f"RAG 检索失败: {e}")
            return []

    # ----------------------------------------------------------
    # 构建 System Prompt（把检索结果注入给 LLM）
    # ----------------------------------------------------------
    def build_system_prompt(
        self,
        chunks: List[SourceChunk],
        base_prompt: str = "",
    ) -> str:
        """
        把检索到的片段拼成 system prompt，注入给 LLM。
        这是 RAG 的关键步骤：让 LLM 基于检索内容回答，而不是瞎编。

        参数：
            chunks      : retrieve() 返回的片段列表
            base_prompt : 可以追加自定义指令
        """
        if not chunks:
            # 没有检索到内容时，让 LLM 说明情况
            return (
                "你是一个智能助手。"
                "注意：当前知识库中未找到相关内容，请根据通用知识回答，"
                "并告知用户该信息可能不在知识库中。"
            )

        # 拼接所有检索片段
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(
                f"[来源 {i}：{chunk.doc_name}]\n{chunk.content}"
            )
        context = "\n\n".join(context_parts)

        prompt = f"""你是一个企业级智能知识库助手，请严格基于以下知识库内容回答用户问题。

【知识库检索内容】
{context}

【回答要求】
1. 只基于上述内容回答，不要编造知识库中没有的内容
2. 如果知识库内容不足以完整回答，请说明"知识库中关于这部分内容有限"
3. 回答要清晰、有条理，可以适当使用 Markdown 格式
4. 结尾注明主要参考来源的文档名称"""

        if base_prompt:
            prompt += f"\n\n【额外指令】\n{base_prompt}"

        return prompt

    # ----------------------------------------------------------
    # 存储：把文档切片写入向量库
    # ----------------------------------------------------------
    async def add_chunks(
        self,
        kb_id: int,
        doc_id: int,
        doc_name: str,
        chunks: List[str],
    ) -> int:
        """
        把文档切片向量化后存入 Chroma。
        由 doc_processor.py 在文档处理完后调用。

        参数：
            kb_id    : 知识库 ID
            doc_id   : 文档 ID（用于后续删除时清理）
            doc_name : 文档名称（检索结果里显示）
            chunks   : 切片文本列表

        返回：成功存入的切片数量
        """
        if not chunks:
            return 0

        collection = self._get_collection(kb_id)
        ids, embeddings, documents, metadatas = [], [], [], []

        for i, text in enumerate(chunks):
            try:
                vec = await llm_router.embed(text)
                ids.append(f"doc{doc_id}_chunk{i}")
                embeddings.append(vec)
                documents.append(text)
                metadatas.append({
                    "doc_id":   doc_id,
                    "doc_name": doc_name,
                    "chunk_idx": i,
                })
            except Exception as e:
                logger.warning(f"切片 {i} 向量化失败，跳过: {e}")

        if ids:
            collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )

        logger.info(f"向量化完成：kb={kb_id} doc={doc_id} 共 {len(ids)} 个切片")
        return len(ids)

    # ----------------------------------------------------------
    # 删除：清除某文档的所有向量
    # ----------------------------------------------------------
    def delete_doc_chunks(self, kb_id: int, doc_id: int):
        """删除某文档的所有向量（文档删除时调用）"""
        try:
            collection = self._get_collection(kb_id)
            collection.delete(where={"doc_id": doc_id})
            logger.info(f"已删除 kb={kb_id} doc={doc_id} 的向量")
        except Exception as e:
            logger.error(f"删除向量失败: {e}")


# 全局单例
rag_service = RAGService()