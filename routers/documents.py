# ============================================================
# routers/documents.py — 文档管理接口
#
# 前端对应：上传文档页 / 知识库管理页
# ============================================================

import os
import uuid
import aiofiles
from pathlib import Path
from typing import List

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks
from loguru import logger

from config import settings
from models.schemas import DocOut, UploadResp, TaskStatusOut

router = APIRouter(prefix="/api/documents", tags=["文档管理"])

# 简单的任务状态缓存（生产环境用 Redis 存）
_task_cache: dict = {}


# ============================================================
# 上传文档
#
# 前端对接（在 processFiles 函数里）：
#
# async function uploadFiles(files, kbId) {
#   const fd = new FormData();
#   files.forEach(f => fd.append('files', f));
#   fd.append('kb_id', kbId);
#
#   const resp = await fetch('/api/documents/upload', {
#     method: 'POST',
#     body: fd   // 注意：不要设 Content-Type，让浏览器自动加 boundary
#   });
#   const data = await resp.json();
#   const taskId = data.data.task_id;
#
#   // 拿到 task_id 后，轮询进度
#   pollTask(taskId);
# }
# ============================================================

@router.post("/upload", response_model=dict)
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(..., description="上传的文件列表"),
    kb_id: int = Form(..., description="目标知识库 ID"),
):
    """
    上传文档到指定知识库。
    文件会先保存到磁盘，然后在后台异步处理（解析→切片→向量化）。
    """
    # 校验文件数量
    if len(files) > 20:
        raise HTTPException(400, "单次最多上传 20 个文件")

    saved_files = []
    for file in files:
        # 校验文件类型
        ext = Path(file.filename).suffix.lower()
        if ext not in {".pdf", ".docx", ".txt", ".md", ".html"}:
            raise HTTPException(400, f"不支持的文件格式：{ext}")

        # 校验文件大小
        file_bytes = await file.read()
        size_mb = len(file_bytes) / 1024 / 1024
        if size_mb > settings.max_upload_size_mb:
            raise HTTPException(400, f"{file.filename} 超过 {settings.max_upload_size_mb}MB 限制")

        # 保存到磁盘（目录：uploads/{kb_id}/）
        save_dir = Path(settings.upload_dir) / str(kb_id)
        save_dir.mkdir(parents=True, exist_ok=True)
        # 用 uuid 避免文件名冲突
        save_path = save_dir / f"{uuid.uuid4()}{ext}"

        async with aiofiles.open(save_path, "wb") as f:
            await f.write(file_bytes)

        saved_files.append({
            "original_name": file.filename,
            "save_path":     str(save_path),
            "size":          len(file_bytes),
            "ext":           ext,
        })

    # 生成任务 ID
    task_id = str(uuid.uuid4())

    # 在后台异步处理（不阻塞当前请求）
    # TODO: 生产环境改用 Celery，这里用 BackgroundTasks 演示
    background_tasks.add_task(
        _process_documents_task,
        task_id=task_id,
        kb_id=kb_id,
        files=saved_files,
    )

    return {
        "code": 0,
        "data": UploadResp(
            task_id=task_id,
            file_count=len(saved_files),
        )
    }


async def _process_documents_task(task_id: str, kb_id: int, files: list):
    """
    后台异步文档处理任务。
    流程：读取文件 → 解析文本 → 切片 → 向量化 → 存入 Chroma
    """
    from services.rag_service import rag_service

    total = len(files)
    _task_cache[task_id] = {"status": "started", "progress": 0, "msg": "开始处理"}

    for i, file_info in enumerate(files):
        try:
            _task_cache[task_id]["msg"] = f"正在处理 {file_info['original_name']}"

            # Step 1: 解析文本
            text = _parse_file(file_info["save_path"], file_info["ext"])

            # Step 2: 切片
            chunks = _split_text(text)

            # Step 3: 向量化并存入 Chroma
            # 这里用 doc_id 先占位，真实场景从数据库获取
            doc_id = hash(file_info["save_path"]) % 999999
            await rag_service.add_chunks(
                kb_id=kb_id,
                doc_id=doc_id,
                doc_name=file_info["original_name"],
                chunks=chunks,
            )

            # 更新进度
            progress = int((i + 1) / total * 100)
            _task_cache[task_id]["progress"] = progress

        except Exception as e:
            logger.error(f"处理文件失败 {file_info['original_name']}: {e}")
            _task_cache[task_id]["msg"] = f"处理失败：{str(e)}"

    _task_cache[task_id] = {"status": "success", "progress": 100, "msg": "全部处理完成"}
    logger.info(f"任务 {task_id} 完成")


def _parse_file(path: str, ext: str) -> str:
    """
    解析文件，提取纯文本内容。
    ★ 扩展点：添加更多格式支持（Excel、PPT 等）
    """
    if ext == ".pdf":
        import PyPDF2
        text = ""
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += page.extract_text() or ""
        return text

    elif ext == ".docx":
        from docx import Document
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    elif ext in {".txt", ".md"}:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    elif ext == ".html":
        from bs4 import BeautifulSoup
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            soup = BeautifulSoup(f, "html.parser")
            return soup.get_text(separator="\n")

    return ""


def _split_text(text: str) -> List[str]:
    """
    按固定大小切片。
    ★ 进阶：用 langchain 的 RecursiveCharacterTextSplitter 效果更好
    """
    size    = settings.chunk_size
    overlap = settings.chunk_overlap
    chunks  = []
    start   = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap  # 重叠，保持上下文连贯
    return chunks


# ============================================================
# 查询任务进度
#
# 前端对接（上传后每 2 秒轮询一次）：
#
# function pollTask(taskId) {
#   const timer = setInterval(async () => {
#     const resp = await fetch(`/api/documents/tasks/${taskId}`);
#     const data = await resp.json();
#     updateProgress(data.data.progress);
#     if (data.data.status === 'success' || data.data.status === 'failure') {
#       clearInterval(timer);
#       refreshFileList();   // 刷新文件列表
#     }
#   }, 2000);
# }
# ============================================================

@router.get("/tasks/{task_id}", response_model=dict)
async def get_task_status(task_id: str):
    """查询文档处理任务的进度"""
    task = _task_cache.get(task_id)
    if not task:
        raise HTTPException(404, "任务不存在")
    return {"code": 0, "data": TaskStatusOut(task_id=task_id, **task)}


# ============================================================
# 获取知识库的文档列表
#
# 前端对接：
# const resp = await fetch(`/api/documents?kb_id=${kbId}`);
# const data = await resp.json();
# renderFiles(data.data);   // 渲染文件列表
# ============================================================

@router.get("", response_model=dict)
async def list_documents(kb_id: int):
    """
    获取指定知识库的所有文档。
    TODO: 从数据库查询，当前返回 mock 数据
    """
    # ★ 替换为真实数据库查询：
    # docs = await db.query(Document).filter(Document.kb_id == kb_id).all()
    mock_docs = [
        {
            "id": 1, "kb_id": kb_id, "name": "产品说明书.pdf",
            "file_type": "pdf", "file_size": 2500000,
            "chunk_count": 142, "status": "ready",
            "created_at": "2025-04-28T10:00:00",
        }
    ]
    return {"code": 0, "data": mock_docs}


# ============================================================
# 删除文档
#
# 前端对接：
# await fetch(`/api/documents/${docId}`, { method: 'DELETE' });
# ============================================================

@router.delete("/{doc_id}", response_model=dict)
async def delete_document(doc_id: int, kb_id: int):
    """删除文档，同时清除向量库中的数据"""
    from services.rag_service import rag_service
    # 1. 从数据库删除记录（TODO）
    # 2. 清除向量
    rag_service.delete_doc_chunks(kb_id=kb_id, doc_id=doc_id)
    return {"code": 0, "msg": "删除成功"}