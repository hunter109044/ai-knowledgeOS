# ============================================================
# routers/knowledge_bases.py — 知识库管理接口
# ============================================================

from fastapi import APIRouter, HTTPException
from models.schemas import KBCreate, KBOut

router = APIRouter(prefix="/api/knowledge-bases", tags=["知识库管理"])

# 临时内存数据（TODO: 替换为数据库操作）
_kb_store = [
    {"id": 1, "name": "产品文档", "desc": "产品相关文档", "color": "green", "doc_count": 4},
    {"id": 2, "name": "技术规范", "desc": "技术文档", "color": "blue",  "doc_count": 2},
    {"id": 3, "name": "HR 手册",  "desc": "人事相关",   "color": "amber","doc_count": 1},
    {"id": 4, "name": "市场资料", "desc": "营销文档",   "color": "purple","doc_count": 3},
]
_next_id = 5


# ============================================================
# 获取知识库列表
#
# 前端对接（init() 函数里调用，渲染侧边栏知识库列表）：
# const resp = await fetch('/api/knowledge-bases');
# const data = await resp.json();
# renderKbList(data.data);
# ============================================================

@router.get("")
async def list_kbs():
    """获取所有知识库"""
    return {"code": 0, "data": _kb_store}


# ============================================================
# 创建知识库
#
# 前端对接（点击"新建知识库"按钮）：
# const resp = await fetch('/api/knowledge-bases', {
#   method: 'POST',
#   headers: { 'Content-Type': 'application/json' },
#   body: JSON.stringify({ name: '新知识库', desc: '', color: 'blue' })
# });
# ============================================================

@router.post("")
async def create_kb(body: KBCreate):
    """创建新知识库"""
    global _next_id
    new_kb = {
        "id":        _next_id,
        "name":      body.name,
        "desc":      body.desc,
        "color":     body.color,
        "doc_count": 0,
    }
    _kb_store.append(new_kb)
    _next_id += 1
    return {"code": 0, "data": new_kb}


@router.delete("/{kb_id}")
async def delete_kb(kb_id: int):
    """删除知识库（同时清除所有向量数据）"""
    global _kb_store
    _kb_store = [kb for kb in _kb_store if kb["id"] != kb_id]
    # TODO: rag_service.delete_kb_collection(kb_id)
    return {"code": 0, "msg": "删除成功"}