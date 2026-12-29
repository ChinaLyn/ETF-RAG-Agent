"""入库编排：一个文档从「拿到正文」到「可被检索」的全过程。

写序是硬约束（数据库设计.md R2）：

    SQLite: documents → chunks(indexed_at=NULL)
    Milvus : upsert 向量
    SQLite: chunks.indexed_at=now + embed_model/embed_dim

任何一步失败都会留下 `indexed_at IS NULL` 的块，补偿扫描（worker 定时跑
`compensate()`）能把它们补完 —— 所以「写一半崩了」不会变成永久不可见的脏数据。

上传入库、实时采集入库、批量迁移都走这里同一个入口，**不存在两套写法**，
也就不会出现「迁移的能搜到、上传的搜不到」这类偏差。
"""
from __future__ import annotations

from app.config import settings
from app.ingest import meta
from app.rag.chunker import rough_tokens, split_document
from app.rag.embedder import embed_texts
from app.rag.retriever import get_store
from app.schema import Chunk, Document

# 一次 embed + upsert 的块数。百炼单批 embedding 上限 10 条，embedder 内部已分批；
# 这里控制的是「一次写进 Milvus 的量」，太大会让单次失败重试代价过高。
BATCH = 64


def _to_chunk(row: dict, doc: dict) -> Chunk:
    """从 chunks 表的一行还原成 Chunk（重建索引用）。"""
    return Chunk(
        seq=int(row["seq"]), text=row["text"], doc_key=doc["doc_key"],
        doc_id=str(doc["id"]), heading=row.get("heading") or "",
        title=row.get("title") or doc.get("title") or "",
        modality=row.get("modality") or "text", extractor=row.get("extractor") or "",
        page=int(row.get("page") or 0), parent_id=row.get("parent_id") or "",
        access_level=row.get("access_level") or "public",
        meta={"doc_type": doc.get("doc_type") or "", "published_at": doc.get("published_at") or ""},
    )


def _chunk_rows(doc_id: int, chunks: list[Chunk]) -> list[dict]:
    return [{
        "id": c.chunk_id, "doc_id": doc_id, "seq": c.seq, "text": c.text,
        "heading": c.heading, "title": c.title, "modality": c.modality,
        "extractor": c.extractor, "parent_id": c.parent_id or None,
        "access_level": c.access_level, "page": c.page,
        "char_len": len(c.text), "token_count": rough_tokens(c.text),
        # 这两列由 mark_indexed 回填，写在这里会掩盖「其实还没进 Milvus」
        "embed_model": "", "embed_dim": 0,
        "chunk_params": f"max_tokens={settings.chunk_max_tokens},overlap={settings.chunk_overlap}",
    } for c in chunks]


def _index_chunks(chunks: list[Chunk]) -> int:
    """分批 embed → upsert → 回填 indexed_at。每批独立提交，进度不会丢。"""
    if not chunks:
        return 0
    store = get_store()
    done = 0
    for i in range(0, len(chunks), BATCH):
        part = chunks[i:i + BATCH]
        vecs = embed_texts([c.text for c in part])
        done += store.upsert(part, vecs)
        meta.mark_indexed([c.chunk_id for c in part],
                          settings.embed_model, settings.embed_dim)
    return done


def _purge_stale(old_ids: list[str], keep: set[str]) -> int:
    """删掉内容已更新掉的旧向量。失败也不报错：孤儿向量回表时会被丢掉。"""
    stale = [i for i in old_ids if i not in keep]
    if not stale:
        return 0
    try:
        return get_store().delete_by_ids(stale)
    except Exception:
        return 0


def ingest_document(doc: Document, *, origin: str = "", source_ref: str = "",
                    storage_path: str = "", mime: str = "", size_bytes: int = 0,
                    pages: int = 0, doc_key: str | None = None) -> dict:
    """上传 / 采集 / 迁移的统一入口。幂等：同内容重复调用不会产生重复向量。"""
    key = doc_key or doc.doc_key
    chash = meta.content_hash(doc.text)
    doc_type = doc.doc_type or doc.source
    # 上传层已判定抽取器（vlm / pypdf / plain）；没给才按 media 推默认，不能覆盖结果
    extractor = doc.extractor or (
        "pypdf" if (doc.media or "").lower() == "pdf" else "plain")
    base = dict(doc_key=key, origin=origin or doc.source, doc_type=doc_type,
                plane="text", media=doc.media, source_ref=source_ref, title=doc.title,
                url=doc.url, published_at=doc.published_at, content_hash=chash,
                storage_path=storage_path, mime=mime, size_bytes=size_bytes, pages=pages,
                access_level=doc.access_level, modality="text", extractor=extractor)

    row = meta.find_by_key(key)
    # duplicate 也要跳过：否则重复采集会把已判定「转载」的文档重新向量化，R5 白做
    if row and row["content_hash"] == chash and row["status"] in ("indexed", "duplicate"):
        return {"doc_id": row["id"], "chunks": 0, "vectors": 0,
                "status": row["status"], "skipped": "unchanged"}

    if row is None:
        dup = meta.find_by_hash(chash)
        if dup and dup["doc_key"] != key:
            # R5：同一篇正文换个来源又出现。留台账（保住出处）但不重复向量化。
            doc_id = meta.create_document(**{**base, "status": "duplicate",
                                             "source_ref": source_ref or f"dup_of:{dup['id']}"})
            return {"doc_id": doc_id, "chunks": 0, "vectors": 0,
                    "status": "duplicate", "duplicate_of": dup["id"]}
        doc_id = meta.create_document(**{**base, "status": "pending"})
    else:
        doc_id = int(row["id"])
        meta.update_document(doc_id, **{k: v for k, v in base.items() if k != "doc_key"})

    meta.set_document_status(doc_id, "extracted")

    # 旧块先记下来，等新向量写成功后再删「内容确已消失」的那些。
    # 反过来先删有致命窗口：embedding 失败时旧块还在 SQLite（indexed_at 非空），
    # 向量却已删掉，补偿扫描也只认 indexed_at is null —— 整篇会从检索里静默消失。
    old_ids = meta.chunk_ids_of_doc(doc_id)

    chunks = split_document(doc, settings.chunk_max_tokens, settings.chunk_overlap,
                            settings.chunk_min_chars, modality="text",
                            extractor=extractor)
    for c in chunks:
        c.doc_id = str(doc_id)
        c.access_level = doc.access_level
        c.meta["doc_type"] = doc_type
        c.meta["published_at"] = doc.published_at

    ids = meta.replace_chunks(doc_id, _chunk_rows(doc_id, chunks))
    if not ids:
        meta.set_document_status(doc_id, "empty", error="正文切不出块")
        return {"doc_id": doc_id, "chunks": 0, "vectors": 0, "status": "empty"}
    meta.set_document_status(doc_id, "chunked")

    try:
        n = _index_chunks(chunks)
    except Exception as e:
        # 新块 indexed_at 为空，补偿扫描会接手；旧向量此时还没删，检索不受影响
        meta.set_document_status(doc_id, "failed", error=f"{type(e).__name__}: {e}")
        raise
    _purge_stale(old_ids, set(ids))
    meta.set_document_status(doc_id, "indexed", retry=0)
    return {"doc_id": doc_id, "chunks": len(ids), "vectors": n, "status": "indexed"}


def reindex_document(doc_id: int) -> dict:
    """不重新解析原文，直接用 chunks.text 重新向量化 —— 换 embedding 模型时最常用。"""
    doc = meta.find_document(doc_id)
    if not doc:
        raise ValueError(f"文档不存在或已删除：{doc_id}")
    rows = meta.chunks_of_doc(doc_id)
    if not rows:
        return {"doc_id": doc_id, "chunks": 0, "vectors": 0,
                "status": doc["status"], "note": "还没有块，先跑 extract"}
    chunks = [_to_chunk(r, doc) for r in rows]
    # 不预先删向量：chunk_id 不变，upsert 本来就是覆盖；先删会让中途失败变成「无向量」
    n = _index_chunks(chunks)
    meta.set_document_status(doc_id, "indexed")
    return {"doc_id": doc_id, "chunks": len(chunks), "vectors": n, "status": "indexed"}


def purge_document(doc_id: int) -> dict:
    """R3：先删向量，再软删台账。向量删失败就停在 delete_failed 上，不装作成功。"""
    ids = meta.chunk_ids_of_doc(doc_id)
    try:
        deleted = get_store().delete_by_ids(ids) if ids else 0
    except Exception as e:
        meta.set_document_status(doc_id, "delete_failed", error=f"{type(e).__name__}: {e}")
        raise
    meta.soft_delete_document(doc_id)
    return {"doc_id": doc_id, "chunks": len(ids), "vectors_deleted": deleted}


def compensate(limit: int = 500) -> dict:
    """补写：SQLite 有块但 Milvus 里没有的，全部重推一遍（幂等）。"""
    rows = meta.pending_chunks(limit)
    if not rows:
        return {"scanned": 0, "vectors": 0, "docs_fixed": 0}

    docs: dict[int, dict | None] = {}
    chunks: list[Chunk] = []
    for r in rows:
        did = int(r["doc_id"])
        if did not in docs:
            docs[did] = meta.find_document(did)
        doc = docs[did]
        if not doc:            # 文档已软删，块留着也不该再进索引
            continue
        chunks.append(_to_chunk(r, doc))

    vectors = _index_chunks(chunks)
    fixed = 0
    for did, doc in docs.items():
        if doc and meta.pending_count_of_doc(did) == 0:
            meta.set_document_status(did, "indexed")
            fixed += 1
    return {"scanned": len(rows), "vectors": vectors, "docs_fixed": fixed}