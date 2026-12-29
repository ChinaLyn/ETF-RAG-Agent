"""检索：向量召回 + 关键词召回（chunks_fts）→ RRF 融合 → 回表补正文 → 可选重排。

RRF 只看名次不看分数，天然规避「余弦相似度与 bm25 分数不同量纲」的问题。
关键词一路走 SQLite `chunks_fts`（trigram + LIKE 回退），向量一路走 Milvus；
回表后如果开了 `USE_RERANK`，再按词项覆盖/标题命中做一次轻量重排。

Milvus 里没有正文，所以命中后必须回 SQLite 取 text。回表还有一个副作用：
**软删的文档会在这里被自然过滤掉**（get_chunks 里带 deleted_at is null），
不需要额外清理向量库也能保证删掉的内容不再被引用。
"""
from __future__ import annotations

import re

from app import trace
from app.config import settings
from app.rag.embedder import embed_texts
from app.rag.store import make_store
from app.schema import Hit

_store = None

# access_level 会拼进 Milvus 表达式，只放行合法字面量
_LEVEL_RE = re.compile(r"^[A-Za-z0-9_-]{1,16}$")


def get_store():
    global _store
    if _store is None:
        _store = make_store()
    return _store


def _rrf(lists: list[list[Hit]], k: int = 60) -> list[Hit]:
    """倒数排名融合。"""
    score: dict[str, float] = {}
    keep: dict[str, Hit] = {}
    for lst in lists:
        for rank, hit in enumerate(lst, 1):
            score[hit.chunk_id] = score.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            keep.setdefault(hit.chunk_id, hit)
    ordered = sorted(score.items(), key=lambda x: x[1], reverse=True)
    out = []
    for cid, s in ordered:
        h = keep[cid]
        out.append(Hit(h.chunk_id, h.doc_id, h.text, s, h.source, h.title, h.meta))
    return out


def _hydrate(hits: list[Hit]) -> list[Hit]:
    """回表补正文与出处；取不到的行说明文档已删或块已替换，直接丢弃。"""
    missing = [h for h in hits if not h.text]
    if not missing:
        return hits
    try:
        from app.ingest import meta
        rows = meta.get_chunks([h.chunk_id for h in missing])
    except Exception:
        return hits          # 没配元数据库（memory 模式）就用手上这份

    out: list[Hit] = []
    for h in hits:
        if h.text:
            out.append(h)
            continue
        r = rows.get(h.chunk_id)
        if not r:
            continue
        out.append(Hit(
            h.chunk_id, str(r["doc_id"]), r["text"] or "", h.score,
            r.get("doc_type", "") or "", r.get("title", "") or "",
            {"modality": r.get("modality", ""), "page": r.get("page", 0),
             "published_at": r.get("published_at", ""), "url": r.get("url", ""),
             "source_ref": r.get("source_ref", "")},
        ))
    return out


def _retrieve_impl(query: str, top_k: int | None = None, use_rerank: bool | None = None,
                   access_levels: list[str] | None = None) -> list[Hit]:
    st = get_store()
    k = top_k or settings.final_k
    recall_k = settings.recall_k
    expr = ""
    if access_levels:
        # 值直接拼进 Milvus expr，必须先白名单校验，否则引号能改写过滤语义
        safe = [a for a in access_levels if _LEVEL_RE.match(a or "")]
        if not safe:
            return []
        allowed = ", ".join(f'"{a}"' for a in safe)
        expr = f"access_level in [{allowed}]"
    vec = embed_texts([query])[0]
    lists = [st.search(vec, top_k=recall_k, expr=expr)]
    kw = st.keyword_search(query, top_k=recall_k, access_levels=access_levels)
    if kw:
        lists.append(kw)
    fused = _rrf(lists, k=settings.rrf_k)
    # 多取一些再回表，否则被删文档占掉名额后 final_k 会不足
    hydrated = _hydrate(fused[:k * 3])
    use_rr = settings.use_rerank if use_rerank is None else use_rerank
    if use_rr:
        try:
            from app.rag.rerank import rerank as _rerank
            hydrated = _rerank(query, hydrated, k)
        except Exception:
            pass                  # 重排只是锦上添花，失败不能拖垮检索
    return hydrated[:k]


def retrieve(query: str, top_k: int | None = None, use_rerank: bool | None = None,
             access_levels: list[str] | None = None) -> list[Hit]:
    """包一层 span：检索耗时/hit 数/是否重排进 trace（Day 26）。"""
    with trace.span("retrieval", kind="retrieval", query=query[:100],
                    top_k=top_k or settings.final_k,
                    recall_k=settings.recall_k) as h:
        hits = _retrieve_impl(query, top_k, use_rerank, access_levels)
        h.set(hits=len(hits),
              rerank=settings.use_rerank if use_rerank is None else use_rerank)
        return hits