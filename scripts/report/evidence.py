"""证据检索：从 RAG 语料里取可回溯的研报/新闻片段，供报告引用。

优先走 app.rag.retriever（Milvus + 回表），失败时退化为 meta.db 的 SQL LIKE，
保证离线或向量库未起时报告仍能生成，只是引用质量下降（会在 evidence.json 标注）。
"""
from __future__ import annotations

import re
import sqlite3
from datetime import date

from app.config import settings

MAX_PER_QUERY = 5
SNIPPET = 360


def _trim(text: str, title: str = "") -> str:
    text = " ".join((text or "").split())
    title = " ".join((title or "").split())
    # 新闻正文常把标题重复一遍（【标题】标题……），展示前去掉，避免引用像复读机
    for pat in (f"【{title}】", title):
        while title and text.startswith(pat):
            text = text[len(pat):].lstrip(" ：:，,")
    text = re.sub(r"^【[^】]{2,80}】\s*", "", text)
    return text[:SNIPPET] + ("…" if len(text) > SNIPPET else "")


def _via_retriever(queries: list[str]) -> list[dict]:
    from app.rag.retriever import retrieve

    out: list[dict] = []
    seen: set[str] = set()
    for q in queries:
        for h in retrieve(q, top_k=MAX_PER_QUERY):
            if h.chunk_id in seen:
                continue
            seen.add(h.chunk_id)
            out.append({
                "chunk_id": h.chunk_id, "doc_id": h.doc_id, "query": q,
                "doc_type": h.source, "title": (h.title or "").strip(),
                "published_at": h.meta.get("published_at", ""),
                "page": h.meta.get("page", 0), "url": h.meta.get("url", ""),
                "text": _trim(h.text, h.title),
            })
    return out


def _via_sql(queries: list[str], limit: int = 16) -> list[dict]:
    words = []
    for q in queries:
        words.extend([w for w in q.replace("，", " ").split() if len(w) >= 2])
    words = list(dict.fromkeys(words))[:6]
    if not words:
        return []
    like = " or ".join(["c.text like ?"] * len(words))
    try:
        conn = sqlite3.connect(f"file:{settings.meta_db}?mode=ro", uri=True)
        conn.execute("pragma query_only = 1")
        rows = conn.execute(f"""
            select c.id, c.doc_id, c.text, c.page, d.title, d.doc_type,
                   d.published_at, d.url
            from chunks c join documents d on d.id = c.doc_id
            where d.deleted_at is null and ({like})
            order by d.published_at desc limit ?
        """, [*[f"%{w}%" for w in words], limit]).fetchall()
        conn.close()
    except Exception:
        return []
    return [{
        "chunk_id": r[0], "doc_id": r[1], "query": "sql-fallback",
        "doc_type": r[5] or "", "title": (r[4] or "").strip(), "published_at": r[6] or "",
        "page": r[3] or 0, "url": r[7] or "", "text": _trim(r[2], r[4]),
    } for r in rows]


def collect(topic: str, name: str, code: str, chain_keywords: list[str]) -> dict:
    chain = chain_keywords[0] if chain_keywords else "光模块"
    queries = [
        topic,
        f"{chain} 1.6T 订单 AI算力 需求",
        f"{name} {code} 规模 持仓 跟踪指数",
    ]
    errors = []
    items: list[dict] = []
    try:
        items = _via_retriever(queries)
    except Exception as e:
        errors.append(f"retriever: {type(e).__name__}: {e}")
    backend = "milvus"
    if len(items) < 5:
        items = _via_sql(queries) or items
        backend = "sql-fallback" if items else "none"
    for i, it in enumerate(items, 1):
        it["ref"] = i
    return {
        "backend": backend, "errors": errors, "queries": queries,
        "asof": date.today().isoformat(), "items": items,
    }
