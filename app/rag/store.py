"""存储抽象：memory（默认，零依赖）与 milvus（生产）。

两个实现对外提供同一套方法，上层不关心底层是哪个实现。

**Milvus 不存正文**（数据库设计.md 3.15）：只存 id + 向量 + 可过滤标量。
正文留在 SQLite `chunks.text`，检索命中后由 retriever 回表补齐 ——
省一半存储，也避免「正文改了向量库里的副本没跟着改」的经典不一致问题。
"""
from __future__ import annotations

import numpy as np

from app.config import settings
from app.schema import Chunk, Hit

# 可做 expr 过滤的标量字段，建 INVERTED 索引后过滤才走索引而不是全扫
_FILTER_FIELDS = ("doc_type", "modality", "access_level", "published_at")


def _clip(value: str, max_bytes: int) -> str:
    """Milvus 的 max_length 按**字节**算，中文一个字 3 字节，直接截字符会超长报错。"""
    raw = (value or "").encode("utf-8")
    if len(raw) <= max_bytes:
        return value or ""
    return raw[:max_bytes].decode("utf-8", "ignore")


class MemoryStore:
    """进程内实现，仅用于本地跑通流程与单测。"""

    def __init__(self) -> None:
        self._rows: dict[str, dict] = {}

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> int:
        for c, v in zip(chunks, vectors):
            self._rows[c.chunk_id] = {
                "id": c.chunk_id, "doc_id": c.doc_id or c.doc_key, "text": c.text,
                "doc_type": c.meta.get("doc_type", ""), "modality": c.modality,
                "access_level": c.access_level, "page": c.page,
                "published_at": c.meta.get("published_at", ""), "title": c.title,
                "vector": np.asarray(v, dtype=np.float32),
            }
        return len(chunks)

    def search(self, vector: np.ndarray, top_k: int = 10, expr: str | None = None) -> list[Hit]:
        if not self._rows:
            return []
        q = np.asarray(vector, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        scored = []
        for r in self._rows.values():
            if expr and not _match(r, expr):
                continue
            v = r["vector"] / max(float(np.linalg.norm(r["vector"])), 1e-8)
            scored.append((float(np.dot(q, v)), r))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [Hit(r["id"], r["doc_id"], r["text"], s, r.get("doc_type", ""), r["title"],
                    {"modality": r["modality"], "page": r["page"],
                     "access_level": r["access_level"], "published_at": r["published_at"]})
                for s, r in scored[:top_k]]

    def keyword_search(self, query: str, top_k: int = 10,
                       access_levels: list[str] | None = None) -> list[Hit]:
        out = []
        for r in self._rows.values():
            if query not in r["text"] and query not in (r.get("title") or ""):
                continue
            if access_levels and r.get("access_level") not in access_levels:
                continue
            out.append(Hit(r["id"], r["doc_id"], r["text"], 0.0, r.get("doc_type", ""),
                           r["title"], {"modality": r["modality"], "page": r["page"],
                                        "access_level": r["access_level"],
                                        "published_at": r["published_at"]}))
            if len(out) >= top_k:
                break
        return out

    def delete_by_doc(self, doc_id: str) -> int:
        ids = [k for k, v in self._rows.items() if v["doc_id"] == doc_id]
        for i in ids:
            self._rows.pop(i, None)
        return len(ids)

    def delete_by_ids(self, chunk_ids: list[str]) -> int:
        return sum(1 for i in chunk_ids if self._rows.pop(i, None) is not None)

    def count(self) -> int:
        return len(self._rows)

    def drop_collection(self) -> None:
        self._rows.clear()


def _match(row: dict, expr: str) -> bool:
    """MemoryStore 只支持 `field == 'v'` 的简单等值过滤，够单测用。"""
    for part in expr.split(" and "):
        if "==" not in part:
            continue
        k, v = part.split("==", 1)
        k, v = k.strip(), v.strip().strip("'\"")
        if str(row.get(k, "")) != v:
            return False
    return True


class MilvusStore:
    """Milvus 实现。集合不存在时自动创建（HNSW + 标量 INVERTED 索引）。"""

    def __init__(self) -> None:
        from pymilvus import MilvusClient
        self.client = MilvusClient(uri=settings.milvus_uri)
        self.name = settings.collection
        self._ensure()

    def _ensure(self) -> None:
        from pymilvus import DataType
        if self.client.has_collection(self.name):
            return
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=settings.embed_dim)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=32)
        schema.add_field("doc_type", DataType.VARCHAR, max_length=16)
        schema.add_field("modality", DataType.VARCHAR, max_length=16)
        schema.add_field("title", DataType.VARCHAR, max_length=512)
        schema.add_field("page", DataType.INT64)
        schema.add_field("access_level", DataType.VARCHAR, max_length=16)
        schema.add_field("published_at", DataType.VARCHAR, max_length=20)

        ip = self.client.prepare_index_params()
        ip.add_index(field_name="vector", index_type="HNSW",
                     metric_type="COSINE", params={"M": 16, "efConstruction": 200})
        for f in _FILTER_FIELDS:
            ip.add_index(field_name=f, index_type="INVERTED")
        self.client.create_collection(self.name, schema=schema, index_params=ip)

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> int:
        rows = [{
            "id": c.chunk_id,
            "vector": np.asarray(v, dtype=np.float32).tolist(),
            "doc_id": _clip(c.doc_id or c.doc_key, 32),
            "doc_type": _clip(c.meta.get("doc_type", "") or "", 16),
            "modality": _clip(c.modality, 16),
            "title": _clip(c.title, 512),
            "page": int(c.page or 0),
            "access_level": _clip(c.access_level, 16),
            "published_at": _clip(c.meta.get("published_at", "") or "", 20),
        } for c, v in zip(chunks, vectors)]
        if not rows:
            return 0
        self.client.upsert(self.name, rows)
        return len(rows)

    def search(self, vector: np.ndarray, top_k: int = 10, expr: str | None = None) -> list[Hit]:
        res = self.client.search(
            self.name, data=[np.asarray(vector, dtype=np.float32).tolist()],
            limit=top_k, filter=expr or "",
            output_fields=["doc_id", "doc_type", "title", "modality", "page",
                           "access_level", "published_at"],
        )
        out = []
        for hit in (res[0] if res else []):
            e = hit.get("entity", {})
            out.append(Hit(
                str(hit["id"]), e.get("doc_id", ""), "", float(hit["distance"]),
                e.get("doc_type", ""), e.get("title", ""),
                {"modality": e.get("modality", ""), "page": e.get("page", 0),
                 "access_level": e.get("access_level", ""),
                 "published_at": e.get("published_at", "")},
            ))
        return out

    def keyword_search(self, query: str, top_k: int = 10,
                       access_levels: list[str] | None = None) -> list[Hit]:
        """关键词召回交给 SQLite chunks_fts（trigram + LIKE 回退）。

        Milvus 不做全文检索；走到这里说明「两库分工」：向量在 Milvus，
        关键词在 SQLite，RRF 只融合名次，不管分数不同量纲。
        """
        try:
            from app.ingest import meta
            rows = meta.search_chunks_fts(query, top_k=top_k,
                                          access_levels=access_levels)
        except Exception:
            return []
        return [Hit(
            r["id"], str(r["doc_id"]), r.get("text") or "", float(r.get("score") or 0.0),
            r.get("doc_type") or "", r.get("title") or "",
            {"modality": r.get("modality") or "", "page": r.get("page") or 0,
             "access_level": r.get("access_level") or "",
             "published_at": r.get("published_at") or "",
             "url": r.get("url") or "", "source_ref": r.get("source_ref") or ""},
        ) for r in rows]

    def delete_by_doc(self, doc_id: str) -> int:
        expr = f'doc_id == "{doc_id}"'
        n = self._count(expr)
        self.client.delete(self.name, filter=expr)
        return n

    def delete_by_ids(self, chunk_ids: list[str]) -> int:
        """按主键删。分批是为了避免 expr 过长被服务端拒绝。"""
        total = 0
        for i in range(0, len(chunk_ids), 200):
            batch = chunk_ids[i:i + 200]
            expr = "id in [" + ", ".join(f'"{c}"' for c in batch) + "]"
            total += self._count(expr)
            self.client.delete(self.name, filter=expr)
        return total

    def _count(self, expr: str) -> int:
        try:
            r = self.client.query(self.name, filter=expr or "",
                                  output_fields=["count(*)"])
            return int(r[0]["count(*)"] if r else 0)
        except Exception:
            return 0

    def count(self) -> int:
        try:
            return int(self.client.query(self.name, output_fields=["count(*)"])[0]["count(*)"])
        except Exception:
            return -1

    def drop_collection(self) -> None:
        """删掉集合再按当前配置重建。

        换 embedding 模型（维度或语义空间变了）后必须调一次：
        旧向量和新向量不在同一个空间，混在一起检索会出错。
        """
        if self.client.has_collection(self.name):
            self.client.drop_collection(self.name)
        self._ensure()


def make_store():
    if settings.store == "milvus":
        try:
            return MilvusStore()
        except Exception as e:  # 连不上就降级，保证服务能起
            print(f"[store] milvus 不可用，降级为 memory：{e}", flush=True)
            return MemoryStore()
    return MemoryStore()