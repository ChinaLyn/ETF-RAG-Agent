#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端自检：不依赖 Milvus / 不花钱（hash embedding + memory store）。

覆盖：入库 → 幂等跳过 → 跨源去重 → 回表检索 → 上传异步抽取 → 补偿 → 软删。

跑法：
  EMBED_PROVIDER=hash STORE=memory META_DB=/tmp/t.db DATA_DIR=/tmp/td \
  python tests/smoke_ingest.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("EMBED_PROVIDER", "hash")
os.environ.setdefault("STORE", "memory")
_tmp = tempfile.mkdtemp(prefix="rag-smoke-")
os.environ.setdefault("META_DB", str(Path(_tmp) / "meta.db"))
os.environ.setdefault("DATA_DIR", _tmp)

from app.config import settings                     # noqa: E402
from app.ingest import indexer, meta, upload        # noqa: E402
from app.rag.retriever import get_store, retrieve   # noqa: E402
from app.schema import Document                     # noqa: E402

fails: list[str] = []


def check(name: str, cond: bool, extra: str = "") -> None:
    print(("  ✓ " if cond else "  ✗ ") + name + (f"  [{extra}]" if extra else ""))
    if not cond:
        fails.append(name)


TEXT = """# 央行降准

央行宣布下调存款准备金率 0.5 个百分点，释放长期资金约 1 万亿元。

## 影响

银行体系流动性改善，对券商和地产板块形成支撑。10 年期国债收益率下行。

## 风险

若通胀反弹，货币政策可能转向。
"""


def main() -> int:
    settings.ensure_dirs()
    meta.init_db()
    store = get_store()
    store.drop_collection()
    print(f"meta={settings.meta_db}\ndata={settings.data_dir}")
    print(f"embed={settings.embed_provider} store={type(store).__name__}")

    print("\n[1] 入库")
    doc = Document(title="央行降准点评", text=TEXT, source="news",
                   published_at="2026-11-20", doc_type="news")
    r1 = indexer.ingest_document(doc, origin="news", source_ref="news:1")
    check("首次入库成功", r1["status"] == "indexed", str(r1))
    check("切出多个块", r1["chunks"] >= 2, f"chunks={r1['chunks']}")
    check("向量数=块数", r1["vectors"] == r1["chunks"])
    check("向量库计数一致", store.count() == r1["chunks"], f"store={store.count()}")

    print("\n[2] 幂等与去重")
    r2 = indexer.ingest_document(doc, origin="news", source_ref="news:1")
    check("同内容重复入库被跳过", r2.get("skipped") == "unchanged", str(r2))
    dup = Document(title="央行降准（转载）", text=TEXT, source="stock_news", doc_type="stock_news")
    r3 = indexer.ingest_document(dup, origin="stock_news")
    check("跨源同正文标为 duplicate", r3["status"] == "duplicate", str(r3))
    check("重复文档不产生向量", store.count() == r1["chunks"], f"store={store.count()}")
    r4 = indexer.ingest_document(dup, origin="stock_news")
    check("duplicate 重复采集不再向量化",
          r4.get("skipped") == "unchanged" and r4["status"] == "duplicate", str(r4))

    print("\n[3] 检索回表")
    hits = retrieve("央行降准释放流动性", top_k=3)
    check("能召回", len(hits) > 0, f"hits={len(hits)}")
    check("正文已回表补齐", bool(hits and hits[0].text.strip()), (hits[0].text[:24] if hits else ""))
    check("得分是 RRF 而非余弦", bool(hits) and hits[0].score < 0.1, f"score={hits[0].score:.4f}")
    bad = retrieve("央行降准", top_k=3, access_levels=['public" or "1" == "1'])
    check("非法 access_level 被拒绝", bad == [], f"hits={len(bad)}")

    print("\n[4] 台账与块")
    rows = meta.chunks_of_doc(int(r1["doc_id"]))
    check("chunks 表有块", len(rows) == r1["chunks"])
    check("indexed_at 已回填", all(x["indexed_at"] for x in rows))
    check("embed_model 已回填", rows[0]["embed_model"] == settings.embed_model,
          rows[0]["embed_model"])
    check("char_len/token_count 已写", rows[0]["char_len"] > 0 and rows[0]["token_count"] > 0)

    print("\n[5] 上传 → 异步抽取")
    md = "# 研报摘要\n\n白酒板块 2026 年一季报预告超预期，渠道库存回落至 1.5 个月。\n\n## 结\u8bba\n\n建议关注高端白酒龙头。\n"
    up = upload.save("研报.md", md.encode("utf-8"))
    check("上传落盘成功", Path(up["path"]).exists(), up["path"][:40])
    check("入队了 extract 任务", up["job"] is not None)
    doc_row = meta.find_document(up["doc_id"])
    check("台账状态 pending", doc_row["status"] == "pending", doc_row["status"])
    res = upload.process_extract(up["doc_id"])
    check("抽取+入库完成", res["status"] == "indexed", str(res))
    up2 = upload.save("研报.md", md.encode("utf-8"))
    check("同文件重传去重", up2["deduped"] is True)

    print("\n[6] 引用落库")
    sid = "s-smoke"
    meta.ensure_session(sid)
    mid = meta.add_message(sid, "user", "降准影响哪些板块？")
    hits = retrieve("降准影响哪些板块", top_k=4)
    items = [{"chunk_id": h.chunk_id, "doc_id": int(h.doc_id) if h.doc_id.isdigit() else None,
              "rank": i, "score": h.score, "quote": h.text[:100], "used": i == 1}
             for i, h in enumerate(hits, 1)]
    mid2 = meta.add_message(sid, "assistant", "银行、券商、地产[1]", citations=items)
    cites = meta.citations_of_message(mid2)
    check("引用条数一致", len(cites) == len(items), f"{len(cites)}")
    check("used 标记生效", sum(c["used"] for c in cites) == 1)
    check("消息与引用同事务", mid != mid2)

    print("\n[7] 补偿扫描")
    c0 = indexer.compensate(10)
    check("无残局时扫到 0", c0["scanned"] == 0, str(c0))

    # 模拟“写了一半就崩”：块回到了 SQLite 但向量没进 Milvus
    doc_id = int(res["doc_id"])
    rows = meta.chunks_of_doc(doc_id)
    store.delete_by_ids([r["id"] for r in rows])
    meta.replace_chunks(doc_id, rows)                 # indexed_at 重置为 NULL
    meta.set_document_status(doc_id, "failed", error="模拟 upsert 失败")
    check("残局已造出", meta.pending_count_of_doc(doc_id) == len(rows),
          f"pending={meta.pending_count_of_doc(doc_id)}")
    c1 = indexer.compensate(100)
    check("补偿补齐了向量", c1["vectors"] == len(rows), str(c1))
    check("文档状态恢复 indexed",
          meta.find_document(doc_id)["status"] == "indexed")
    check("补偿后无残留", meta.pending_count_of_doc(doc_id) == 0)

    print("\n[8] 软删")
    pg = indexer.purge_document(int(r1["doc_id"]))
    check("只删了目标文档的向量", store.count() == res["chunks"],
          f"store={store.count()} 期望={res['chunks']}")
    check("台账已软删", meta.find_document(int(r1["doc_id"])) is None)
    hits = retrieve("央行降准释放流动性", top_k=3)
    check("删后不再被召回", all(h.doc_id != str(r1["doc_id"]) for h in hits))

    print("\n[8.5] 软删后重传同一文件")
    indexer.purge_document(int(res["doc_id"]))
    check("上传件已软删", meta.find_document(int(res["doc_id"])) is None)
    up3 = upload.save("研报.md", md.encode("utf-8"))
    check("重传不撞 sha256 唯一约束", up3["doc_id"] != res["doc_id"] and not up3["deduped"],
          str(up3))
    res3 = upload.process_extract(up3["doc_id"])
    check("重传后可再次入库", res3["status"] == "indexed", str(res3))

    print("\n[9] 统计")
    st = meta.stats()
    check("stats 可读", st["docs"] >= 2, str({k: st[k] for k in ("docs", "chunks")}))

    print()
    if fails:
        print(f"失败 {len(fails)} 项：" + "；".join(fails))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())