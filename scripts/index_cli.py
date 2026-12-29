#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""批量入库：把快照里的文本灌进 SQLite + Milvus。

走的是和上传、采集**完全相同**的 `indexer.ingest_document`，所以：
台账、切块、向量、indexed_at 回填、去重规则全都一致。

用法（项目根目录）：
  python scripts/index_cli.py --dry-run              # 只看有多少条
  python scripts/index_cli.py --limit 200            # 先灌 200 条试水
  python scripts/index_cli.py --source news          # 只灌新闻
  python scripts/index_cli.py                        # 全量

幂等：同一篇重复跑只会跳过（content_hash 未变）或重建（内容变了），不会重复计费太多。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings                        # noqa: E402
from app.ingest import indexer, meta                   # noqa: E402
from app.ingest.text_sources import SPEC, iter_docs, snapshot_path  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(snapshot_path()))
    ap.add_argument("--source", action="append", choices=list(SPEC), help="只导某类，可重复")
    ap.add_argument("--limit", type=int, default=0, help="最多处理多少条文档")
    ap.add_argument("--batch", type=int, default=20, help="每多少条打印一次进度")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if not Path(a.db).exists():
        print(f"✗ 快照不存在：{a.db}")
        print("  先跑：python migration/migrate_etf_data.py")
        return 1

    settings.ensure_dirs()
    meta.init_db()

    docs = list(iter_docs(a.db, a.source, a.limit or None))
    if a.dry_run:
        stat: dict[str, int] = {}
        for d in docs:
            stat[d.source] = stat.get(d.source, 0) + 1
        print(f"将处理 {len(docs)} 条文档：")
        for k, v in sorted(stat.items(), key=lambda x: -x[1]):
            print(f"  {k:16} {v:>7,}")
        print(f"\nembedding: {settings.embed_provider} / {settings.embed_model} "
              f"/ {settings.embed_dim} 维")
        print(f"预估：约 {(len(docs)*700/1e6):.2f} 百万 token（按每篇 700 token 估）")
        return 0

    print(f"[start] embed={settings.embed_provider} docs={len(docs)} "
          f"meta={settings.meta_db}", flush=True)

    t0 = time.time()
    done = skipped = failed = 0
    chunks_total = 0
    for i, doc in enumerate(docs, 1):
        try:
            r = indexer.ingest_document(doc, origin=doc.source,
                                        source_ref=str(doc.meta.get("row_id") or ""))
            if r.get("skipped") or r.get("status") == "duplicate":
                skipped += 1
            else:
                done += 1
                chunks_total += int(r.get("chunks") or 0)
        except Exception as e:
            failed += 1
            print(f"  ✗ {doc.title[:30]}… {type(e).__name__}: {e}", flush=True)
        if i % a.batch == 0:
            el = time.time() - t0
            print(f"  {i}/{len(docs)} 入库={done} 跳过={skipped} 失败={failed} "
                  f"块={chunks_total} {i/el:.1f} 篇/秒", flush=True)

    el = time.time() - t0
    st = meta.stats()
    print(f"\n[done] 入库 {done}，跳过 {skipped}，失败 {failed}，块 {chunks_total}，"
          f"耗时 {el:.1f}s")
    print(f"库内：docs={st['docs']} chunks={st['chunks']} 待补向量={st['pending_vectors']}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())