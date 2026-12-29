#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""增量采集：从活库按游标把新数据搬进来。

和批量入库（index_cli.py）的分工：

| | 读哪里 | 怎么定位 | 用途 |
|---|---|---|---|
| index_cli.py | 快照 | 全量翻页 | 一次性迁移 |
| 本脚本 | 活库 SOURCE_DB | `sources.cursor` 游标 | 日常增量 / 首次回填 |

用法：
  python scripts/collect_cli.py --status                 # 看游标和剩余量
  python scripts/collect_cli.py --name news --limit 100  # 采一批
  python scripts/collect_cli.py --backfill --limit 500   # 反复采到没有新数据
  python scripts/collect_cli.py --backfill --name news --max-batches 200
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json                                            # noqa: E402

from app.config import settings                         # noqa: E402
from app.ingest import collector, meta, text_sources    # noqa: E402


def print_status() -> None:
    st = collector.source_status()
    print(f"源库：{st['db']}  存在={st['exists']}")
    if not st["exists"]:
        print("  检查 SOURCE_DB 环境变量，或先跑 migration/migrate_etf_data.py")
        return
    print(f"{'来源':<18}{'游标':>10}{'剩余':>12}  最近采集")
    print("-" * 60)
    for s in st["sources"]:
        print(f"{s['name']:<18}{s['cursor']:>10}{s['remaining']:>12}  {s['last_run_at'] or '-'}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="", choices=[""] + list(text_sources.SPEC))
    ap.add_argument("--limit", type=int, default=200, help="每批多少条")
    ap.add_argument("--max-batches", type=int, default=50, help="--backfill 时最多跑几批")
    ap.add_argument("--backfill", action="store_true", help="反复采直到没有新数据")
    ap.add_argument("--retry-wait", type=int, default=30,
                    help="单批失败后等多久重试（秒）；长跑不要一遇网络抖动就放弃")
    ap.add_argument("--max-errors", type=int, default=6,
                    help="同一源连续失败几次后放弃（防止坏行死循环）")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--db", default="", help="源库路径（默认 SOURCE_DB）")
    a = ap.parse_args()

    settings.ensure_dirs()
    meta.init_db()
    collector.register_sources()

    if a.status:
        print_status()
        return 0

    names = [a.name] if a.name else list(text_sources.SPEC)
    total = 0
    for name in names:
        batches = 0
        errs = 0
        while True:
            r = collector.collect(name, limit=a.limit, db=a.db or None)
            batches += 1
            moved = r["to"] != r["from"]
            print(f"  {name:<18} {r['from']}→{r['to']}  入库 {r['ingested']}", flush=True)
            if r.get("errors"):
                errs += 1
                print(f"    ✗ {r['errors'][0]}（连续第 {errs} 次，{a.retry_wait}s 后重试）",
                      flush=True)
                if errs >= a.max_errors:
                    print(f"    放弃 {name}：连续失败 {errs} 次，游标停在 {r['to']}", flush=True)
                    break
                time.sleep(a.retry_wait)
                continue
            errs = 0
            total += r["ingested"]
            if not a.backfill or not moved or batches >= a.max_batches:
                break
    print(f"\n[done] 新增入库 {total} 篇", flush=True)
    print(json.dumps(meta.stats()["docs_by_status"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())