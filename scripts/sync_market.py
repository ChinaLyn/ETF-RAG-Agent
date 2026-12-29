#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""行情增量同步 CLI（policy.db → data/market.duckdb）。

worker 每 `WORKER_MARKET_INTERVAL` 秒自动跑一次；这个脚本用于手动补历史/排障。

    docker compose exec -e PYTHONPATH=/app api python scripts/sync_market.py --status
    docker compose exec -e PYTHONPATH=/app api python scripts/sync_market.py
    docker compose exec -e PYTHONPATH=/app api python scripts/sync_market.py --table etf_daily
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ingest import market_sync                       # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="行情数值增量同步")
    ap.add_argument("--status", action="store_true", help="只看差异，不写入")
    ap.add_argument("--table", default="", help="只同步一张表（默认全部）")
    ap.add_argument("--db", default="", help="覆盖源库路径（默认 SOURCE_DB）")
    ap.add_argument("--dst", default="", help="覆盖 DuckDB 路径（默认 DUCKDB_PATH）")
    ap.add_argument("--chunk", type=int, default=5000, help="每批插入行数")
    args = ap.parse_args()

    db = args.db or None
    dst = args.dst or None
    if args.status:
        print(json.dumps(market_sync.status(db=db, dst=dst),
                         ensure_ascii=False, indent=2))
        return 0

    tables = (args.table,) if args.table else market_sync.NUMERIC_TABLES
    res = market_sync.sync(tables=tables, db=db, dst=dst, chunk=args.chunk)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
