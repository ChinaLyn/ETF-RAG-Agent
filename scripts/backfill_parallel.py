#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""并行回填调度：大源按 id 区间切成多路，小源串行，最后统一追平游标。

背景：回填的瓶颈是 embedding 接口延迟（一篇一次 HTTP 请求，单进程约
1 篇/秒）。`backfill_range.py` 能跑任意区间且不改游标，于是可以：

    news:  [cursor+1, 1/3)  [1/3, 2/3)  [2/3, max+1)   ← 三个进程并发
    小源:  policy_event / stock_news / research / industry  ← 一条串行链
    最后:  collect_cli --backfill  → 已入库的秒级跳过，只把游标推到位

用法：
  python scripts/backfill_parallel.py                 # 所有源，默认 3 路
  python scripts/backfill_parallel.py --workers 4     # 4 路
  python scripts/backfill_parallel.py --name news     # 只回填 news

注意：跑之前先 `docker compose stop worker`，避免实时采集并发写同一条；
跑完调度器会提示，需要手动或让外层看守恢复 worker。
"""
from __future__ import annotations

import argparse
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings                         # noqa: E402
from app.ingest import collector, meta, text_sources    # noqa: E402

PY = sys.executable
RANGE_CLI = str(ROOT / "scripts" / "backfill_range.py")
COLLECT_CLI = str(ROOT / "scripts" / "collect_cli.py")


def _max_id(name: str) -> int:
    db = Path(text_sources.source_db())
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    try:
        row = con.execute(f'select coalesce(max(id), 0) from "{name}"').fetchone()
        return int(row[0] or 0)
    finally:
        con.close()


def _call(argv: list[str]) -> int:
    return subprocess.call([PY, *argv])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="", choices=[""] + list(text_sources.SPEC))
    ap.add_argument("--workers", type=int, default=3, help="大源切几路并发")
    ap.add_argument("--min-split", type=int, default=2000,
                    help="剩余超过多少条才切区间（小源直接串行）")
    ap.add_argument("--retry-wait", type=int, default=30)
    a = ap.parse_args()

    settings.ensure_dirs()
    meta.init_db()
    collector.register_sources()

    st = collector.source_status()
    if not st["exists"]:
        print(f"源库不存在：{st['db']}")
        return 1

    ranges: list[tuple[str, int, int]] = []
    small: list[str] = []
    for s in st["sources"]:
        name = s["name"]
        if a.name and name != a.name:
            continue
        cur = int(s["cursor"] or 0)
        mx = _max_id(name)
        remaining = max(0, mx - cur)
        if remaining == 0:
            continue
        if remaining >= a.min_split and a.workers > 1:
            n = min(a.workers, remaining)
            step = remaining // n
            lo = cur + 1
            for i in range(n):
                hi = cur + 1 + step * (i + 1) if i < n - 1 else mx + 1
                ranges.append((name, lo, hi))
                lo = hi
        else:
            small.append(name)

    if not ranges and not small:
        print("没有需要回填的数据（游标都已追平）")
        return 0

    print(f"并行回填：{len(ranges)} 个区间进程 + {len(small)} 个小源串行", flush=True)
    for name, lo, hi in ranges:
        print(f"  {name:<16} {lo} → {hi}（{hi - lo} 条）", flush=True)
    if small:
        print("  小源：" + ", ".join(small), flush=True)

    errors: list[str] = []

    def run_range(name: str, lo: int, hi: int) -> None:
        rc = _call([RANGE_CLI, "--name", name, "--from", str(lo), "--to", str(hi),
                    "--retry-wait", str(a.retry_wait)])
        if rc != 0:
            errors.append(f"{name} {lo}-{hi} 退出码 {rc}")

    def run_small() -> None:
        for name in small:
            rc = _call([COLLECT_CLI, "--backfill", "--name", name, "--limit", "200",
                        "--retry-wait", str(a.retry_wait)])
            if rc != 0:
                errors.append(f"{name} 退出码 {rc}")

    threads = [threading.Thread(target=run_range, args=(n, lo, hi)) for n, lo, hi in ranges]
    if small:
        threads.append(threading.Thread(target=run_small))
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    print("\n[1/2] 区间回填结束，开始追平游标（已入库的秒级跳过）……", flush=True)
    # max-batches 必须给足：默认 50 批 × 500 条只够 2.5 万行，历史量大时会停在半路
    _call([COLLECT_CLI, "--backfill", "--limit", "500", "--max-batches", "400",
           "--retry-wait", str(a.retry_wait)])

    print("\n[2/2] 完成", flush=True)
    if errors:
        print("有进程退出异常（游标追平时会兜底重试）：")
        for e in errors:
            print(f"  ✗ {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
