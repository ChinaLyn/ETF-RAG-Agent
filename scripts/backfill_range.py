#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按 id 区间回填 —— 不改游标，多个进程可同时跑不同区间。

`collect_cli.py` 是单游标顺序推进，一条道跑到黑。回填历史存量时瓶颈在
embedding 接口延迟（一篇一次请求），多开几个进程按 id 区间切分就能把
吞吐翻几倍。区间互不重叠，`doc_key` 幂等保证不会重复扣费。

区间跑完后必须再跑一次 `collect_cli.py --backfill` 把游标追平：已入库的
只做本地幂等判断（`skipped=unchanged`），不发 embedding 请求。

用法：
  python scripts/backfill_range.py --name news --from 3000 --to 20000
  python scripts/backfill_range.py --name news --from 20000 --to 45000
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings                         # noqa: E402
from app.ingest import indexer, meta, text_sources      # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, choices=list(text_sources.SPEC))
    ap.add_argument("--from", dest="start", type=int, required=True, help="起始 id（含）")
    ap.add_argument("--to", dest="end", type=int, required=True, help="结束 id（不含）")
    ap.add_argument("--limit", type=int, default=100, help="每次从源库读多少行")
    ap.add_argument("--retry-wait", type=int, default=30, help="单条失败后等多久重试（秒）")
    ap.add_argument("--max-errors", type=int, default=8, help="连续失败几次后放弃本区间")
    a = ap.parse_args()

    settings.ensure_dirs()
    meta.init_db()
    if a.end <= a.start:
        print("区间为空：--to 必须大于 --from")
        return 2

    cur = a.start - 1
    ingested = skipped = 0
    errs = 0
    last_log = 0
    t0 = time.time()
    while cur < a.end - 1:
        try:
            rows = list(text_sources.iter_since(a.name, cur, a.limit))
        except Exception as e:
            errs += 1
            print(f"  ✗ 读源库失败：{type(e).__name__}: {e}（连续第 {errs} 次）", flush=True)
            if errs >= a.max_errors:
                return 1
            time.sleep(a.retry_wait)
            continue

        if not rows:
            break
        for rid, doc in rows:
            if rid >= a.end:
                cur = a.end
                break
            cur = rid
            if doc is None:
                continue
            try:
                r = indexer.ingest_document(
                    doc, origin="etf_agent", source_ref=f"{a.name}:{rid}")
                if r.get("skipped"):
                    skipped += 1
                else:
                    ingested += 1
                errs = 0
            except Exception as e:
                # 这一条留给 collect_cli 兜底：它是 failed 状态，追游标时会被重试
                errs += 1
                print(f"  ✗ id={rid} {type(e).__name__}: {e}（连续第 {errs} 次）", flush=True)
                if errs >= a.max_errors:
                    print(f"    放弃区间：停在第 {rid} 条", flush=True)
                    return 1
                time.sleep(a.retry_wait)

        done = ingested + skipped
        if done - last_log >= 500:
            last_log = done
            el = time.time() - t0
            print(f"  {a.name} {a.start}→{a.end}  id {cur}  "
                  f"新增 {ingested} 跳过 {skipped}  {done / el:.1f} 篇/s", flush=True)

    el = time.time() - t0
    print(f"[done] {a.name} {a.start}-{a.end} 新增 {ingested} 跳过 {skipped} "
          f"用时 {el / 60:.1f} 分钟", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
