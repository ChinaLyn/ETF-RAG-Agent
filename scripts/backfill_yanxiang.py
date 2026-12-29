#!/usr/bin/env python3
"""按研享清单回填已上传 PDF 的标题/发布日期/详情页 URL（幂等）。

上传件以 `<report_id>.pdf` 命名、且 report_id 在
`data/eval/yanxiang_download.csv` 里时，把清单中的标题/发布日期/详情页
补到 documents 与 chunks（FTS 由触发器同步）。没命中的文件跳过。

用法：
  python scripts/backfill_yanxiang.py           # 只列差异，不写库
  python scripts/backfill_yanxiang.py --apply   # 写库
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings   # noqa: E402
from app.ingest import yanxiang   # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="按研享清单回填上传件元数据")
    ap.add_argument("--apply", action="store_true", help="真正写库（默认只看差异）")
    ap.add_argument("--db", default="", help="meta.db 路径（默认 settings.meta_db）")
    args = ap.parse_args()

    db = Path(args.db or settings.meta_db)
    if not db.exists():
        print(f"meta.db 不存在：{db}")
        return 1
    c = sqlite3.connect(db)
    c.row_factory = sqlite3.Row
    plans = []
    for r in c.execute("""select d.id, d.title, d.published_at, d.url, u.filename
                          from documents d join uploads u on u.doc_id = d.id
                          where d.deleted_at is null order by d.id"""):
        m = yanxiang.meta_for(r["filename"])
        if not m:
            continue
        cur = (r["title"] or "", r["published_at"] or "", r["url"] or "")
        new = (m["title"], m["published_at"], m["url"])
        if new != cur:
            plans.append((r["id"], r["filename"], cur, new))

    if not plans:
        print("没有需要回填的文档（标题/日期/URL 已一致）")
        return 0
    for doc_id, name, old, new in plans:
        print(f"doc {doc_id}  {name}")
        print(f"  title:        {old[0][:46]!r} -> {new[0][:46]!r}")
        print(f"  published_at: {old[1]!r} -> {new[1]!r}")
        print(f"  url:          {old[2][:60]!r} -> {new[2][:60]!r}")
    if not args.apply:
        print(f"\n共 {len(plans)} 份待回填；加 --apply 写库")
        return 0

    for doc_id, _, _, new in plans:
        c.execute("""update documents set title=?, published_at=?, url=?,
                     updated_at=datetime('now') where id=?""", (*new, doc_id))
        c.execute("update chunks set title=? where doc_id=?", (new[0], doc_id))
    c.commit()
    print(f"\n已回填 {len(plans)} 份（chunks.title 同步，FTS 由触发器更新）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
