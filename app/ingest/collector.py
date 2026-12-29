"""实时采集：从源库按游标增量入库。

和批量迁移的区别只有一个：**游标**。

* 迁移（`scripts/migrate_cli.py`）读快照，全量重放，靠幂等去重；
* 采集（本模块）读活库，只取 `id > cursor` 的新行，处理完才推进游标。

游标只在整批成功后前移，且**遇到失败立刻停**（不跳过坏行）——
跳过的行会永久丢失，而卡住只会让下一轮重试同一条，代价小得多。
"""
from __future__ import annotations

from app.ingest import indexer, meta, text_sources

# 每张表多久采一次（分钟）。新闻高频，研报低频。
INTERVALS = {"news": 10, "stock_news": 10, "policy_event": 60,
             "research_report": 360, "industry_report": 360}


def register_sources(interval_default: int = 15) -> list[str]:
    names = []
    for name in text_sources.SPEC:
        meta.ensure_source(name, "sqlite", INTERVALS.get(name, interval_default))
        names.append(name)
    return names


def collect(source: str, *, limit: int = 200, db=None) -> dict:
    """采一批。返回游标变化量，方便 worker 决定还要不要紧接着再采一轮。"""
    known = {r["name"]: r for r in meta.list_sources(only_enabled=False)}
    if source not in known:
        register_sources()
        known = {r["name"]: r for r in meta.list_sources(only_enabled=False)}
    row = known[source]
    cur = int(row["cursor"] or 0)

    last, ingested, errored = cur, 0, []
    for rid, doc in text_sources.iter_since(source, cur, limit, db):
        if doc is not None:
            try:
                res = indexer.ingest_document(
                    doc, origin="etf_agent", source_ref=f"{source}:{rid}")
                if res.get("status") == "indexed":
                    ingested += 1
            except Exception as e:              # 不吞异常细节，写进返回值给 worker 打印
                errored.append(f"{rid} {type(e).__name__}: {e}")
                break                           # 游标停在这条之前，下轮重试
        last = rid                              # 空行也要越过，否则永远卡住

    if last != cur:
        meta.set_cursor(source, str(last))
    else:
        meta.touch_source(source)
    return {"source": source, "from": cur, "to": last,
            "ingested": ingested, "errors": errored}


def collect_all(*, limit: int = 200, db=None) -> dict:
    out = {}
    for name in text_sources.SPEC:
        try:
            out[name] = collect(name, limit=limit, db=db)
        except FileNotFoundError as e:
            out[name] = {"source": name, "error": str(e)}
        except Exception as e:
            out[name] = {"source": name, "error": f"{type(e).__name__}: {e}"}
    return out


def source_status() -> dict:
    """给 /stats 和手册用的自查视图：源库在不在、游标推到哪、还剩多少没采。"""
    import sqlite3
    db = text_sources.source_db()
    info: dict = {"db": str(db), "exists": db.exists(), "sources": []}
    if not db.exists():
        return info
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10)
    try:
        rows = {r["name"]: r for r in meta.list_sources(only_enabled=False)}
        for name in text_sources.SPEC:
            r = rows.get(name)
            cursor = int((r or {}).get("cursor") or 0)
            try:
                total = con.execute(f'select count(*) from "{name}" where id>?',
                                    (cursor,)).fetchone()[0]
            except sqlite3.Error:
                total = -1
            info["sources"].append({"name": name, "cursor": cursor,
                                    "remaining": total,
                                    "last_run_at": (r or {}).get("last_run_at")})
    finally:
        con.close()
    return info