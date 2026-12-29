"""行情数值增量同步：ETF_Agent 活库（SQLite）→ 本项目 DuckDB。

文本表用 `sources.cursor` 记游标；行情表没有单独游标表，直接用 DuckDB 里的
`max(id)` 当游标（id 自增、只增不改），少一份需要维护的元数据。

**为什么不直接写线上 market.duckdb**：DuckDB 跨进程只支持「多读」或「单写」，
worker 写的时候 API 的 `query_duckdb` 会拿不到锁。这里改成
「复制到临时文件 → 追加 → os.replace 原子替换」：

* API 每次查询都重新 open，读到的要么是旧 inode、要么是新文件，不会报锁冲突；
* 中途失败只丢弃临时文件，线上库保持原样（不会出现半批写入）。

和迁移脚本的关系：`migration/migrate_etf_data.py` 是一次性全量搬迁，本模块是
日常增量。两者建表类型保持一致（DATE/DATETIME 都落成 VARCHAR，便于旧查询不变）。
"""
from __future__ import annotations

import os
import shutil
import sqlite3
from pathlib import Path

from app.config import settings

# 与 migration.TABLES 里的 numeric 表一致；顺序无所谓，按需同步
NUMERIC_TABLES = ("etf_daily", "etf_snapshot", "etf_holding", "macro_point",
                  "etf_adjust_event")

# 每张表的日期列，status 里回显「最新到哪天」
DATE_COLUMNS = {
    "etf_daily": "trade_date",
    "etf_snapshot": "trade_date",
    "etf_holding": "report_date",
    "macro_point": "day",
    "etf_adjust_event": "ex_date",
}

# SQLite 声明类型 → DuckDB 类型（和迁移脚本同一张表，认不出来当 VARCHAR）
_DUCK_TYPE = {
    "INTEGER": "BIGINT", "INT": "BIGINT", "BIGINT": "BIGINT", "SMALLINT": "INTEGER",
    "REAL": "DOUBLE", "FLOAT": "DOUBLE", "DOUBLE": "DOUBLE", "NUMERIC": "DOUBLE",
    "TEXT": "VARCHAR", "VARCHAR": "VARCHAR", "BLOB": "BLOB",
}


def _duck_type(decl: str) -> str:
    key = (decl or "").upper().split("(")[0].strip()
    return _DUCK_TYPE.get(key, "VARCHAR")


def _columns(con: sqlite3.Connection, table: str) -> list[tuple[str, str]]:
    return [(r[1], r[2]) for r in con.execute(f'pragma table_info("{table}")')]


def _has_table(con: sqlite3.Connection, table: str) -> bool:
    return con.execute(
        "select 1 from sqlite_master where type='table' and name=?", (table,)
    ).fetchone() is not None


def _dest_max_id(con, table: str) -> int:
    try:
        return int(con.execute(f'select coalesce(max("id"),0) from "{table}"'
                               ).fetchone()[0] or 0)
    except Exception:
        return 0                    # 目标表还没建 = 0


def _connect_dest(path: Path, read_only: bool):
    import duckdb
    return duckdb.connect(str(path), read_only=read_only)


def _pending(src: sqlite3.Connection, dst: Path, tables) -> dict[str, int]:
    """每个源还有多少行要补：`id > 目标 max(id)` 的计数。"""
    dest = _connect_dest(dst, True) if dst.exists() else None
    try:
        out: dict[str, int] = {}
        for t in tables:
            if not _has_table(src, t):
                out[t] = 0
                continue
            dmax = _dest_max_id(dest, t) if dest is not None else 0
            out[t] = int(src.execute(
                f'select count(*) from "{t}" where id > ?', (dmax,)).fetchone()[0])
        return out
    finally:
        if dest is not None:
            dest.close()


def _ensure_table(con, table: str, cols: list[tuple[str, str]]) -> None:
    con.execute('create table if not exists "%s" (%s)' % (
        table, ", ".join(f'"{c}" {_duck_type(t)}' for c, t in cols)))


def _append(con, src: sqlite3.Connection, table: str,
            cols: list[tuple[str, str]], chunk: int) -> tuple[int, int]:
    """把 id > 目标 max(id) 的行分批追加；返回 (插入行数, 最后 id)。"""
    import duckdb  # noqa: F401  (让缺依赖时报在这里，错误信息更直接)

    names = [c for c, _ in cols]
    id_pos = names.index("id")
    col_sql = ", ".join(f'"{c}"' for c in names)
    ph = ", ".join(["?"] * len(names))
    insert = f'insert into "{table}" ({col_sql}) values ({ph})'
    last = _dest_max_id(con, table)
    total = 0
    while True:
        rows = src.execute(
            f'select {col_sql} from "{table}" where id > ? order by id limit ?',
            (last, chunk)).fetchall()
        if not rows:
            break
        con.executemany(insert, [tuple(r) for r in rows])
        last = int(rows[-1][id_pos])
        total += len(rows)
        if len(rows) < chunk:
            break
    return total, last


def sync(tables=NUMERIC_TABLES, *, db=None, dst=None, chunk: int = 5000) -> dict:
    """增量同步一批。有变化才复制/替换文件；无变化直接返回 changed=False。"""
    src_path = Path(db or settings.source_db)
    dst_path = Path(dst or settings.duckdb_path)
    if not src_path.exists():
        return {"ok": False, "changed": False,
                "error": f"源库不存在：{src_path}", "tables": {}}

    src = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True, timeout=15)
    try:
        pending = _pending(src, dst_path, tables)
        if not any(pending.values()):
            return {"ok": True, "changed": False, "pending": pending, "tables": {}}

        tmp = dst_path.with_name(dst_path.name + ".sync")
        tmp.unlink(missing_ok=True)
        if dst_path.exists():
            shutil.copy2(dst_path, tmp)
            wal = Path(str(dst_path) + ".wal")
            if wal.exists():                     # 未 checkpoint 的 WAL 一起带过去
                shutil.copy2(wal, Path(str(tmp) + ".wal"))

        dest = _connect_dest(tmp, False)
        result: dict[str, dict] = {}
        try:
            for t in tables:
                if not pending.get(t):
                    continue
                cols = _columns(src, t)
                _ensure_table(dest, t, cols)
                inserted, last = _append(dest, src, t, cols, chunk)
                result[t] = {"inserted": inserted, "max_id": last}
            dest.execute("CHECKPOINT")
        finally:
            dest.close()

        os.replace(tmp, dst_path)                # 原子替换，读方不会看到半成品
        return {"ok": True, "changed": True, "pending": pending, "tables": result}
    finally:
        src.close()


def status(*, db=None, dst=None) -> dict:
    """给 /stats 和排障用：目标库到哪、源库还剩多少。"""
    src_path = Path(db or settings.source_db)
    dst_path = Path(dst or settings.duckdb_path)
    info: dict = {"db": str(dst_path), "source_db": str(src_path),
                  "exists": dst_path.exists(), "tables": []}
    if not dst_path.exists():
        return info
    dest = _connect_dest(dst_path, True)
    src = (sqlite3.connect(f"file:{src_path}?mode=ro", uri=True, timeout=10)
           if src_path.exists() else None)
    try:
        for t in NUMERIC_TABLES:
            row: dict = {"table": t, "rows": 0, "max_id": 0, "pending": None}
            try:
                row["rows"] = int(dest.execute(
                    f'select count(*) from "{t}"').fetchone()[0])
                row["max_id"] = _dest_max_id(dest, t)
                dcol = DATE_COLUMNS.get(t)
                if dcol:
                    row["last_date"] = dest.execute(
                        f'select max("{dcol}") from "{t}"').fetchone()[0]
            except Exception:
                pass                     # 表不存在就按 0 展示，不抛
            if src is not None and _has_table(src, t):
                row["pending"] = int(src.execute(
                    f'select count(*) from "{t}" where id > ?',
                    (row["max_id"],)).fetchone()[0])
            info["tables"].append(row)
        return info
    finally:
        dest.close()
        if src is not None:
            src.close()
