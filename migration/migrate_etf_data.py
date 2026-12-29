#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""临时脚本：把 ETF_Agent 的数据迁移到本项目，并做校验与标注。

设计原则
  * 源库只读（sqlite mode=ro），不修改 ETF_Agent 任何文件
  * 复制前先 VACUUM INTO 快照，避免 WAL 造成半写
  * 每张表迁移后立刻比对行数，不一致直接失败
  * 产出一份 manifest.json，记录「来源 / 行数 / 日期范围 / 用途 / 优先级」
  * 本目录在项目稳定后可整体删除

用法
  python migration/migrate_etf_data.py --dry-run
  python migration/migrate_etf_data.py
  python migration/migrate_etf_data.py --validate-only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = Path("../ETF_Agent")

# ── 标注表：每张表迁到哪里、干什么用、优先级 ────────────────────────────
# plane: text=进向量库 / numeric=进 DuckDB / aux=映射与图谱
TABLES = [
    # (表名, plane, 用途, 优先级, 备注)
    ("news",             "text",    "财经/政策新闻正文，RAG 主力语料",      "P0", ""),
    ("policy_event",     "text",    "已解读的政策事件，价值最高的语料",      "P0", "含结构化字段，可同时做过滤"),
    ("research_report",  "text",    "研报正文",                            "P1", ""),
    ("industry_report",  "text",    "行业研究",                            "P1", ""),
    ("stock_news",       "text",    "个股新闻",                            "P2", ""),
    ("etf_daily",        "numeric", "ETF 日线行情（核心数值源）",           "P0", "156 万行"),
    ("etf_adjust_event", "numeric", "复权事件（分红/份额折算）",            "P0", ""),
    ("etf_snapshot",     "numeric", "规模/换手/折溢价快照",                 "P1", ""),
    ("etf_holding",      "numeric", "ETF 持仓明细",                        "P2", ""),
    ("macro_point",      "numeric", "宏观指标序列",                        "P2", ""),
    ("graph_node",       "aux",     "知识图谱节点（政策/行业/标的）",       "P2", "供实体解析用"),
    ("graph_edge",       "aux",     "知识图谱边",                          "P2", ""),
]

# 校验用的关键字段（有则检查非空率）
KEY_FIELDS = {
    "news": ["title", "content"],          # 源库正文列叫 content，不是 body
    "stock_news": ["title", "content"],
    "policy_event": ["event_title"],
    "etf_daily": ["code", "trade_date", "close"],
    "research_report": ["title"],
    "industry_report": ["title"],
}
DATE_FIELDS = ["trade_date", "publish_time", "published_at", "pub_date", "publish_date",
               "day", "date"]

# SQLite 声明类型 → DuckDB 类型
_DUCK_TYPE = {
    "INTEGER": "BIGINT", "INT": "BIGINT", "BIGINT": "BIGINT", "SMALLINT": "INTEGER",
    "REAL": "DOUBLE", "FLOAT": "DOUBLE", "DOUBLE": "DOUBLE", "NUMERIC": "DOUBLE",
    "TEXT": "VARCHAR", "VARCHAR": "VARCHAR", "BLOB": "BLOB",
}


def open_ro(db: Path) -> sqlite3.Connection:
    if not db.exists():
        sys.exit(f"源库不存在：{db}")
    return sqlite3.connect(f"file:{db}?mode=ro", uri=True)


def table_exists(con: sqlite3.Connection, name: str) -> bool:
    return con.execute(
        "select 1 from sqlite_master where type='table' and name=?", (name,)
    ).fetchone() is not None


def count(con: sqlite3.Connection, name: str) -> int:
    return con.execute(f'select count(*) from "{name}"').fetchone()[0]


def columns(con: sqlite3.Connection, name: str) -> list[str]:
    return [r[1] for r in con.execute(f'pragma table_info("{name}")')]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _duck_type(decl: str) -> str:
    """把 SQLite 声明类型归一成 DuckDB 类型；认不出来就当 VARCHAR。"""
    key = (decl or "").upper().split("(")[0].strip()
    return _DUCK_TYPE.get(key, "VARCHAR")


def _copy_table(src: sqlite3.Connection, dst, name: str, chunk: int = 50000) -> int:
    """整表从 SQLite 搬进 DuckDB。

    不用 `sqlite_scan`：DuckDB 要到仓库装 sqlite 扩展，离线构建（Docker 里没网）必失败。
    自己搬虽然慢一点，但零扩展依赖，而且遇到脏数据能定位到具体是哪一行。
    """
    cols = [(r[1], r[2]) for r in src.execute(f'pragma table_info("{name}")')]
    if not cols:
        return 0
    dst.execute(f'DROP TABLE IF EXISTS "{name}"')
    dst.execute('CREATE TABLE "%s" (%s)' % (
        name, ", ".join(f'"{c}" {_duck_type(t)}' for c, t in cols)))
    col_sql = ", ".join(f'"{c}"' for c, _ in cols)
    ph = ", ".join(["?"] * len(cols))
    cur = src.execute(f'select {col_sql} from "{name}"')
    total = 0
    while True:
        rows = cur.fetchmany(chunk)
        if not rows:
            break
        dst.executemany(f'insert into "{name}" ({col_sql}) values ({ph})',
                        [tuple(r) for r in rows])
        total += len(rows)
    dst.execute("CHECKPOINT")
    return total


def dry_run(src: Path) -> None:
    con = open_ro(src / "data" / "policy.db")
    print(f"源库：{src / 'data' / 'policy.db'}")
    print(f"{'表名':<20}{'行数':>10}  {'plane':<8}{'优先级':<6}用途")
    print("-" * 86)
    total = {"text": 0, "numeric": 0, "aux": 0}
    for name, plane, use, pr, _ in TABLES:
        if not table_exists(con, name):
            print(f"{name:<20}{'缺失':>10}  {plane:<8}{pr:<6}{use}")
            continue
        n = count(con, name)
        total[plane] += n
        print(f"{name:<20}{n:>10,}  {plane:<8}{pr:<6}{use}")
    print("-" * 86)
    print(f"合计：文本 {total['text']:,} 行 / 数值 {total['numeric']:,} 行 / 辅助 {total['aux']:,} 行")
    con.close()


def migrate(src: Path, dest_root: Path) -> int:
    data_dir = dest_root / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)
    src_db = src / "data" / "policy.db"
    snap = data_dir / "policy_snapshot.db"

    # ① 只读快照（规避 WAL）
    if snap.exists():
        snap.unlink()
    con = open_ro(src_db)
    con.execute(f"VACUUM INTO '{snap}'")
    con.close()
    print(f"[1/4] 快照完成 → {snap}  ({snap.stat().st_size/1048576:.1f} MB)")

    # ② 从快照里只保留需要的表
    sc = sqlite3.connect(snap)
    all_tables = {r[0] for r in sc.execute("select name from sqlite_master where type='table'")}
    wanted = {t[0] for t in TABLES}
    dropped, failed_drop = [], []
    # FTS5 的影子表（search_fts_data 等）不能先于主表删，所以逐个 try，允许失败
    for t in sorted(all_tables - wanted):
        if t.startswith("sqlite_"):
            continue
        try:
            sc.execute(f'DROP TABLE IF EXISTS "{t}"')
            dropped.append(t)
        except sqlite3.Error as e:
            failed_drop.append(f"{t}: {e}")
    sc.execute("VACUUM")
    sc.commit()
    remain = {r[0] for r in sc.execute("select name from sqlite_master where type='table'")}
    missing = sorted(wanted - remain)
    print(f"[2/4] 已移除 {len(dropped)} 张无关表，保留 {len(remain)} 张"
          + (f"（{len(failed_drop)} 张跳过）" if failed_drop else ""))
    if missing:
        print(f"  ! 源库缺少计划中的表：{missing}（对应来源将无数据）")
    sc.close()

    # ③ 数值表 → DuckDB。不用 sqlite_scan：它要连网装扩展，离线构建会失败。
    import duckdb
    market = dest_root / "data" / "market.duckdb"
    mc = duckdb.connect(str(market))
    numeric = [t for t, plane, *_ in TABLES if plane == "numeric"]
    num_rows = {}
    src = sqlite3.connect(f"file:{snap}?mode=ro", uri=True)
    for t in numeric:
        if t not in remain:
            continue
        num_rows[t] = _copy_table(src, mc, t)
    src.close()
    mc.close()
    print(f"[3/4] 数值表导入 → {market}  ({market.stat().st_size/1048576:.1f} MB)")
    for t, n in num_rows.items():
        print(f"  {t:<20}{n:>10,} 行")

    # ④ 校验 + 标注
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": str(src_db),
        "snapshot_sha256_16": sha256_file(snap),
        "snapshot_bytes": snap.stat().st_size,
        "market_duckdb": str(dest_root / "data" / "market.duckdb"),
        "numeric_rows": num_rows,
        "tables": [],
    }
    ok = True
    con = open_ro(src_db)
    chk = sqlite3.connect(snap)
    snap_tables = {r[0] for r in chk.execute("select name from sqlite_master where type='table'")}
    for name, plane, use, pr, note in TABLES:
        if not table_exists(con, name):
            manifest["tables"].append({"table": name, "status": "missing"})
            continue
        src_n = count(con, name)
        dst_n = count(chk, name) if name in snap_tables else -1
        cols = columns(con, name)
        item = {
            "table": name, "plane": plane, "use": use, "priority": pr, "note": note,
            "rows_source": src_n, "rows_migrated": dst_n,
            "columns": cols,
            # 源库在活写，采集过程中行数会涨：dst<=src 是正常，dst>src 才是真异常
            "status": "ok" if dst_n == src_n else (
                "ok-live" if 0 < dst_n < src_n else "MISMATCH"),
        }
        # 非空率
        for f in KEY_FIELDS.get(name, []):
            if f in cols:
                nn = chk.execute(f'select count(*) from "{name}" where "{f}" is not null and "{f}" != ""').fetchone()[0]
                item[f"nonnull_{f}"] = round(nn / max(dst_n, 1), 3)
        # 日期范围
        for f in DATE_FIELDS:
            if f in cols:
                r = chk.execute(f'select min("{f}"), max("{f}") from "{name}"').fetchone()
                item[f"range_{f}"] = list(r)
                break
        if item["status"] not in ("ok", "ok-live"):
            ok = False
        manifest["tables"].append(item)
    con.close()
    chk.close()

    (Path(__file__).parent / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[4/4] 校验完成，manifest → migration/manifest.json")
    for it in manifest["tables"]:
        if it.get("status") == "missing":
            print(f"  - {it['table']}: 源库无此表，跳过")
        else:
            flag = "✓" if it["status"].startswith("ok") else "✗"
            extra = "（源库在活写，快照时点更早）" if it["status"] == "ok-live" else ""
            print(f"  {flag} {it['table']:<18} {it['rows_migrated']:>9,} 行  "
                  f"{it['plane']:<8}{it['priority']}{extra}")
    return 0 if ok else 1


def validate_only(dest_root: Path) -> int:
    d = dest_root / "data" / "raw" / "policy_snapshot.db"
    if not d.exists():
        sys.exit(f"快照不存在：{d}")
    con = sqlite3.connect(f"file:{d}?mode=ro", uri=True)
    print(f"校验 {d}")
    bad = 0
    for name, plane, *_ in TABLES:
        if not table_exists(con, name):
            continue
        n = count(con, name)
        if n == 0:
            print(f"  ✗ {name} 为空")
            bad += 1
        else:
            print(f"  ✓ {name:<18} {n:>9,} 行")
    con.close()
    return 0 if bad == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(DEFAULT_SRC))
    ap.add_argument("--dest", default=str(ROOT))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--validate-only", action="store_true")
    a = ap.parse_args()

    src, dest = Path(a.source), Path(a.dest)
    if a.dry_run:
        dry_run(src); return 0
    if a.validate_only:
        return validate_only(dest)
    return migrate(src, dest)


if __name__ == "__main__":
    sys.exit(main())
