#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""行情增量同步回归：全量补历史 / 只追加新增 / 无变化不重写 / 源库缺失。

全部用临时 SQLite + 临时 DuckDB，不碰 data/ 下的生产库：

    docker compose exec -e PYTHONPATH=/app api python tests/test_market_sync.py
"""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TMP = tempfile.mkdtemp(prefix="mkt-")
os.environ.setdefault("META_DB", str(Path(_TMP) / "meta.db"))
os.environ.setdefault("DATA_DIR", _TMP)
os.environ.setdefault("STORE", "memory")
os.environ.setdefault("EMBED_PROVIDER", "hash")

from app.ingest import market_sync                       # noqa: E402


class MarketSyncTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="mkt-sync-")
        self.src = Path(self.tmp.name) / "policy.db"
        self.dst = Path(self.tmp.name) / "market.duckdb"
        con = sqlite3.connect(self.src)
        con.execute("""create table etf_daily (
            id integer primary key, code varchar(8), trade_date date, close float)""")
        con.executemany("insert into etf_daily values (?,?,?,?)", [
            (1, "515880", "2026-12-09", 1.20),
            (2, "515880", "2026-12-10", 1.23),
            (3, "515880", "2026-12-11", 1.25),
        ])
        con.commit()
        con.close()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _add_rows(self, rows) -> None:
        con = sqlite3.connect(self.src)
        con.executemany("insert into etf_daily values (?,?,?,?)", rows)
        con.commit()
        con.close()

    def _count(self) -> int:
        import duckdb
        con = duckdb.connect(str(self.dst), read_only=True)
        try:
            return int(con.execute("select count(*) from etf_daily").fetchone()[0])
        finally:
            con.close()

    def test_backfill_creates_file_and_copies_all(self) -> None:
        res = market_sync.sync(tables=("etf_daily",), db=self.src, dst=self.dst)
        self.assertTrue(res["ok"])
        self.assertTrue(res["changed"])
        self.assertEqual(res["tables"]["etf_daily"]["inserted"], 3)
        self.assertEqual(self._count(), 3)
        self.assertTrue(self.dst.exists())
        self.assertFalse(Path(str(self.dst) + ".sync").exists())

    def test_incremental_only_appends_new_ids(self) -> None:
        market_sync.sync(tables=("etf_daily",), db=self.src, dst=self.dst)
        self._add_rows([(4, "515880", "2026-12-12", 1.26),
                        (5, "515880", "2026-12-15", 1.28)])
        res = market_sync.sync(tables=("etf_daily",), db=self.src, dst=self.dst)
        self.assertTrue(res["changed"])
        self.assertEqual(res["tables"]["etf_daily"]["inserted"], 2)
        self.assertEqual(self._count(), 5)

    def test_no_change_skips_rewrite(self) -> None:
        market_sync.sync(tables=("etf_daily",), db=self.src, dst=self.dst)
        before = self.dst.stat().st_mtime_ns
        res = market_sync.sync(tables=("etf_daily",), db=self.src, dst=self.dst)
        self.assertTrue(res["ok"])
        self.assertFalse(res["changed"])
        self.assertEqual(self.dst.stat().st_mtime_ns, before)
        self.assertEqual(self._count(), 3)

    def test_missing_source_is_reported(self) -> None:
        res = market_sync.sync(tables=("etf_daily",), db=Path(self.tmp.name) / "nope.db",
                               dst=self.dst)
        self.assertFalse(res["ok"])
        self.assertEqual(res["tables"], {})

    def test_absent_source_table_is_skipped(self) -> None:
        res = market_sync.sync(db=self.src, dst=self.dst)
        self.assertTrue(res["ok"])
        self.assertEqual(list(res["tables"]), ["etf_daily"])
        info = market_sync.status(db=self.src, dst=self.dst)
        self.assertTrue(info["exists"])
        daily = next(t for t in info["tables"] if t["table"] == "etf_daily")
        self.assertEqual(daily["rows"], 3)
        self.assertEqual(daily["pending"], 0)
        self.assertEqual(daily["last_date"], "2026-12-11")


if __name__ == "__main__":
    unittest.main(verbosity=2)
