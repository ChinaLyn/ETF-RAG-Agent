"""Week 4 Day 28：耐久队列回归（jobs / worker / report / eval）。

覆盖：

* 幂等入队（idem_key 永远同一 job；无 key 时同一 ref 只允许一条活跃任务）；
* claim 的 attempt/心跳/租约，退避重试，超过上限进死信，人工重投；
* 租约过期 recovery：还能重试就重排，超过上限判死；
* report handler：done+产物存在时跳过（不重复花 embedding 钱）；
  失败把 reports.status 打成 error；
* `build_report.persist(report_id=...)` 原地更新：重跑不产生第二份报告/资产/引用；
* eval handler 解析离线结果；API 幂等入队与死信重投。

容器内跑（临时 META_DB）：

    docker compose exec -e PYTHONPATH=/app api python tests/test_week4_durable.py
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TMP = tempfile.mkdtemp(prefix="durable-w4-")
# 强制临时库/数据目录：容器 .env 已设置 META_DB，setdefault 会静默落到生产库，
# setUpDb 的清表会误伤真实 reports/jobs（Day 28 回归时实际踩过）
os.environ["META_DB"] = str(Path(_TMP) / "meta.db")
os.environ["DATA_DIR"] = _TMP
os.environ["STORE"] = "memory"
os.environ["EMBED_PROVIDER"] = "hash"
os.environ.setdefault("DUCKDB_PATH", str(ROOT / "data/market.duckdb"))

from app.config import settings                          # noqa: E402
from app.ingest import meta                              # noqa: E402

try:
    import scripts.worker as worker                      # noqa: E402
except Exception:                                        # pragma: no cover
    worker = None


def setUpModule() -> None:
    # 双重保险：清表类测试只允许在临时目录下跑
    assert Path(settings.meta_db).resolve().is_relative_to(Path(_TMP).resolve()), \
        f"耐久测试必须使用临时库，拒绝在 {settings.meta_db} 上跑"
    meta.init_db()


def setUpDb() -> None:
    con = sqlite3.connect(settings.meta_db)
    try:
        con.execute("delete from jobs")
        con.execute("delete from report_citations")
        con.execute("delete from report_assets")
        con.execute("delete from reports")
        con.commit()
    finally:
        con.close()


def query(sql: str, args: tuple = ()) -> list[dict]:
    con = sqlite3.connect(settings.meta_db)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(sql, args).fetchall()]
    finally:
        con.close()


def exec_sql(sql: str, args: tuple = ()) -> None:
    con = sqlite3.connect(settings.meta_db)
    try:
        con.execute(sql, args)
        con.commit()
    finally:
        con.close()


@unittest.skipIf(worker is None, "worker 依赖不可用")
class JobQueueTests(unittest.TestCase):
    def setUp(self) -> None:
        setUpDb()

    def test_idem_key_always_same_job(self) -> None:
        a = meta.enqueue_job("extract", 1, idem_key="req-1")
        b = meta.enqueue_job("extract", 1, idem_key="req-1")
        self.assertIsNotNone(a)
        self.assertEqual(a, b)
        self.assertEqual(len(query("select * from jobs where idem_key='req-1'")), 1)

    def test_active_dedupe_without_key(self) -> None:
        a = meta.enqueue_job("extract", 2)
        self.assertIsNotNone(a)
        self.assertIsNone(meta.enqueue_job("extract", 2))
        meta.finish_job(a, "done")
        b = meta.enqueue_job("extract", 2)
        self.assertIsNotNone(b)
        self.assertNotEqual(a, b)

    def test_claim_sets_lease_and_attempt(self) -> None:
        jid = meta.enqueue_job("extract", 3)
        job = meta.claim_job("extract")
        self.assertEqual(job["id"], jid)
        row = query("select * from jobs where id=?", (jid,))[0]
        self.assertEqual(row["status"], "running")
        self.assertEqual(row["attempt"], 1)
        self.assertTrue(row["heartbeat_at"])
        self.assertIsNone(meta.claim_job("extract"))

    def test_fail_retries_then_dead_letter_and_requeue(self) -> None:
        jid = meta.enqueue_job("extract", 4)
        meta.claim_job("extract")
        self.assertEqual(meta.fail_job(jid, "boom", max_attempt=2, delay_s=0), "queued")
        self.assertEqual(query("select status from jobs where id=?", (jid,))[0]["status"],
                         "queued")
        meta.claim_job("extract")
        self.assertEqual(meta.fail_job(jid, "boom2", max_attempt=2), "failed")
        self.assertEqual(query("select status from jobs where id=?", (jid,))[0]["status"],
                         "failed")
        self.assertIn(jid, [j["id"] for j in meta.list_jobs(status="failed")])
        self.assertTrue(meta.requeue_job(jid))
        self.assertEqual(query("select status from jobs where id=?", (jid,))[0]["status"],
                         "queued")

    def test_backoff_blocks_claim_until_due(self) -> None:
        jid = meta.enqueue_job("extract", 5)
        meta.claim_job("extract")
        meta.fail_job(jid, "later", max_attempt=3, delay_s=120)
        self.assertIsNone(meta.claim_job("extract"))
        exec_sql("update jobs set run_after=datetime('now','-1 seconds') where id=?",
                 (jid,))
        self.assertIsNotNone(meta.claim_job("extract"))

    def test_reap_requeues_stale_running(self) -> None:
        jid = meta.enqueue_job("extract", 6)
        meta.claim_job("extract")
        exec_sql("update jobs set heartbeat_at=datetime('now','-10 minutes') where id=?",
                 (jid,))
        rec = meta.reap_stale_jobs(60, max_attempt=3)
        self.assertEqual(rec, {"requeued": 1, "dead": 0})
        self.assertEqual(query("select status from jobs where id=?", (jid,))[0]["status"],
                         "queued")

    def test_reap_dead_letters_exhausted(self) -> None:
        jid = meta.enqueue_job("extract", 7)
        meta.claim_job("extract")
        exec_sql("update jobs set attempt=3, heartbeat_at=datetime('now','-10 minutes')"
                 " where id=?", (jid,))
        rec = meta.reap_stale_jobs(60, max_attempt=3)
        self.assertEqual(rec, {"requeued": 0, "dead": 1})
        row = query("select * from jobs where id=?", (jid,))[0]
        self.assertEqual(row["status"], "failed")
        self.assertIn("dead", row["error"])

    def test_requeue_resets_attempt_when_asked(self) -> None:
        jid = meta.enqueue_job("extract", 8)
        meta.claim_job("extract")
        meta.finish_job(jid, "failed", error="boom")
        self.assertTrue(meta.requeue_job(jid, reset_attempt=True))
        row = query("select * from jobs where id=?", (jid,))[0]
        self.assertEqual(row["attempt"], 0)
        self.assertEqual(row["status"], "queued")

    def test_requeue_rejects_active(self) -> None:
        meta.enqueue_job("extract", 8)
        queued = query("select id from jobs where status='queued'")[0]["id"]
        self.assertFalse(meta.requeue_job(queued))


@unittest.skipIf(worker is None, "worker 依赖不可用")
class ReportRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        setUpDb()

    def _draft(self, *, out_name: str = "t1", status: str = "",
               params: dict | None = None) -> tuple[int, Path]:
        out_dir = Path(settings.data_dir) / "reports" / out_name
        out_dir.mkdir(parents=True, exist_ok=True)
        body = params if params is not None else {
            "code": "515880", "topic": "测试主题", "out": str(out_dir)}
        rid = meta.create_report_draft("etf-research-report", f"草稿{out_name}", body,
                                       output_path=str(out_dir / "report.html"))
        if status:
            meta.update_report_status(rid, status,
                                      output_path=str(out_dir / "report.html"))
        return rid, out_dir

    def _claim(self, rid: int) -> dict:
        meta.enqueue_job("report", rid, ref_table="reports")
        return meta.claim_job("report")

    def test_skip_when_done_and_output_exists(self) -> None:
        rid, out = self._draft()
        (out / "report.html").write_text("<html/>", encoding="utf-8")
        meta.update_report_status(rid, "done", output_path=str(out / "report.html"))
        job = self._claim(rid)
        with mock.patch.object(worker, "_run_cmd") as run:
            res = worker.run_report(job)
        run.assert_not_called()
        self.assertEqual(res["skipped"], "already done")

    def test_run_build_with_report_id(self) -> None:
        rid, out = self._draft(status="draft")

        def fake(cmd: list[str], _job_id: int) -> str:
            self.assertIn("--report-id", cmd)
            self.assertEqual(cmd[cmd.index("--report-id") + 1], str(rid))
            self.assertIn("--persist", cmd)
            (out / "report.html").write_text("<html/>", encoding="utf-8")
            return ""

        job = self._claim(rid)
        with mock.patch.object(worker, "_run_cmd", side_effect=fake):
            res = worker.run_report(job)
        self.assertEqual(res["report_id"], rid)
        rep = meta.get_report(rid)
        self.assertEqual(rep["status"], "done")
        self.assertTrue(Path(rep["output_path"]).is_file())

    def test_failure_marks_report_error(self) -> None:
        rid, _ = self._draft(out_name="t3")
        job = self._claim(rid)
        with mock.patch.object(worker, "_run_cmd",
                               side_effect=RuntimeError("子进程挂了")):
            with self.assertRaises(RuntimeError):
                worker.run_report(job)
        rep = meta.get_report(rid)
        self.assertEqual(rep["status"], "error")
        self.assertIn("子进程挂了", rep["error"])

    def test_missing_code_is_rejected(self) -> None:
        rid, _ = self._draft(out_name="t4", params={"out": str(
            Path(settings.data_dir) / "reports/t4")})
        job = self._claim(rid)
        with self.assertRaises(ValueError):
            worker.run_report(job)


class ReportPersistIdempotencyTests(unittest.TestCase):
    """真实产物上重跑 persist：报告/资产/引用行数不翻倍。"""

    DATA = ROOT / "data/reports/515880"

    def setUp(self) -> None:
        setUpDb()

    @unittest.skipUnless((DATA / "facts.json").is_file()
                         and (DATA / "models.json").is_file()
                         and (DATA / "evidence.json").is_file(),
                         "需要 data/reports/515880 的产物做幂等回归")
    def test_persist_twice_keeps_row_counts(self) -> None:
        sys.path.insert(0, str(ROOT / "scripts/report"))
        import build_report                                  # noqa: PLC0415

        facts = json.loads((self.DATA / "facts.json").read_text(encoding="utf-8"))
        models = json.loads((self.DATA / "models.json").read_text(encoding="utf-8"))
        evidence = json.loads((self.DATA / "evidence.json").read_text(encoding="utf-8"))
        rid = meta.create_report_draft("etf-research-report", "幂等测试",
                                       {"code": "515880"},
                                       output_path=str(self.DATA / "report.html"))
        args = (facts, models, evidence, {}, self.DATA,
                self.DATA / "report.html", self.DATA / "report.md")
        build_report.persist(*args, report_id=rid)
        first = (query("select count(*) n from report_assets where report_id=?",
                       (rid,))[0]["n"],
                 query("select count(*) n from report_citations where report_id=?",
                       (rid,))[0]["n"])
        build_report.persist(*args, report_id=rid)
        second = (query("select count(*) n from report_assets where report_id=?",
                        (rid,))[0]["n"],
                  query("select count(*) n from report_citations where report_id=?",
                        (rid,))[0]["n"])
        self.assertGreater(first[0], 0)
        self.assertEqual(first, second, "重跑 persist 不应重复写资产/引用")
        self.assertEqual(len(query("select * from reports where id=?", (rid,))), 1)


@unittest.skipIf(worker is None, "worker 依赖不可用")
class EvalRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        setUpDb()

    def test_eval_parses_offline_summary(self) -> None:
        jid = meta.enqueue_job("eval", 0, ref_table="eval",
                               payload={"limit": 3}, idem_key="eval-k")
        job = meta.claim_job("eval")

        def fake(cmd: list[str], _job_id: int) -> str:
            self.assertIn("--limit", cmd)
            out = Path(cmd[cmd.index("--out") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({
                "cases": 3, "mode": "offline",
                "offline": {"case_pass": 0.667}}), encoding="utf-8")
            return ""

        with mock.patch.object(worker, "_run_cmd", side_effect=fake):
            res = worker.run_eval(job)
        self.assertEqual(res["case_pass"], 0.667)
        self.assertEqual(res["cases"], 3)
        self.assertTrue(res["out"].endswith(f"job-{jid}.json"))

    def test_enqueue_eval_active_dedupe(self) -> None:
        meta.enqueue_job("eval", 0, ref_table="eval", payload={"limit": 0})
        self.assertIsNone(meta.enqueue_job("eval", 0, ref_table="eval",
                                           payload={"limit": 0}))


class ApiJobTests(unittest.TestCase):
    def setUp(self) -> None:
        setUpDb()
        try:
            from fastapi.testclient import TestClient   # noqa: PLC0415
        except Exception:                              # pragma: no cover
            self.skipTest("httpx/TestClient 不可用")
        from app.api import server                     # noqa: PLC0415
        self.server = server
        self.client = TestClient(server.app)

    def test_eval_enqueue_is_idempotent(self) -> None:
        with mock.patch.object(settings, "trace_enabled", False):
            r1 = self.client.post("/eval/jobs", json={"limit": 2, "idem_key": "api-k"})
            r2 = self.client.post("/eval/jobs", json={"limit": 2, "idem_key": "api-k"})
            self.assertEqual(r1.status_code, 200, r1.text)
            self.assertEqual(r1.json()["job_id"], r2.json()["job_id"])
            self.assertEqual(len(query("select * from jobs where idem_key='api-k'")), 1)
            # 不带 key 的第二次请求撞活跃任务：deduped=True，同一条 job
            r3 = self.client.post("/eval/jobs", json={"limit": 2})
            self.assertTrue(r3.json()["deduped"])
            self.assertEqual(r3.json()["job_id"], r1.json()["job_id"])

    def test_jobs_list_detail_and_404(self) -> None:
        jid = meta.enqueue_job("extract", 9)
        with mock.patch.object(settings, "trace_enabled", False):
            data = self.client.get("/jobs").json()
            detail = self.client.get(f"/jobs/{jid}")
            missing = self.client.get("/jobs/999999")
        self.assertIn("stats", data)
        self.assertTrue(any(j["id"] == jid for j in data["items"]))
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()["kind"], "extract")
        self.assertEqual(missing.status_code, 404)

    def test_retry_only_dead_letters(self) -> None:
        jid = meta.enqueue_job("extract", 10)
        with mock.patch.object(settings, "trace_enabled", False):
            self.assertEqual(self.client.post(f"/jobs/{jid}/retry").status_code, 409)
            meta.finish_job(jid, "failed", error="boom")
            ok = self.client.post(f"/jobs/{jid}/retry")
        self.assertEqual(ok.status_code, 200, ok.text)
        self.assertEqual(query("select status from jobs where id=?", (jid,))[0]["status"],
                         "queued")

    def test_report_build_dedupes(self) -> None:
        rid = meta.create_report_draft("etf-research-report", "入队测试",
                                       {"code": "515880", "out": str(
                                           Path(settings.data_dir) / "reports/rb")})
        with mock.patch.object(settings, "trace_enabled", False):
            r1 = self.client.post(f"/reports/{rid}/build")
            r2 = self.client.post(f"/reports/{rid}/build")
        self.assertEqual(r1.status_code, 200, r1.text)
        self.assertEqual(r1.json()["job_id"], r2.json()["job_id"])
        self.assertTrue(r2.json()["deduped"])


def main() -> int:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for case in (JobQueueTests, ReportRunnerTests, ReportPersistIdempotencyTests,
                 EvalRunnerTests, ApiJobTests):
        suite.addTests(loader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
