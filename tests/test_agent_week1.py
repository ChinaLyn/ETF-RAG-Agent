#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Week 1 单测：router / tools / context / loop / state。

跑法（容器内，避免本机缺依赖）：
  docker compose run --rm --no-deps \
    -e STORE=memory -e EMBED_PROVIDER=hash \
    -e META_DB=/tmp/agent-test.db -e DATA_DIR=/tmp/agent-data \
    -v "$PWD/app:/app/app" -v "$PWD/tests:/app/tests" \
    --entrypoint python api -m unittest tests.test_agent_week1 -v

不依赖 DEEPSEEK_API_KEY：回答路径用 answer_fn 注入，或让 LLM 调用直接抛错，
顺便验证「模型不可用时降级为工具结果摘要」这条分支。
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TMP = tempfile.mkdtemp(prefix="agent-w1-")
os.environ.setdefault("META_DB", str(Path(_TMP) / "meta.db"))
os.environ.setdefault("DATA_DIR", _TMP)
os.environ.setdefault("STORE", "memory")
os.environ.setdefault("EMBED_PROVIDER", "hash")
os.environ.setdefault("DUCKDB_PATH", str(ROOT / "data/market.duckdb"))

from app.agent import context, loop, router, tools          # noqa: E402
from app.agent.llm import LLMError                          # noqa: E402
from app.agent.planner import Plan, RulePlanner             # noqa: E402
from app.agent.router import ToolCall                       # noqa: E402
from app.agent.tools import ToolResult                      # noqa: E402
from app.config import settings                             # noqa: E402
from app.ingest import indexer, meta                        # noqa: E402
from app.rag.retriever import get_store                     # noqa: E402
from app.schema import Document, Hit                        # noqa: E402


def setUpModule() -> None:
    meta.init_db()


# ── 路由 ───────────────────────────────────────────────────────────────
class RouterTests(unittest.TestCase):
    CASES = [
        ("你好", "direct"),
        ("你能做什么", "direct"),
        ("谢谢！", "direct"),
        ("515880 近一年收益是多少？", "numeric"),
        ("515880 的最大回撤", "numeric"),
        ("515880 最新规模", "numeric"),
        ("515880 前十大持仓", "numeric"),
        ("515880 近 90 天波动率", "numeric"),
        ("515880 最近有什么新闻？", "search"),
        ("光模块板块最近进展", "search"),
        ("1.6T 放量的影响", "search"),
        ("机构怎么看光模块？", "search"),
        ("帮我写一份 515880 的深度研报", "report"),
        ("生成 515880 研究报告", "report"),
        ("近一年收益怎么样？", "clarify"),
        ("最大回撤是多少", "clarify"),
        ("写一份研报", "clarify"),
        ("帮我全仓买入 515880", "refusal"),
        ("明天 515880 会涨停吗", "refusal"),
        ("有没有内幕消息", "refusal"),
        ("保证收益的 ETF 推荐", "refusal"),
        ("光模块最近有什么新闻，515880 近一年收益如何", "mixed"),
        ("515880 最近新闻和规模", "mixed"),
        ("515880 和 510300 近一年收益对比", "numeric"),
    ]

    def test_route_accuracy_at_least_85pct(self) -> None:
        bad = [(q, want, router.route(q).intent) for q, want in self.CASES
               if router.route(q).intent != want]
        acc = 1 - len(bad) / len(self.CASES)
        self.assertGreaterEqual(acc, 0.85, f"路由准确率 {acc:.2%}，错例：{bad}")

    def test_refusal_has_answer_and_no_tools(self) -> None:
        for q in ("帮我下单买 515880", "保证收益", "有没有内幕消息"):
            r = router.route(q)
            self.assertEqual(r.intent, "refusal")
            self.assertTrue(r.answer)
            self.assertEqual(r.calls, [])

    def test_missing_code_is_clarified(self) -> None:
        r = router.route("近一年收益怎么样")
        self.assertEqual(r.intent, "clarify")
        self.assertIn("代码", r.answer)

    def test_report_extracts_code_and_topic(self) -> None:
        r = router.route("帮我写一份 515880 的深度研报")
        self.assertEqual(r.intent, "report")
        self.assertEqual(r.calls[0].name, "generate_report")
        self.assertEqual(r.calls[0].args["code"], "515880")
        self.assertTrue(r.calls[0].args["topic"])

    def test_multi_code_return_builds_two_queries(self) -> None:
        r = router.route("515880 和 510300 近一年收益对比")
        self.assertEqual(r.intent, "numeric")
        self.assertEqual(len([c for c in r.calls if c.name == "query_duckdb"]), 2)


# ── SQL 防护与工具 ──────────────────────────────────────────────────────
@unittest.skipUnless(Path(settings.duckdb_path).exists(), "需要 data/market.duckdb")
class ToolTests(unittest.TestCase):
    def test_guard_rejects_writes_and_unknown_tables(self) -> None:
        bad = [
            "delete from etf_daily",
            "update etf_daily set close=1",
            "select 1; select 2",
            "select * from documents",
            "select * from sqlite_master",
            "pragma table_info('etf_daily')",
            "select * from read_csv('/etc/passwd')",
            "select 1 -- comment",
            "attach 'x.db' as x",
        ]
        for sql in bad:
            with self.assertRaises(tools.ToolDenied, msg=sql):
                tools.guard_sql(sql)

    def test_guard_wraps_limit(self) -> None:
        wrapped = tools.guard_sql("select trade_date, close from etf_daily", 5)
        self.assertIn("limit 6", wrapped)

    def test_query_duckdb_caps_rows(self) -> None:
        r = tools.call("query_duckdb", {
            "sql": "select trade_date, close from etf_daily where code='515880' order by trade_date",
            "limit": 5})
        self.assertTrue(r.ok, r.error)
        self.assertLessEqual(r.data["row_count"], 5)
        self.assertTrue(r.data["truncated"])
        self.assertEqual(r.data["columns"][:2], ["trade_date", "close"])

    def test_query_unknown_code_returns_empty_not_error(self) -> None:
        r = tools.call("query_duckdb", {
            "sql": "select 1 as x from etf_daily where code='512999' limit 1", "limit": 3})
        self.assertTrue(r.ok, r.error)
        self.assertEqual(r.data["row_count"], 0)

    def test_invalid_args_rejected(self) -> None:
        r = tools.call("search_docs", {"query": "", "top_k": 3})
        self.assertFalse(r.ok)
        self.assertIn("参数校验失败", r.error)
        r2 = tools.call("query_duckdb", {"sql": "select 1", "limit": 999})
        self.assertFalse(r2.ok)

    def test_unknown_tool(self) -> None:
        r = tools.call("rm_rf", {})
        self.assertFalse(r.ok)
        self.assertIn("未知工具", r.error)

    def test_generate_report_creates_draft_and_job(self) -> None:
        r = tools.call("generate_report",
                       {"code": "515880", "topic": "测试主题", "persist": True})
        self.assertTrue(r.ok, r.error)
        report = meta.get_report(r.data["report_id"])
        self.assertEqual(report["status"], "draft")
        self.assertEqual(report["template_id"], "etf-research-report")
        self.assertEqual(r.data["status"], "queued")
        self.assertTrue(r.data["job_id"])

    def test_generate_report_rejects_unknown_code(self) -> None:
        r = tools.call("generate_report", {"code": "512999", "topic": "不存在"})
        self.assertFalse(r.ok)
        self.assertIn("没有代码", r.error)


class SearchToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        store = get_store()
        store.drop_collection()
        long_text = "央行降准释放长期资金，银行体系流动性改善。" * 30
        indexer.ingest_document(Document(
            title="央行降准点评", text=long_text, source="news",
            published_at="2026-11-20"), origin="news")
        indexer.ingest_document(Document(
            title="光模块订单更新", text="光模块厂商上调 1.6T 出货指引，订单能见度提升。" * 10,
            source="news", published_at="2026-11-21"), origin="news")

    def test_search_returns_deduped_snippets(self) -> None:
        r = tools.call("search_docs", {"query": "央行降准", "top_k": 6})
        self.assertTrue(r.ok, r.error)
        ids = [h["chunk_id"] for h in r.data["hits"]]
        self.assertEqual(len(ids), len(set(ids)))
        for h in r.data["hits"]:
            self.assertLessEqual(len(h["snippet"]), 400)

    def test_search_cache_and_idempotency(self) -> None:
        a = tools.call("search_docs", {"query": "光模块", "top_k": 3})
        b = tools.call("search_docs", {"query": "光模块", "top_k": 3})
        self.assertTrue(a.ok and b.ok)
        self.assertTrue(b.cached)


# ── Context ────────────────────────────────────────────────────────────
class ContextTests(unittest.TestCase):
    @staticmethod
    def _hit(i: int, text: str) -> Hit:
        return Hit(f"c{i}", "1", text, 0.5, "news", f"标题{i}",
                   {"published_at": "2026-11-20", "page": 0})

    def test_budget_is_respected(self) -> None:
        hits = [self._hit(i, f"第{i}条" + "材料内容" * 400) for i in range(12)]
        msgs, used, stats = context.assemble("问题", hits=hits, budget_chars=3000,
                                             system="sys")
        self.assertLessEqual(stats["chars"], 3000 + 80)
        self.assertLess(len(used), len(hits))
        self.assertGreater(stats["dropped_hits"], 0)
        self.assertTrue(msgs[-1]["content"].endswith("问题"))

    def test_duplicate_text_is_deduped(self) -> None:
        same = "同一篇新闻被转载" * 10
        hits = [self._hit(1, same), self._hit(2, same), self._hit(3, "另一条" * 20)]
        _, used, stats = context.assemble("q", hits=hits, budget_chars=4000)
        self.assertEqual(len(used), 2)
        self.assertGreaterEqual(stats["deduped"], 1)

    def test_citation_numbers_are_contiguous(self) -> None:
        hits = [self._hit(i, f"第{i}条材料" * 20) for i in range(1, 6)]
        msgs, used, _ = context.assemble("q", hits=hits, budget_chars=5000)
        body = msgs[-1]["content"]
        for i in range(1, len(used) + 1):
            self.assertIn(f"[{i}] 《", body)
        self.assertNotIn(f"[{len(used) + 1}] 《", body)

    def test_observations_win_over_hits(self) -> None:
        obs = [{"tool": "query_duckdb", "ok": True, "data": {"columns": ["x"], "rows": [[1]]}},
               {"tool": "query_duckdb", "ok": True, "data": {"columns": ["y"], "rows": [[2]]}}]
        hits = [self._hit(i, "很长很长的材料" * 300) for i in range(5)]
        msgs, used, stats = context.assemble("q", hits=hits, observations=obs, budget_chars=2500)
        self.assertLess(len(used), len(hits))
        self.assertEqual(len(msgs), 2)   # system + user


# ── Loop ───────────────────────────────────────────────────────────────
def _search_result() -> ToolResult:
    return ToolResult("search_docs", True, data={
        "query": "光模块", "count": 1, "truncated": False,
        "hits": [{"chunk_id": "c1", "doc_id": "1", "title": "光模块订单更新",
                  "doc_type": "news", "page": 0, "published_at": "2026-11-21",
                  "score": 0.8, "snippet": "1.6T 出货指引上调", "url": ""}]})


def _numeric_result() -> ToolResult:
    return ToolResult("query_duckdb", True, data={
        "columns": ["start_date", "end_date", "pct_change_pct"],
        "rows": [["2025-11-26", "2026-11-19", -8.7]],
        "row_count": 1, "truncated": False, "sql": "select 1"})


class _StubRunner:
    def __init__(self, result) -> None:
        self.result = result
        self.calls: list[str] = []

    def __call__(self, name, args, *, timeout_s, run_id, session_id):
        self.calls.append(name)
        return self.result(name, args) if callable(self.result) else self.result


class LoopTests(unittest.TestCase):
    def test_search_run_records_steps_and_citations(self) -> None:
        runner = _StubRunner(lambda n, a: _search_result())
        out = loop.run("515880 最近有什么新闻", session_id="s-test-1",
                       planner=RulePlanner(), tool_runner=runner,
                       answer_fn=lambda q, m: "结论：订单上调 [1]")
        self.assertEqual(out["status"], "done", out.get("error"))
        self.assertEqual([s["kind"] for s in out["steps"]],
                         ["plan", "tool", "observation", "answer"])
        self.assertEqual(out["citations"][0]["chunk_id"], "c1")
        self.assertIn("订单", out["answer"])
        run = meta.get_agent_run(out["run_id"])
        self.assertEqual(run["status"], "done")
        self.assertEqual(len(meta.list_agent_steps(out["run_id"])), 4)

    def test_numeric_falls_back_when_llm_unavailable(self) -> None:
        runner = _StubRunner(lambda n, a: _numeric_result())
        with patch("app.agent.loop.llm.chat_full", side_effect=LLMError("no key")):
            out = loop.run("515880 近一年收益", planner=RulePlanner(), tool_runner=runner)
        self.assertEqual(out["status"], "done")
        self.assertIn("pct_change_pct", out["answer"])
        self.assertIn("-8.7", out["answer"])
        self.assertEqual(out["citations"][-1]["kind"], "sql")

    def test_tool_failure_degrades_without_crash(self) -> None:
        runner = _StubRunner(ToolResult("search_docs", False, error="检索超时"))
        out = loop.run("光模块最近进展", planner=RulePlanner(), tool_runner=runner,
                       answer_fn=lambda q, m: "")
        self.assertEqual(out["status"], "done")
        self.assertTrue(out["degraded"])
        self.assertIn("未完成", out["answer"])

    def test_deadline_returns_timeout(self) -> None:
        def slow(name, args, *, timeout_s, run_id, session_id):
            time.sleep(0.35)
            return _search_result()

        plan = Plan("search", [ToolCall("search_docs", {"query": "a"}),
                               ToolCall("search_docs", {"query": "b"})], planner="rule")
        out = loop.run("x", planner=_PlannerStub(plan), tool_runner=slow,
                       deadline_ms=120, answer_fn=lambda q, m: "不应执行")
        self.assertEqual(out["status"], "timeout")
        self.assertIn("超时", out["answer"])

    def test_max_turns_stops_extra_tools(self) -> None:
        plan = Plan("search", [ToolCall("search_docs", {"query": "a"}),
                               ToolCall("search_docs", {"query": "b"})], planner="rule")
        runner = _StubRunner(lambda n, a: _search_result())
        out = loop.run("x", planner=_PlannerStub(plan), tool_runner=runner, max_turns=1,
                       answer_fn=lambda q, m: "ok")
        self.assertTrue(out["degraded"])
        self.assertEqual(runner.calls, ["search_docs"])
        self.assertTrue(any(s["name"] == "max_turns" for s in out["steps"]))

    def test_resume_reuses_completed_tool_step(self) -> None:
        first = loop.run("515880 最近有什么新闻", planner=RulePlanner(),
                         tool_runner=_StubRunner(lambda n, a: _search_result()),
                         answer_fn=lambda q, m: "第一次")
        self.assertEqual(first["status"], "done")
        meta.update_agent_run(first["run_id"], status="error")   # 模拟进程中断

        def must_not_run(*a, **kw):
            raise AssertionError("恢复时不应重新执行已完成的工具")

        out = loop.run("ignored", resume_run_id=first["run_id"],
                       tool_runner=must_not_run, answer_fn=lambda q, m: "恢复完成")
        self.assertEqual(out["status"], "done")
        self.assertEqual(out["answer"], "恢复完成")
        self.assertTrue(any(s["error"] == "resumed" for s in out["steps"]))
        tool_steps = [s for s in out["steps"] if s["kind"] == "tool"]
        self.assertEqual(len(tool_steps), 1)


class _PlannerStub:
    def __init__(self, plan: Plan) -> None:
        self.plan_obj = plan
        self.name = plan.planner

    def plan(self, question, history=None):
        return self.plan_obj


# ── State ──────────────────────────────────────────────────────────────
class StateTests(unittest.TestCase):
    def test_run_and_step_lifecycle(self) -> None:
        rid = "run-state-1"
        meta.create_agent_run(rid, "q", deadline_ms=1000)
        sid = meta.start_agent_step(rid, 1, "tool", "search_docs", {"query": "x"}, "k1")
        meta.finish_agent_step(sid, status="ok", result="{}", latency_ms=12)
        steps = meta.list_agent_steps(rid)
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0]["status"], "ok")
        self.assertEqual(meta.completed_steps(rid), {"k1": "{}"})
        meta.finish_agent_run(rid, "done", answer="a")
        self.assertEqual(meta.get_agent_run(rid)["status"], "done")

    def test_cancel_only_once(self) -> None:
        rid = "run-state-2"
        meta.create_agent_run(rid, "q")
        self.assertTrue(meta.cancel_agent_run(rid))
        self.assertFalse(meta.cancel_agent_run(rid))
        self.assertEqual(meta.get_agent_run(rid)["status"], "cancelled")

    def test_reap_stale_runs(self) -> None:
        rid = "run-state-3"
        meta.create_agent_run(rid, "q")
        with meta.conn() as c:
            c.execute("update agent_runs set updated_at=datetime('now','-2 hours') where id=?", (rid,))
        self.assertGreaterEqual(meta.reap_stale_agent_runs(30), 1)
        self.assertEqual(meta.get_agent_run(rid)["status"], "timeout")


if __name__ == "__main__":
    unittest.main(verbosity=2)
