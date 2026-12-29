#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运行台事件流 + 写操作两段式审批的单测。

覆盖：
1. EventBus：seq 连续、after_seq 补播、多订阅者、退订、历史上限；
2. loop 事件序列：run.started → step.* → run.answer → run.finished，
   且 on_event 回调与总线看到的事件一致；
3. 两段式审批：读工具先跑、写工具前停（awaiting_approval），
   resume(approval=True) 放行且读工具不重复执行；
4. 拒绝：resume(approval=False) 跳过写工具、降级为普通回答、时间线留 skipped；
5. resume 未带审批结果时报错；审批开关固化在 run.meta（不受当前配置影响）；
6. /agent/runs 的 session 过滤（meta.list_agent_runs）。

跑法（容器内，避免本机缺依赖）：
  docker compose run --rm --no-deps \
    -e STORE=memory -e EMBED_PROVIDER=hash \
    --entrypoint python api tests/test_agent_events.py -v
"""
from __future__ import annotations

import os
import queue
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TMP = tempfile.mkdtemp(prefix="agent-evt-")
os.environ.setdefault("META_DB", str(Path(_TMP) / "meta.db"))
os.environ.setdefault("DATA_DIR", _TMP)
os.environ.setdefault("STORE", "memory")
os.environ.setdefault("EMBED_PROVIDER", "hash")
os.environ.setdefault("DUCKDB_PATH", str(ROOT / "data/market.duckdb"))

from app.agent import events, loop                     # noqa: E402
from app.agent.router import ToolCall                  # noqa: E402
from app.agent.tools import ToolResult                 # noqa: E402
from app.ingest import meta                            # noqa: E402


def setUpModule() -> None:
    meta.init_db()


# ── 假依赖 ─────────────────────────────────────────────────────────────
def fake_plan(intent: str, calls=(), answer: str = ""):
    class Plan:
        planner = "fake"
        usage: dict = {}

        def __init__(self) -> None:
            self.intent = intent
            self.answer = answer
            self.calls = [ToolCall(n, a) for n, a in calls]

        def to_dict(self) -> dict:
            return {"intent": self.intent, "answer": self.answer, "reason": "",
                    "planner": "fake",
                    "calls": [{"name": c.name, "args": c.args} for c in self.calls]}
    return Plan()


class FakePlanner:
    name = "fake"

    def __init__(self, plan) -> None:
        self._plan = plan

    def plan(self, question: str):
        return self._plan


def _hits_data(n: int = 2) -> dict:
    return {"hits": [{"chunk_id": f"c{i + 1}", "doc_id": "",
                      "snippet": f"材料{i + 1}", "score": 0.9 - i * 0.1,
                      "doc_type": "text", "title": f"测试标题{i + 1}",
                      "page": 1, "published_at": "2026-12-01", "url": ""}
                     for i in range(n)],
            "sufficient": True}


def counting_runner(counts: dict):
    def runner(name, args, *, timeout_s, run_id, session_id):
        counts[name] = counts.get(name, 0) + 1
        if name == "search_docs":
            return ToolResult(name=name, ok=True, data=_hits_data(2))
        return ToolResult(name=name, ok=True,
                          data={"report_id": 7, "job_id": 9, "title": "测试研报",
                                "output_path": "/tmp/r.html", "command": "python x",
                                "note": "草稿"})
    return runner


def _run_events(run_id: str) -> list[dict]:
    return [e for e in events.bus.history(run_id)]


# ── EventBus ───────────────────────────────────────────────────────────
class EventBusTests(unittest.TestCase):
    def setUp(self) -> None:
        events.bus.clear()

    def test_seq_backfill_and_follow(self) -> None:
        events.bus.publish("run-x", "a", {"n": 1})
        events.bus.publish("run-x", "b", {"n": 2})
        backlog, q = events.bus.subscribe("run-x", after_seq=1)
        self.assertEqual([e["type"] for e in backlog], ["b"])
        events.bus.publish("run-x", "c", {})
        ev = q.get(timeout=1)
        self.assertEqual((ev["type"], ev["seq"]), ("c", 3))
        events.bus.unsubscribe("run-x", q)
        events.bus.publish("run-x", "d", {})
        with self.assertRaises(queue.Empty):
            q.get(timeout=0.2)
        self.assertEqual([e["seq"] for e in events.bus.history("run-x")], [1, 2, 3, 4])

    def test_multi_subscribers_same_events(self) -> None:
        _, q1 = events.bus.subscribe("run-y")
        _, q2 = events.bus.subscribe("run-y")
        events.bus.publish("run-y", "run.started", {})
        self.assertEqual(q1.get(timeout=1)["seq"], 1)
        self.assertEqual(q2.get(timeout=1)["seq"], 1)

    def test_history_cap(self) -> None:
        for i in range(events.MAX_EVENTS_PER_RUN + 20):
            events.bus.publish("run-z", "step.finished", {"i": i})
        hist = events.bus.history("run-z")
        self.assertEqual(len(hist), events.MAX_EVENTS_PER_RUN)
        self.assertEqual(hist[-1]["seq"], events.MAX_EVENTS_PER_RUN + 20)


# ── loop：正常 run 的事件序列 ──────────────────────────────────────────
class LoopEventTests(unittest.TestCase):
    def setUp(self) -> None:
        events.bus.clear()

    def test_direct_run_emits_ordered_events(self) -> None:
        plan = fake_plan("direct", (), answer="你好，有什么可以帮你？")
        seen: list[dict] = []
        out = loop.run("你好", session_id="s-evt-direct",
                       planner=FakePlanner(plan),
                       require_approval=False, on_event=seen.append)
        self.assertEqual(out["status"], "done")
        hist = _run_events(out["run_id"])
        self.assertEqual(hist[0]["type"], events.RUN_STARTED)
        self.assertEqual(hist[-1]["type"], events.RUN_FINISHED)
        self.assertEqual(hist[-2]["type"], events.RUN_ANSWER)
        self.assertEqual(hist[-1]["data"]["status"], "done")
        self.assertEqual([e["seq"] for e in hist], list(range(1, len(hist) + 1)))
        # 回调与总线看到同一批事件（同 run）
        self.assertEqual([e["seq"] for e in seen if e["run_id"] == out["run_id"]],
                         [e["seq"] for e in hist])
        # plan / answer 都有 started+finished 成对事件
        started = [e for e in hist if e["type"] == events.STEP_STARTED]
        finished = [e for e in hist if e["type"] == events.STEP_FINISHED]
        self.assertEqual(len(started), len(finished))
        self.assertTrue(any(e["data"]["kind"] == "plan" for e in started))
        self.assertTrue(any(e["data"]["kind"] == "answer" for e in finished))

    def test_tool_run_emits_step_events(self) -> None:
        plan = fake_plan("search", [("search_docs", {"query": "光模块", "top_k": 2})])
        out = loop.run("光模块最近进展", session_id="s-evt-tool",
                       planner=FakePlanner(plan),
                       tool_runner=counting_runner({}),
                       require_approval=False,
                       answer_fn=lambda q, m: "按材料整理的回答")
        self.assertEqual(out["status"], "done")
        hist = _run_events(out["run_id"])
        kinds = [(e["data"].get("kind"), e["data"].get("name"))
                 for e in hist if e["type"] == events.STEP_FINISHED]
        self.assertIn(("tool", "search_docs"), kinds)
        self.assertIn(("answer", "search"), kinds)


# ── loop：写操作两段式审批 ─────────────────────────────────────────────
class ApprovalTests(unittest.TestCase):
    def setUp(self) -> None:
        events.bus.clear()

    def _pending_run(self, calls, sid: str) -> tuple[dict, dict]:
        counts: dict = {}
        plan = fake_plan("report", calls)
        out = loop.run("写一份 515880 研报", session_id=sid,
                       planner=FakePlanner(plan),
                       tool_runner=counting_runner(counts),
                       require_approval=True)
        return out, counts

    def _assert_approval_closed(self, run_id: str, status: str) -> None:
        """resume 后 approval 步骤只一条、已结束，且同 seq 的 started/finished 成对。"""
        steps = [s for s in meta.list_agent_steps(run_id)
                 if s["kind"] == "plan" and s["name"] == "approval"]
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0]["status"], status)
        seq = steps[0]["seq"]
        types = [e["type"] for e in _run_events(run_id) if e["data"].get("seq") == seq]
        self.assertEqual(types, [events.STEP_STARTED, events.STEP_FINISHED])

    def test_write_tool_pauses_before_execution(self) -> None:
        out, counts = self._pending_run(
            [("generate_report", {"code": "515880", "topic": "测试"})], "s-evt-await")
        self.assertEqual(out["status"], "awaiting_approval")
        self.assertEqual(counts, {})                      # 写工具没执行
        self.assertEqual(out["pending_calls"][0]["name"], "generate_report")
        row = meta.get_agent_run(out["run_id"])
        self.assertEqual(row["status"], "awaiting_approval")
        self.assertIsNone(row["finished_at"])
        self.assertTrue(row["meta"].count("require_approval"))
        hist = _run_events(out["run_id"])
        awaiting = [e for e in hist if e["type"] == events.RUN_AWAITING]
        self.assertEqual(len(awaiting), 1)
        self.assertEqual(awaiting[0]["data"]["calls"][0]["name"], "generate_report")
        # 没有 assistant 消息（运行还没结束）
        msgs = meta.recent_messages("s-evt-await", 10)
        self.assertFalse(any(m["role"] == "assistant" for m in msgs))

    def test_approve_resumes_and_runs_write_tool(self) -> None:
        out, counts = self._pending_run(
            [("generate_report", {"code": "515880", "topic": "测试"})], "s-evt-approve")
        counts2: dict = {}
        out2 = loop.run("", resume_run_id=out["run_id"], approval=True,
                        planner=FakePlanner(fake_plan("report", ())),
                        tool_runner=counting_runner(counts2))
        self.assertEqual(out2["status"], "done")
        self.assertEqual(counts2.get("generate_report"), 1)
        self.assertIn("已创建研报草稿", out2["answer"])
        self.assertEqual(meta.get_agent_run(out["run_id"])["status"], "done")
        hist = _run_events(out["run_id"])
        self.assertEqual(hist[-1]["type"], events.RUN_FINISHED)
        self.assertEqual(hist[-1]["data"]["status"], "done")
        self._assert_approval_closed(out["run_id"], "ok")

    def test_reject_skips_write_tool(self) -> None:
        out, counts = self._pending_run(
            [("generate_report", {"code": "515880", "topic": "测试"})], "s-evt-reject")
        out2 = loop.run("", resume_run_id=out["run_id"], approval=False,
                        planner=FakePlanner(fake_plan("report", ())),
                        tool_runner=counting_runner(counts))
        self.assertEqual(out2["status"], "done")
        self.assertEqual(counts, {})                      # 始终没执行
        self.assertIn("跳过报告生成", out2["answer"])
        steps = meta.list_agent_steps(out["run_id"])
        self.assertTrue(any(s["kind"] == "tool" and s["name"] == "generate_report"
                            and s["status"] == "skipped" for s in steps))
        self._assert_approval_closed(out["run_id"], "skipped")

    def test_resume_without_approval_raises(self) -> None:
        out, _ = self._pending_run(
            [("generate_report", {"code": "515880", "topic": "测试"})], "s-evt-noappr")
        with self.assertRaises(ValueError):
            loop.run("", resume_run_id=out["run_id"],
                     planner=FakePlanner(fake_plan("report", ())),
                     tool_runner=counting_runner({}))

    def test_read_tool_runs_before_pause_and_not_repeated(self) -> None:
        calls = [("search_docs", {"query": "光模块", "top_k": 2}),
                 ("generate_report", {"code": "515880", "topic": "测试"})]
        sid = "s-evt-read"
        counts: dict = {}
        out = loop.run("写一份光模块研报", session_id=sid,
                       planner=FakePlanner(fake_plan("report", calls)),
                       tool_runner=counting_runner(counts),
                       require_approval=True)
        self.assertEqual(out["status"], "awaiting_approval")
        self.assertEqual(counts.get("search_docs"), 1)    # 读工具先执行
        self.assertNotIn("generate_report", counts)
        steps = meta.list_agent_steps(out["run_id"])
        self.assertTrue(any(s["kind"] == "tool" and s["name"] == "search_docs"
                            for s in steps))
        self.assertFalse(any(s["kind"] == "tool" and s["name"] == "generate_report"
                             for s in steps))

        counts2: dict = {}
        out2 = loop.run("", resume_run_id=out["run_id"], approval=True,
                        planner=FakePlanner(fake_plan("report", ())),
                        tool_runner=counting_runner(counts2))
        self.assertEqual(out2["status"], "done")
        self.assertEqual(counts2.get("search_docs", 0), 0)   # 已完成的读工具复用，不重跑
        self.assertEqual(counts2.get("generate_report"), 1)

    def test_approval_switch_frozen_in_meta(self) -> None:
        out, _ = self._pending_run(
            [("generate_report", {"code": "515880", "topic": "测试"})], "s-evt-frozen")
        prev = meta.get_agent_run(out["run_id"])
        self.assertIn('"require_approval": true', prev["meta"])
        # 新建 run 若显式关闭审批，同样固化
        counts: dict = {}
        out2 = loop.run("写一份 515880 研报", session_id="s-evt-off",
                        planner=FakePlanner(fake_plan(
                            "report", [("generate_report", {"code": "1", "topic": "t"})])),
                        tool_runner=counting_runner(counts),
                        require_approval=False)
        self.assertEqual(out2["status"], "done")
        self.assertEqual(counts.get("generate_report"), 1)


# ── 运行列表：session 过滤 ─────────────────────────────────────────────
class RunListTests(unittest.TestCase):
    def test_session_filter(self) -> None:
        plan = fake_plan("direct", (), answer="好的")
        a = loop.run("问题一", session_id="s-list-a", planner=FakePlanner(plan),
                     require_approval=False)
        loop.run("问题二", session_id="s-list-b", planner=FakePlanner(plan),
                 require_approval=False)
        rows = meta.list_agent_runs(limit=50, session_id="s-list-a")
        self.assertEqual([r["id"] for r in rows], [a["run_id"]])
        self.assertTrue(all(r["session_id"] == "s-list-a" for r in rows))


if __name__ == "__main__":
    unittest.main(verbosity=2)
