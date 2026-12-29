"""Day 26 Tracing 回归：span 父子/采样/强制保留/成本/回放/面板数据。

全部跑在临时 META_DB 上，不碰 data/meta.db。
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import trace
from app.config import settings
from app.ingest import meta


class TraceTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patches = [
            mock.patch.object(settings, "meta_db",
                              os.path.join(self.tmp.name, "meta.db")),
            mock.patch.object(settings, "trace_enabled", True),
            mock.patch.object(settings, "trace_sample_rate", 1.0),
            mock.patch.object(settings, "trace_slow_ms", 3000),
            mock.patch.object(settings, "trace_price_in", 2.0),
            mock.patch.object(settings, "trace_price_out", 8.0),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        meta.init_db()

    def traces(self) -> list[dict]:
        return meta.list_traces(limit=50)


class SpanTreeTests(TraceTestBase):
    def test_nested_spans_parent_depth_and_usage(self) -> None:
        with trace.span("GET /chat", kind="http", path="/chat") as root:
            root.set(session_id="s-1")
            with trace.span("retrieval", kind="retrieval") as r:
                r.set(hits=3)
            with trace.span("llm.chat", kind="llm") as h:
                h.usage(1000, 500)

        items = self.traces()
        self.assertEqual(len(items), 1)
        tid = items[0]["trace_id"]
        detail = meta.get_trace(tid)
        self.assertEqual(len(detail["spans"]), 3)
        self.assertEqual(detail["tokens_in"], 1000)
        self.assertEqual(detail["tokens_out"], 500)
        # 2 元/百万输入 + 8 元/百万输出 = 0.002 + 0.004
        self.assertAlmostEqual(detail["cost_yuan"], 0.006, places=6)
        depths = {s["name"]: s["depth"] for s in detail["spans"]}
        self.assertEqual(depths["GET /chat"], 0)
        self.assertEqual(depths["retrieval"], 1)
        self.assertEqual(depths["llm.chat"], 1)
        self.assertEqual(detail["replay"]["session_id"], "s-1")
        self.assertTrue(all(s["offset_ms"] >= 0 for s in detail["spans"]))

    def test_run_id_gives_replay_url(self) -> None:
        with trace.span("agent.run", kind="agent", run_id="run-abc") as h:
            h.set(run_status="done")
        detail = meta.get_trace(self.traces()[0]["trace_id"])
        self.assertEqual(detail["replay"]["agent_url"], "/agent/runs/run-abc")

    def test_slowest_span_listed(self) -> None:
        with trace.span("root", kind="http"):
            with trace.span("fast", kind="tool"):
                pass
            with trace.span("slow", kind="llm"):
                time.sleep(0.03)
        detail = meta.get_trace(self.traces()[0]["trace_id"])
        self.assertEqual(detail["slowest"][0]["name"], "slow")
        self.assertGreaterEqual(detail["slowest"][0]["duration_ms"], 20)


class SamplingTests(TraceTestBase):
    def test_normal_trace_dropped_when_not_sampled(self) -> None:
        settings.trace_sample_rate = 0.0
        with trace.span("GET /healthz", kind="http"):
            pass
        self.assertEqual(self.traces(), [])

    def test_error_forces_keep(self) -> None:
        settings.trace_sample_rate = 0.0
        with self.assertRaises(RuntimeError):
            with trace.span("tool.query_duckdb", kind="tool"):
                raise RuntimeError("boom")
        items = self.traces()
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["errors"], 1)
        self.assertEqual(items[0]["forced"], 1)
        detail = meta.get_trace(items[0]["trace_id"])
        self.assertEqual(detail["spans"][0]["status"], "error")
        self.assertIn("boom", detail["spans"][0]["error"])

    def test_slow_forces_keep(self) -> None:
        settings.trace_sample_rate = 0.0
        settings.trace_slow_ms = 1
        with trace.span("GET /agent/run", kind="http"):
            time.sleep(0.02)
        items = self.traces()
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["forced"], 1)

    def test_disabled_writes_nothing(self) -> None:
        settings.trace_enabled = False
        with trace.span("GET /x", kind="http"):
            pass
        self.assertEqual(self.traces(), [])


class MetaQueryTests(TraceTestBase):
    def test_list_filters_error_and_min_ms(self) -> None:
        with trace.span("ok-trace", kind="http"):
            pass
        with self.assertRaises(ValueError):
            with trace.span("bad-trace", kind="http"):
                raise ValueError("x")
        self.assertEqual(len(meta.list_traces()), 2)
        only_err = meta.list_traces(status="error")
        self.assertEqual(len(only_err), 1)
        self.assertEqual(only_err[0]["root_name"], "bad-trace")
        self.assertEqual(meta.list_traces(min_ms=10 ** 9), [])

    def test_attrs_roundtrip_and_stats(self) -> None:
        with trace.span("GET /chat", kind="http", path="/chat", nested={"a": 1}):
            pass
        detail = meta.get_trace(self.traces()[0]["trace_id"])
        self.assertEqual(detail["spans"][0]["attrs"]["nested"], {"a": 1})
        self.assertEqual(meta.trace_stats()["traces"], 1)

    def test_empty_trace_id_returns_none(self) -> None:
        self.assertIsNone(meta.get_trace("no-such-trace"))


class InstrumentationTests(TraceTestBase):
    def test_tool_span_records_failure(self) -> None:
        from app.agent import tools
        res = tools.call("no_such_tool")
        self.assertFalse(res.ok)
        items = self.traces()
        self.assertEqual(len(items), 1)
        detail = meta.get_trace(items[0]["trace_id"])
        self.assertEqual(detail["spans"][0]["kind"], "tool")
        self.assertEqual(detail["spans"][0]["status"], "error")

    def test_generate_report_maps_to_report_kind(self) -> None:
        """report 是独立 span 类型；用桩替掉真执行，避免入队/建模副作用。"""
        from dataclasses import replace
        from app.agent import tools
        spec = tools.TOOLS["generate_report"]
        stub = replace(spec, func=lambda args, **kw: {"report_id": 1, "status": "queued"})
        with mock.patch.dict(tools.TOOLS, {"generate_report": stub}):
            res = tools.call("generate_report",
                             {"code": "515880", "topic": "冒烟研报", "persist": False})
        self.assertTrue(res.ok)
        detail = meta.get_trace(self.traces()[0]["trace_id"])
        self.assertEqual(detail["spans"][0]["kind"], "report")
        self.assertIn("generate_report", detail["spans"][0]["name"])

    def test_llm_span_records_usage(self) -> None:
        from app.agent import llm

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return (b'{"choices": [{"message": {"content": "hi"}}],'
                        b' "usage": {"prompt_tokens": 120, "completion_tokens": 30}}')

        with mock.patch.object(llm.settings, "text_key", "test-key"), \
                mock.patch.object(llm.urllib.request, "urlopen",
                                  return_value=_Resp()):
            text, usage = llm.chat_full([{"role": "user", "content": "hi"}])
        self.assertEqual(text, "hi")
        self.assertEqual(usage["prompt_tokens"], 120)
        items = self.traces()
        self.assertEqual(len(items), 1)
        detail = meta.get_trace(items[0]["trace_id"])
        self.assertEqual(detail["spans"][0]["kind"], "llm")
        self.assertEqual(detail["tokens_in"], 120)
        self.assertEqual(detail["tokens_out"], 30)


def main() -> int:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for case in (SpanTreeTests, SamplingTests, MetaQueryTests,
                 InstrumentationTests):
        suite.addTests(loader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
