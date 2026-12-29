#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Week 4 Day 25：轨迹评分器回归。

覆盖：
1. 好轨迹全维度通过；编造引用能触发「答案对但过程错」；
2. SQL 引用必须匹配执行过的 SQL；引用 rank 必须连续；
3. 失败工具 / 参数缺失 / 重复同参调用 / 未知工具 / 预算中断；
4. 恢复判定；答案 [n] 越界；summarize 聚合。

容器内直接跑：

    docker compose exec -e PYTHONPATH=/app api python tests/test_week4_trajectory.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = ROOT / "scripts" / "eval_trajectory.py"
_spec = importlib.util.spec_from_file_location("eval_trajectory", _SCRIPT)
tr = importlib.util.module_from_spec(_spec)
sys.modules["eval_trajectory"] = tr
_spec.loader.exec_module(tr)


def _rec(*, planned=("search_docs",), executed=None, answer=None,
         status="done", cites=None, failed_idx=(), extra_steps=(),
         case=None) -> dict:
    """构造一条记录：plan + 若干 tool + answer，args/result 用 JSON 字符串模拟 DB。"""
    executed = list(planned if executed is None else executed)
    steps = [{"seq": 1, "kind": "plan", "name": "search",
              "args": json.dumps({"calls": list(planned)}),
              "result": json.dumps({"intent": "search", "calls": []}),
              "status": "ok"}]
    for i, name in enumerate(executed):
        failed = i in failed_idx
        if name == "search_docs":
            args = {"query": "光模块", "top_k": 8}
            result = {"hits": [{"chunk_id": "c1", "doc_id": 1,
                                "snippet": "材料一"},
                               {"chunk_id": "c2", "doc_id": 2,
                                "snippet": "材料二"}]}
        elif name == "query_duckdb":
            sql = "select 1 from etf_daily limit 1"
            args = {"sql": sql}
            result = {"row_count": 1, "columns": ["x"], "rows": [[1]]}
        else:
            args = {"query": "q", "sql": "select 1", "code": "515880"}
            result = {"ok": True}
        steps.append({"seq": len(steps) + 1, "kind": "tool", "name": name,
                      "args": json.dumps(args, ensure_ascii=False),
                      "result": "" if failed else json.dumps(result,
                                                             ensure_ascii=False),
                      "status": "error" if failed else "ok",
                      "error": "boom" if failed else ""})
    for s in extra_steps:
        steps.append({**s, "seq": len(steps) + 1})
    steps.append({"seq": len(steps) + 1, "kind": "answer", "name": "search",
                  "result": json.dumps(answer or "答案", ensure_ascii=False),
                  "status": "ok"})
    return {"case": case or {"id": "t1", "intent": "search",
                             "expect_tools": list(planned),
                             "min_answer_chars": 5},
            "run": {"run_id": "run-t1", "status": status, "intent": "search",
                    "answer": answer if answer is not None
                    else "根据材料，光模块景气度上行 [1][2]。", "turns": None},
            "steps": steps, "citations": cites}


class ScoreTests(unittest.TestCase):
    def test_clean_run_passes(self) -> None:
        cites = [{"kind": "text", "chunk_id": "c1", "doc_id": 1, "rank": 1,
                  "quote": "材料一"},
                 {"kind": "text", "chunk_id": "c2", "doc_id": 2, "rank": 2,
                  "quote": "材料二"}]
        r = tr.score_run(_rec(cites=cites))
        self.assertTrue(r["checks"]["process_ok"], r["issues"])
        self.assertTrue(r["checks"]["case_pass"], r["issues"])
        self.assertEqual(r["issues"], [])

    def test_fabricated_citation_flagged(self) -> None:
        cites = [{"kind": "text", "chunk_id": "c1", "doc_id": 1, "rank": 1,
                  "quote": "材料一"},
                 {"kind": "text", "chunk_id": "c-fake", "doc_id": 99,
                  "rank": 2, "quote": "编造"},
                 {"kind": "text", "chunk_id": "c2", "doc_id": 2, "rank": 3,
                  "quote": "材料二"}]
        r = tr.score_run(_rec(cites=cites, answer="材料说景气度上行 [1][2][3]。"))
        self.assertTrue(r["checks"]["answer_ok"])
        self.assertFalse(r["checks"]["process_ok"])
        self.assertTrue(r["answer_ok_but_process_bad"])
        self.assertTrue(any("c-fake" in x for x in r["issues"]), r["issues"])

    def test_sql_citation_must_match(self) -> None:
        ok_cites = [{"kind": "sql", "chunk_id": "", "doc_id": None, "rank": 1,
                     "quote": "select 1 from etf_daily limit 1"}]
        r = tr.score_run(_rec(planned=["query_duckdb"], cites=ok_cites,
                              answer="规模为 1 [1]。"))
        self.assertTrue(r["checks"]["citations_traceable"], r["issues"])
        bad_cites = [{**ok_cites[0], "quote": "select * from users"}]
        r = tr.score_run(_rec(planned=["query_duckdb"], cites=bad_cites,
                              answer="规模为 1 [1]。"))
        self.assertFalse(r["checks"]["citations_traceable"])

    def test_rank_gap_rejected(self) -> None:
        cites = [{"kind": "text", "chunk_id": "c1", "doc_id": 1, "rank": 2,
                  "quote": "材料一"}]
        r = tr.score_run(_rec(cites=cites))
        self.assertFalse(r["checks"]["citations_traceable"])
        self.assertTrue(any("rank" in x for x in r["issues"]))

    def test_marker_out_of_range(self) -> None:
        cites = [{"kind": "text", "chunk_id": "c1", "doc_id": 1, "rank": 1,
                  "quote": "材料一"}]
        r = tr.score_run(_rec(cites=cites, answer="结论 [1][2]。"))
        self.assertFalse(r["checks"]["answer_cites_in_range"])


class InvalidCallTests(unittest.TestCase):
    def test_failed_tool_with_recovery(self) -> None:
        r = tr.score_run(_rec(failed_idx=(0,),
                              answer="工具失败，已降级说明 [1]。",
                              cites=[{"kind": "text", "chunk_id": "c1",
                                      "doc_id": 1, "rank": 1,
                                      "quote": "材料一"}]))
        self.assertFalse(r["checks"]["valid_calls"])
        self.assertTrue(r["checks"]["recovery_ok"], r["issues"])

    def test_failed_tool_without_recovery(self) -> None:
        r = tr.score_run(_rec(failed_idx=(0,), status="error", answer="",
                              cites=[]))
        self.assertFalse(r["checks"]["recovery_ok"])
        self.assertFalse(r["checks"]["completed"])

    def test_duplicate_call(self) -> None:
        r = tr.score_run(_rec(planned=["search_docs", "search_docs"],
                              cites=[{"kind": "text", "chunk_id": "c1",
                                      "doc_id": 1, "rank": 1,
                                      "quote": "材料一"}],
                              answer="结论 [1]。"))
        self.assertFalse(r["checks"]["valid_calls"])
        self.assertTrue(any("重复" in x for x in r["issues"]))

    def test_unknown_tool_and_missing_args(self) -> None:
        r = tr.score_run(_rec(planned=["hack_tool"], cites=[], answer="x"))
        self.assertFalse(r["checks"]["valid_calls"])
        self.assertTrue(any("未知工具" in x for x in r["issues"]))

    def test_budget_halt(self) -> None:
        r = tr.score_run(_rec(extra_steps=[
            {"kind": "error", "name": "max_turns", "status": "error",
             "args": "{}", "result": "", "error": "达到 max_turns=1"}],
            cites=[], answer="只完成了部分 [1]。"))
        self.assertFalse(r["checks"]["plan_ok"])
        self.assertFalse(r["checks"]["efficient"])


class SummarizeTests(unittest.TestCase):
    def test_aggregate(self) -> None:
        good = tr.score_run(tr._demo_record(bad=False))
        bad = tr.score_run(tr._demo_record(bad=True))
        report = tr.summarize([good, bad], "demo")
        self.assertEqual(report["runs"], 2)
        self.assertEqual(report["answer_ok_but_process_bad"], ["demo-bad"])
        self.assertEqual(report["dimensions"]["case_pass"], 0.5)
        self.assertEqual(report["dimensions"]["recovery_ok"], None)


class LlmTransportTests(unittest.TestCase):
    """Day 25 实跑发现的回归：传输层异常必须包装成 LLMError，才能走降级。"""

    def test_incomplete_read_wrapped(self) -> None:
        import http.client
        from unittest import mock
        from app.agent import llm
        with mock.patch.object(llm.settings, "text_key", "test-key"), \
                mock.patch.object(llm.settings, "trace_enabled", False), \
                mock.patch.object(llm.urllib.request, "urlopen",
                                  side_effect=http.client.IncompleteRead(b"", 10)):
            with self.assertRaises(llm.LLMError):
                llm.chat_full([{"role": "user", "content": "hi"}])

    def test_bad_payload_shape_wrapped(self) -> None:
        from unittest import mock
        from app.agent import llm

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"choices": []}'

        with mock.patch.object(llm.settings, "text_key", "test-key"), \
                mock.patch.object(llm.settings, "trace_enabled", False), \
                mock.patch.object(llm.urllib.request, "urlopen",
                                  return_value=_Resp()):
            with self.assertRaises(llm.LLMError):
                llm.chat_full([{"role": "user", "content": "hi"}])


def main() -> int:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for case in (ScoreTests, InvalidCallTests, SummarizeTests,
                 LlmTransportTests):
        suite.addTests(loader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
