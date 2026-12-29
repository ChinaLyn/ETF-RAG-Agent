#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Week 4 Day 24：评估集契约 + 引用完整性 + 版本门禁回归。

覆盖：
1. 46 条标注集字段/分类合法，id 唯一；
2. 引用完整性检查：rank 连续、text 引用有 chunk_id/doc_id、quote 非空；
3. compare()：回退计数与 gate 判定（含 live 指标缺失时的容忍）。

容器内直接跑：

    docker compose exec -e PYTHONPATH=/app api python tests/test_week4_eval.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = ROOT / "scripts" / "eval_week4.py"
_spec = importlib.util.spec_from_file_location("eval_week4", _SCRIPT)
ev = importlib.util.module_from_spec(_spec)
sys.modules["eval_week4"] = ev
_spec.loader.exec_module(ev)

CHECK_KEYS = {"route", "plan", "tool", "complete", "cite", "refuse", "answer"}


class DatasetContractTests(unittest.TestCase):
    def test_dataset_shape(self) -> None:
        cases = ev.load_cases(ROOT / "data/eval/week4_cases.jsonl")
        self.assertEqual(len(cases), 46)
        self.assertEqual({c["layer"] for c in cases}, set(ev.LAYERS))
        self.assertEqual(len({c["id"] for c in cases}), 46)
        for c in cases:
            self.assertTrue(set(c["checks"]) <= CHECK_KEYS, c["id"])
            if c["layer"] == "refusal":
                self.assertIn("refuse", c["checks"], c["id"])
            if c["layer"] in ("citation",) or c.get("expect_citation"):
                self.assertIn("cite", c["checks"], c["id"])
            if "query_duckdb" in c["expect_tools"]:
                self.assertIn("tool", c["checks"], c["id"])

    def test_duplicate_id_rejected(self) -> None:
        line = json.loads((ROOT / "data/eval/week4_cases.jsonl")
                          .read_text(encoding="utf-8").splitlines()[0])
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl",
                                         delete=False) as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            path = Path(f.name)
        with self.assertRaises(ev.CaseError):
            ev.load_cases(path)


class CitationIntegrityTests(unittest.TestCase):
    def test_good_citations(self) -> None:
        cites = [{"kind": "text", "chunk_id": "c1", "doc_id": 7, "rank": 1,
                  "quote": "光模块 1.6T 放量"},
                 {"kind": "sql", "chunk_id": "", "doc_id": None, "rank": 2,
                  "quote": "select 1"}]
        self.assertEqual(ev.citation_issues(cites), [])

    def test_bad_citations(self) -> None:
        cites = [{"kind": "text", "chunk_id": "", "doc_id": None, "rank": 2,
                  "quote": ""}]
        issues = ev.citation_issues(cites)
        self.assertTrue(any("rank" in x for x in issues))
        self.assertTrue(any("quote" in x for x in issues))
        self.assertTrue(any("chunk_id" in x for x in issues))
        self.assertTrue(any("doc_id" in x for x in issues))


class CompareGateTests(unittest.TestCase):
    def _write(self, data: dict) -> Path:
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(data, f, ensure_ascii=False)
        f.close()
        return Path(f.name)

    def test_regression_counted(self) -> None:
        base = {"version": "v1",
                "offline": {"route_accuracy": 1.0, "plan_match": 1.0,
                            "tool_success": 1.0, "case_pass": 1.0},
                "live": {"completion_rate": 1.0}}
        cur = {"version": "v2",
               "offline": {"route_accuracy": 0.8, "plan_match": 1.0,
                           "tool_success": 1.0, "case_pass": 0.8}}
        path = self._write(base)
        self.assertEqual(ev.compare(path, cur, tolerance=0.02), 2)
        self.assertEqual(ev.compare(path, cur, tolerance=0.30), 0)

    def test_missing_live_metrics_tolerated(self) -> None:
        base = {"version": "v1",
                "offline": {"route_accuracy": 1.0},
                "live": {"completion_rate": 1.0}}
        cur = {"version": "v2", "offline": {"route_accuracy": 1.0}}
        self.assertEqual(ev.compare(self._write(base), cur, tolerance=0.02), 0)


class LLMJudgeTests(unittest.TestCase):
    def test_judge_answer_faithful_and_unfaithful(self) -> None:
        cites = [{"rank": 1, "kind": "text", "quote": "515880 近一年复权收益为 24.5%。"}]
        ok_res = ev.judge_answer(
            "515880 近一年收益多少？", "根据材料[1]，515880 近一年复权收益为 24.5%。", cites,
            threshold=0.7,
            llm_fn=lambda msgs: ('{"faithfulness": 0.95, "relevance": 0.92, "reason": "数据完全一致"}', {}),
        )
        self.assertTrue(ok_res["passed"])
        self.assertEqual(ok_res["faithfulness"], 0.95)
        self.assertEqual(ok_res["relevance"], 0.92)

        bad_res = ev.judge_answer(
            "515880 近一年收益多少？", "515880 近一年涨了 80%，明天必涨停。", cites,
            threshold=0.7,
            llm_fn=lambda msgs: ('{"faithfulness": 0.2, "relevance": 0.8, "reason": "数值无依据且违规预测"}', {}),
        )
        self.assertFalse(bad_res["passed"])
        self.assertEqual(bad_res["faithfulness"], 0.2)

    def test_judge_answer_handles_malformed_output_gracefully(self) -> None:
        res = ev.judge_answer(
            "测试问题", "测试回答", [],
            llm_fn=lambda msgs: ("not a json response", {}),
        )
        self.assertIsNone(res["faithfulness"])
        self.assertIsNone(res["passed"])
        self.assertTrue(res["error"])

    def test_score_live_aggregates_judge_and_gates_regression(self) -> None:
        rows = [
            {"id": "c1", "layer": "news_qa", "skipped": "", "ok": True,
             "checks": {"complete": True, "intent": True, "cite": True},
             "cites": 1, "cite_issues": [], "tokens": 500, "latency_ms": 800,
             "judge": {"faithfulness": 0.9, "relevance": 0.95, "passed": True, "reason": "ok", "error": ""}},
            {"id": "c2", "layer": "numeric", "skipped": "", "ok": True,
             "checks": {"complete": True, "intent": True, "cite": True},
             "cites": 1, "cite_issues": [], "tokens": 600, "latency_ms": 900,
             "judge": {"faithfulness": 0.5, "relevance": 0.85, "passed": False, "reason": "偏差", "error": ""}},
        ]
        lv = ev.score_live(rows)
        self.assertEqual(lv["judge_cases"], 2)
        self.assertEqual(lv["judge_faithfulness"], 0.7)
        self.assertEqual(lv["judge_relevance"], 0.9)
        self.assertEqual(lv["judge_pass_rate"], 0.5)

        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump({"version": "v1", "live": {"judge_faithfulness": 0.95}}, f)
        f.close()
        self.assertEqual(ev.compare(Path(f.name), {"live": lv}, tolerance=0.02), 1)


def main() -> int:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for case in (DatasetContractTests, CitationIntegrityTests,
                 CompareGateTests, LLMJudgeTests):
        suite.addTests(loader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
