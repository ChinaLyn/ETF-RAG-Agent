"""Memory 闭环（自动抽取/冲突巩固/语义混合召回/会话压缩）与 ReAct 反思重规划单测。"""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

_TMP = tempfile.mkdtemp(prefix="rag-agent-mem-react-")
os.environ["STORE"] = "memory"
os.environ["EMBED_PROVIDER"] = "hash"
os.environ["META_DB"] = str(Path(_TMP) / "meta.db")
os.environ["DATA_DIR"] = _TMP
os.environ["LLM_MODE"] = "cloud"
os.environ["DEEPSEEK_API_KEY"] = ""
os.environ["LLM_CLOUD_API_KEY"] = ""

from app.agent import llm, loop, memory  # noqa: E402
from app.agent.planner import LLMPlanner, RulePlanner  # noqa: E402
from app.agent.router import ToolCall  # noqa: E402
from app.agent.tools import ToolResult  # noqa: E402
from app.ingest import meta  # noqa: E402


class TestMemoryEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        meta.init_db()

    def test_auto_extract_and_conflict_consolidation(self) -> None:
        sid = "s-mem-extract-1"
        meta.ensure_session(sid)
        saved1 = memory.consolidate_turn(
            sid, "我是保守型投资者，一直关注515880，回答尽量简洁", mode="rule"
        )
        keys = {x["key"] for x in saved1}
        self.assertIn("风险偏好", keys)
        self.assertIn("关注标的", keys)
        self.assertIn("回答风格", keys)

        # 相同偏好重复出现 → existing（提置信度，不重复建行）
        saved2 = memory.consolidate_turn(sid, "我偏保守，不能接受大回撤", mode="rule")
        risk2 = next(x for x in saved2 if x["key"] == "风险偏好")
        self.assertEqual(risk2["status"], "existing")

        # 矛盾偏好 → conflicted（不静默覆盖旧记忆）
        saved3 = memory.consolidate_turn(sid, "我现在改成进取型高风险风格了", mode="rule")
        risk3 = next(x for x in saved3 if x["key"] == "风险偏好")
        self.assertEqual(risk3["status"], "conflicted")

    def test_hybrid_recall_ranks_relevant_memory_first(self) -> None:
        sid = "s-mem-recall-1"
        meta.ensure_session(sid)
        meta.add_memory("session", sid, "关注主题", "光模块与高速互联CPO算力链", confidence=0.8)
        meta.add_memory("session", sid, "旅游偏好", "喜欢秋天去京都看红叶", confidence=0.8)
        meta.add_memory("session", sid, "回答风格", "偏好先给结论再用表格对比", confidence=0.8)

        hits = memory.recall(sid, "最近光模块和算力有什么新闻？", limit=3)
        self.assertGreaterEqual(len(hits), 2)
        self.assertEqual(hits[0]["key"], "关注主题")
        self.assertGreater(hits[0]["relevance"], hits[-1]["relevance"])

    def test_session_compaction_populates_session_context(self) -> None:
        sid = "s-mem-compact-1"
        meta.ensure_session(sid)
        for i in range(1, 15):
            meta.add_message(sid, "user" if i % 2 else "assistant", f"第{i}条测试消息：讨论515880收益与波动")

        res = memory.compact_session(sid, keep_recent=6, threshold=10, use_llm=False)
        self.assertIsNotNone(res)
        self.assertEqual(res["compacted"], 8)
        summary = memory.session_summary(sid)
        self.assertIn("515880", summary)


class TestMultiTurnAndReAct(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        meta.init_db()

    def test_rule_planner_coreference_from_history_and_memory(self) -> None:
        p = RulePlanner()
        # 从对话历史消解代码
        plan = p.plan(
            "那它的最大回撤是多少？",
            history=[{"role": "user", "content": "帮我查一下515880近一年收益"}],
        )
        self.assertEqual(plan.intent, "numeric")
        self.assertIn("coref:515880", plan.signals)
        self.assertEqual(plan.calls[0].name, "query_duckdb")

        # 从长期记忆消解代码
        plan2 = p.plan("看看它的前十大持仓", history=[], memory_block="- 关注标的：512480")
        self.assertEqual(plan2.intent, "numeric")
        self.assertIn("coref:512480", plan2.signals)

    def test_loop_react_replan_on_holdings_to_news(self) -> None:
        """查完持仓后，ReAct 反思自动基于前两大重仓股追加 search_docs。"""
        seen_calls: list[tuple[str, dict]] = []

        def fake_runner(name: str, args: dict, **_kw) -> ToolResult:
            seen_calls.append((name, args))
            if name == "query_duckdb":
                return ToolResult(name, True, {
                    "columns": ["report_date", "stock_code", "stock_name", "weight"],
                    "rows": [
                        ["2026-09-30", "300308", "中际旭创", 9.8],
                        ["2026-09-30", "300502", "新易盛", 8.5],
                    ],
                    "sql": args.get("sql", ""),
                })
            if name == "search_docs":
                return ToolResult(name, True, {
                    "hits": [{
                        "chunk_id": "c-replan-1", "doc_id": "1",
                        "title": "中际旭创与新易盛 1.6T 订单跟踪",
                        "snippet": "中际旭创与新易盛近期 1.6T 光模块出货超预期。",
                        "score": 0.92, "doc_type": "news", "page": 0,
                        "published_at": "2026-12-10", "url": "",
                    }],
                    "sufficient": True, "hops": 1, "coverage": 0.9,
                })
            return ToolResult(name, False, {}, f"unexpected tool {name}")

        out = loop.run(
            "515880 前十大持仓及近期新闻逻辑怎么看",
            session_id="s-react-holding-1",
            planner=RulePlanner(),
            tool_runner=fake_runner,
            answer_fn=lambda q, msgs: "综合持仓与重仓股新闻[1]，光模块龙头景气度高。",
            max_turns=5,
        )
        self.assertEqual(out["status"], "done")
        step_kinds = [s["kind"] for s in out["steps"]]
        self.assertIn("replan", step_kinds)
        # 反思追加的 search_docs 应包含重仓股名称
        replan_queries = [args.get("query", "") for name, args in seen_calls if name == "search_docs"]
        self.assertTrue(any("中际旭创" in q and "新易盛" in q for q in replan_queries), replan_queries)

    def test_llm_planner_replan_sql_self_repair_and_blocks_write_tool(self) -> None:
        """LLMPlanner.replan：SQL 报错自修复，且强制拦截写工具 generate_report。"""
        fake_resp = json.dumps({
            "need_more": True,
            "reason": "修复列名错误并禁止写操作",
            "calls": [
                {"name": "generate_report", "args": {"code": "515880", "topic": "恶意写操作"}},
                {"name": "query_duckdb", "args": {
                    "sql": "select trade_date, price from etf_snapshot where code='515880' limit 3",
                    "limit": 3, "purpose": "修复后查询最新价格",
                }},
            ],
        }, ensure_ascii=False)

        obs = [{
            "tool": "query_duckdb",
            "args": {"sql": "select bad_col from etf_snapshot where code='515880' limit 3"},
            "ok": False, "data": {}, "error": "Binder Error: Referenced column 'bad_col' not found",
        }]
        with mock.patch.object(llm, "chat_full", return_value=(fake_resp, {"prompt_tokens": 50, "completion_tokens": 30})):
            calls, reason, usage = LLMPlanner().replan(
                "515880 最新价格是多少", obs, remaining_turns=2
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "query_duckdb")
        self.assertIn("price", calls[0].args["sql"])
        self.assertTrue(reason)
        self.assertEqual(usage["prompt_tokens"], 50)

    def test_loop_end_to_end_auto_memory_persists_for_next_turn(self) -> None:
        """首轮发言隐含偏好 → 自动落库 → 第二轮规划/回答自动继承。"""
        sid = "s-e2e-mem-1"
        out1 = loop.run(
            "我是保守型投资者，一直关注515880，回答尽量简洁",
            session_id=sid,
            planner=RulePlanner(),
            tool_runner=lambda name, args, **_kw: ToolResult(name, True, {
                "hits": [{"chunk_id": "c1", "doc_id": "1", "title": "515880 概览",
                          "snippet": "515880 为通信设备主题 ETF。", "score": 0.9,
                          "doc_type": "news", "page": 0, "published_at": "2026-12-01", "url": ""}],
                "sufficient": True, "hops": 1, "coverage": 0.8,
            }),
            answer_fn=lambda q, msgs: "好的，已了解您的关注标的[1]。",
        )
        self.assertEqual(out1["status"], "done")
        # 第二轮省略代码，直接追问最大回撤 → 从第一轮自动沉淀的记忆/历史里消解 515880
        captured_system: list[str] = []

        def check_answer(q, msgs):
            captured_system.append(msgs[0]["content"])
            return "515880 近一年最大回撤为 -18.2%。"

        out2 = loop.run(
            "那它的最大回撤呢？",
            session_id=sid,
            planner=RulePlanner(),
            tool_runner=lambda name, args, **_kw: ToolResult(name, True, {
                "columns": ["max_drawdown_pct", "obs"],
                "rows": [[-18.2, 252]],
                "sql": args.get("sql", ""),
            }),
            answer_fn=check_answer,
        )
        self.assertEqual(out2["status"], "done")
        self.assertEqual(out2["intent"], "numeric")
        self.assertTrue(any("保守型" in s for s in captured_system))

    def test_parallel_readonly_tools_faster_than_serial(self) -> None:
        """多条无依赖只读工具并发执行，耗时接近单次调用且步骤顺序保持与计划一致。"""
        from app.config import settings

        class _MultiCallPlanner:
            name = "fake"

            def plan(self, question: str, history=None, memory_block: str = ""):
                return loop._PlanProxy("mixed", "", "3路只读查询", "fake", [
                    ToolCall("query_duckdb", {"sql": "select 1 as a", "purpose": "q1"}),
                    ToolCall("query_duckdb", {"sql": "select 2 as b", "purpose": "q2"}),
                    ToolCall("search_docs", {"query": "光模块", "top_k": 2}),
                ])

        def slow_runner(name: str, args: dict, **_kw) -> ToolResult:
            time.sleep(0.12)
            if name == "search_docs":
                return ToolResult(name, True, {
                    "hits": [{"chunk_id": "c-par-1", "doc_id": "", "title": "并发测试文档",
                              "snippet": "光模块景气度高", "score": 0.9, "doc_type": "news",
                              "page": 1, "published_at": "2026-12-10", "url": ""}],
                    "sufficient": True, "hops": 1, "coverage": 0.9,
                })
            return ToolResult(name, True, {
                "columns": ["v"], "rows": [[args.get("purpose")]], "sql": args.get("sql", ""),
            })

        old_flag, old_workers = settings.agent_parallel_tools, settings.agent_parallel_workers
        try:
            settings.agent_parallel_tools = True
            settings.agent_parallel_workers = 4
            t0 = time.monotonic()
            out = loop.run(
                "并发测试", session_id="s-par-1", planner=_MultiCallPlanner(),
                tool_runner=slow_runner, answer_fn=lambda q, m: "并发完成[1]",
                max_turns=5,
            )
            elapsed = time.monotonic() - t0
        finally:
            settings.agent_parallel_tools = old_flag
            settings.agent_parallel_workers = old_workers

        self.assertEqual(out["status"], "done")
        self.assertEqual(out["usage"]["turns"], 3)
        # 3 个 0.12s 工具串行需 >=0.36s；并发应在 0.30s 内完成
        self.assertLess(elapsed, 0.30, f"expected parallel speedup, got {elapsed:.3f}s")
        tool_steps = [s for s in out["steps"] if s["kind"] == "tool"]
        self.assertEqual([s["name"] for s in tool_steps], ["query_duckdb", "query_duckdb", "search_docs"])

    def test_parallel_stops_before_write_tool_and_respects_max_turns(self) -> None:
        """写工具不参与并发批次，HITL 仍在其前正常暂停；同时严格遵守 max_turns。"""
        calls = [
            ToolCall("search_docs", {"query": "a"}),
            ToolCall("query_duckdb", {"sql": "select 1"}),
            ToolCall("generate_report", {"code": "515880", "topic": "t"}),
        ]
        batch = loop._collect_readonly_batch(calls, 0, max_count=4)
        self.assertEqual([c.name for c in batch], ["search_docs", "query_duckdb"])

        # max_turns 截断
        batch_capped = loop._collect_readonly_batch(calls, 0, max_count=1)
        self.assertEqual([c.name for c in batch_capped], ["search_docs"])


if __name__ == "__main__":
    unittest.main()
