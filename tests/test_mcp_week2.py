#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Week 2 Day 14：MCP 协议 / 权限 / 注入 / 审计（in-process，不起子进程）。

跑法（容器内，临时库）：
  docker compose run --rm --no-deps \
    -e STORE=memory -e EMBED_PROVIDER=hash \
    -e META_DB=/tmp/mcp-w2.db -e DATA_DIR=/tmp/mcp-w2-data \
    -v "$PWD/app:/app/app" -v "$PWD/tests:/app/tests" \
    --entrypoint python api -m unittest tests.test_mcp_week2 -v

权限默认值就是测试对象：MCP_ALLOWED_LEVELS=public、MCP_ALLOW_WRITE=false。
越权请求必须返回 JSON-RPC error，而不是降级执行。
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TMP = tempfile.mkdtemp(prefix="mcp-w2-")
os.environ.setdefault("META_DB", str(Path(_TMP) / "meta.db"))
os.environ.setdefault("DATA_DIR", _TMP)
os.environ.setdefault("STORE", "memory")
os.environ.setdefault("EMBED_PROVIDER", "hash")
os.environ.setdefault("DUCKDB_PATH", str(ROOT / "data/market.duckdb"))
os.environ.setdefault("MCP_ALLOWED_LEVELS", "public")
os.environ.setdefault("MCP_ALLOW_WRITE", "false")

from app import mcp_server                       # noqa: E402
from app.ingest import meta                      # noqa: E402


def setUpModule() -> None:
    meta.init_db()


class McpProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.srv = mcp_server.Server()
        self.srv.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                         "params": {"protocolVersion": mcp_server.PROTOCOL_VERSION}})

    def call(self, method: str, params: dict | None = None, rid: int = 2) -> dict:
        return self.srv.handle({"jsonrpc": "2.0", "id": rid, "method": method,
                                "params": params or {}})

    def dispatch(self, method: str, params: dict | None = None, rid: int = 3) -> dict:
        return self.srv.dispatch({"jsonrpc": "2.0", "id": rid, "method": method,
                                  "params": params or {}})

    # ── 握手与基础方法 ────────────────────────────────────────────────
    def test_initialize(self) -> None:
        resp = self.srv.handle({"jsonrpc": "2.0", "id": 9, "method": "initialize",
                                "params": {}})
        info = resp["result"]
        self.assertEqual(info["serverInfo"]["name"], "rag-agent")
        self.assertIn("tools", info["capabilities"])
        self.assertEqual(info["protocolVersion"], mcp_server.PROTOCOL_VERSION)

    def test_not_initialized_rejected(self) -> None:
        srv = mcp_server.Server()
        with self.assertRaises(mcp_server.McpError) as ctx:
            srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        self.assertEqual(ctx.exception.code, -32002)

    def test_notifications_have_no_response(self) -> None:
        self.assertIsNone(self.call("notifications/initialized"))
        self.assertIsNone(self.call("notifications/cancelled"))

    def test_ping(self) -> None:
        self.assertEqual(self.call("ping")["result"], {})

    def test_unknown_method(self) -> None:
        resp = self.dispatch("resources/subscribe")
        self.assertEqual(resp["error"]["code"], -32601)

    def test_invalid_request(self) -> None:
        resp = self.srv.dispatch({"foo": "bar"})
        self.assertEqual(resp["error"]["code"], -32600)
        self.assertIsNone(resp["id"])

    # ── 工具 ──────────────────────────────────────────────────────────
    def test_tools_list(self) -> None:
        tools = self.call("tools/list")["result"]["tools"]
        names = sorted(t["name"] for t in tools)
        self.assertEqual(names, ["generate_report", "query_duckdb", "search_docs"])
        for t in tools:
            self.assertIn("inputSchema", t)
            self.assertIn("properties", t["inputSchema"])

    @unittest.skipUnless(Path(os.environ["DUCKDB_PATH"]).exists(), "需要 data/market.duckdb")
    def test_query_duckdb_readonly_ok(self) -> None:
        resp = self.dispatch("tools/call", {"name": "query_duckdb", "arguments": {
            "sql": "select * from etf_snapshot where code = '515880' limit 2",
            "limit": 5}})
        result = resp["result"]
        self.assertFalse(result["isError"])
        self.assertEqual(result["structuredContent"]["ok"], True)
        self.assertTrue(result["content"][0]["text"])

    @unittest.skipUnless(Path(os.environ["DUCKDB_PATH"]).exists(), "需要 data/market.duckdb")
    def test_query_duckdb_rejects_write_and_stacking(self) -> None:
        for sql in ("delete from etf_daily",
                    "select 1; select 2",
                    "select * from sqlite_master"):
            resp = self.dispatch("tools/call", {"name": "query_duckdb", "arguments": {
                "sql": sql, "limit": 5}})
            self.assertTrue(resp["result"]["isError"], f"未拒绝：{sql}")

    def test_unknown_tool(self) -> None:
        resp = self.dispatch("tools/call", {"name": "rm_rf", "arguments": {}})
        self.assertEqual(resp["error"]["code"], -32602)
        self.assertIn("未知工具", resp["error"]["message"])

    # ── 权限：越权必须报错，不降级 ────────────────────────────────────
    def test_access_level_escalation_rejected(self) -> None:
        resp = self.dispatch("tools/call", {"name": "search_docs", "arguments": {
            "query": "光模块", "access_levels": ["private"]}})
        result = resp["result"]                     # 工具级拒绝：isError，不是协议错误
        self.assertTrue(result["isError"])
        self.assertIn("越权", result["structuredContent"]["error"])

    def test_access_level_default_is_public(self) -> None:
        self.assertEqual(list(mcp_server.ALLOWED_LEVELS), ["public"])

    def test_write_tool_disabled_by_default(self) -> None:
        resp = self.dispatch("tools/call", {"name": "generate_report", "arguments": {
            "code": "515880", "topic": "越权测试"}})
        result = resp["result"]
        self.assertTrue(result["isError"])
        self.assertIn("写操作未开启", result["structuredContent"]["error"])

    # ── 资源 ──────────────────────────────────────────────────────────
    def test_resources_list(self) -> None:
        uris = [r["uri"] for r in self.call("resources/list")["result"]["resources"]]
        self.assertIn("rag://stats", uris)
        self.assertIn("rag://eval/agent-baseline", uris)
        self.assertIn("rag://docs/{doc_id}", uris)

    def test_stats_resource(self) -> None:
        resp = self.call("resources/read", {"uri": "rag://stats"})
        body = resp["result"]["contents"][0]["text"]
        import json
        payload = json.loads(body)
        for key in ("meta", "mcp", "vectors"):
            self.assertIn(key, payload)

    def test_unknown_resource(self) -> None:
        resp = self.dispatch("resources/read", {"uri": "rag://nope"})
        self.assertEqual(resp["error"]["code"], -32602)

    def test_doc_id_must_be_numeric(self) -> None:
        resp = self.dispatch("resources/read", {"uri": "rag://docs/../../etc"})
        self.assertEqual(resp["error"]["code"], -32602)

    def test_missing_doc(self) -> None:
        resp = self.dispatch("resources/read", {"uri": "rag://docs/99999999"})
        self.assertEqual(resp["error"]["code"], -32602)

    # ── Prompt ────────────────────────────────────────────────────────
    def test_prompt_contract(self) -> None:
        prompts = self.call("prompts/list")["result"]["prompts"]
        self.assertEqual(prompts[0]["name"], "etf_research_report")
        resp = self.call("prompts/get", {"name": "etf_research_report",
                                         "arguments": {"code": "510300",
                                                       "topic": "宽基"}})
        text = resp["result"]["messages"][0]["content"]["text"]
        self.assertIn("510300", text)
        self.assertIn("不构成投资建议", text)
        self.assertIn("复权", text)


class McpAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.srv = mcp_server.Server()
        self.srv.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                         "params": {}})

    def test_success_and_failure_are_logged(self) -> None:
        before = meta.mcp_stats()
        self.srv.dispatch({"jsonrpc": "2.0", "id": 2, "method": "resources/read",
                           "params": {"uri": "rag://nope"}})
        self.srv.dispatch({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                           "params": {"name": "generate_report",
                                      "arguments": {"code": "515880", "topic": "x"}}})
        after = meta.mcp_stats()
        self.assertEqual(after["calls"], before["calls"] + 2)
        self.assertEqual(after["failed"], before["failed"] + 2)
        with meta.conn() as c:
            row = c.execute("select * from mcp_calls order by id desc limit 1").fetchone()
        self.assertEqual(row["tool"], "generate_report")
        self.assertEqual(row["ok"], 0)
        self.assertIn("写操作未开启", row["error"])
        self.assertEqual(len(row["args_digest"]), 16)   # 只存摘要，不落原文
        self.assertGreaterEqual(row["latency_ms"], 0)

    def test_stats_by_tool(self) -> None:
        # 不依赖其他用例的执行顺序：自己先制造一次失败调用
        self.srv.dispatch({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                           "params": {"name": "generate_report",
                                      "arguments": {"code": "515880", "topic": "x"}}})
        stats = meta.mcp_stats()
        self.assertTrue(any(t["tool"] == "generate_report" for t in stats["by_tool"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
