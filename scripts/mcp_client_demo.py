#!/usr/bin/env python3
"""MCP 客户端 demo：用标准 JSON-RPC 走完 initialize → tools → resources → prompts。

它同时是一份「最小客户端实现」：不依赖 MCP SDK，只按换行分帧收发。
默认做四件事：

1. `tools/list` 拿到三个工具；
2. `tools/call query_duckdb` 查 515880 快照（只读）；
3. 尝试 `generate_report`，验证写操作默认被拒（越权 0）；
4. `resources/read rag://stats`、`prompts/get`，最后打印审计计数。

用法（容器内或本机有依赖时）：
  python scripts/mcp_client_demo.py
  python scripts/mcp_client_demo.py --search "光模块 1.6T"   # 额外测检索
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Client:
    def __init__(self) -> None:
        env = dict(os.environ)
        env.setdefault("MCP_ALLOWED_LEVELS", "public")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "app.mcp_server"],
            cwd=str(ROOT), env=env, text=True, bufsize=1,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self._id = 0

    def send(self, method: str, params: dict | None = None, *, notify: bool = False):
        msg: dict = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        if not notify:
            self._id += 1
            msg["id"] = self._id
        self.proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        if notify:
            return None
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read()[-800:]
            raise RuntimeError(f"服务端退出：{err}")
        data = json.loads(line)
        if "error" in data:
            raise RuntimeError(f"{method} 失败：{data['error']}")
        return data["result"]

    def close(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def _text(res: dict) -> str:
    return "\n".join(c.get("text", "") for c in res.get("content") or [])


def main() -> int:
    ap = argparse.ArgumentParser(description="MCP 客户端 demo")
    ap.add_argument("--search", default="", help="额外测一次 search_docs")
    args = ap.parse_args()

    c = Client()
    checks: list[tuple[str, bool, str]] = []
    try:
        init = c.send("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "demo-client", "version": "0.1"},
        })
        checks.append(("initialize", init["serverInfo"]["name"] == "rag-agent",
                       init["serverInfo"]))
        c.send("notifications/initialized", notify=True)

        tools = c.send("tools/list")["tools"]
        names = sorted(t["name"] for t in tools)
        checks.append(("tools/list", names == ["generate_report", "query_duckdb", "search_docs"],
                       names))

        snap = c.send("tools/call", {"name": "query_duckdb", "arguments": {
            "sql": "select * from etf_snapshot where code = '515880' limit 2",
            "limit": 5, "purpose": "demo：读快照"}})
        body = json.loads(_text(snap)) if _text(snap) else {}
        checks.append(("query_duckdb", not snap.get("isError") and body.get("ok") is True,
                       f"rows={len((body.get('data') or {}).get('rows') or [])}"))

        # 写操作默认关闭：返回 isError，而不是把命令透传下去
        deny = c.send("tools/call", {"name": "generate_report", "arguments": {
            "code": "515880", "topic": "demo"}})
        checks.append(("write_guard", bool(deny.get("isError")),
                       "写操作被拒（MCP_ALLOW_WRITE=false）" if deny.get("isError")
                       else "写操作未被拒绝"))

        if args.search:
            sr = c.send("tools/call", {"name": "search_docs", "arguments": {
                "query": args.search, "top_k": 3}})
            payload = json.loads(_text(sr)) if _text(sr) else {}
            checks.append(("search_docs", not sr.get("isError"),
                           f"hits={((payload.get('data') or {}).get('count'))}"))

        stats = c.send("resources/read", {"uri": "rag://stats"})
        stats_body = json.loads(stats["contents"][0]["text"])
        checks.append(("resources/read", "meta" in stats_body and "mcp" in stats_body,
                       f"mcp_calls={stats_body['mcp']['calls']}"))

        prompt = c.send("prompts/get", {"name": "etf_research_report",
                                        "arguments": {"code": "515880", "topic": "demo"}})
        text = prompt["messages"][0]["content"]["text"]
        checks.append(("prompts/get", "515880" in text and "不构成投资建议" in text,
                       f"{len(text)} 字符"))
    finally:
        c.close()

    ok = 0
    for name, passed, detail in checks:
        print(f"{'PASS' if passed else 'FAIL'} {name:<16} {detail}")
        ok += int(passed)
    print(f"\n{ok}/{len(checks)} 项通过")
    return 0 if ok == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
