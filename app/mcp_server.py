"""MCP stdio server：把工具、只读资源、报告 prompt 暴露给任意 MCP 客户端。

为什么手写而不是装官方 SDK：

* 协议本身很简单（JSON-RPC 2.0 + 换行分帧），服务端只需要 initialize、
  tools/*、resources/*、prompts/* 这几个方法；
* 不引入新依赖，镜像不用重建，也不会和 FastAPI 的 pydantic/starlette 版本打架；
* 权限与审计必须和现有 `tools.call` / `meta.log_mcp_call` 长在一起，
  SDK 的装饰器反而多一层。

安全边界（Day 14 的测试项）：

* `MCP_ALLOWED_LEVELS`（默认 `public`）：`search_docs` 只能检索允许的权限级别，
  越权请求直接报错，不降级；
* `MCP_ALLOW_WRITE`（默认 false）：`generate_report` 会写 `reports/jobs`，
  未显式开启时拒绝；
* 所有 `tools/call` 都过 `tools.guard_sql` 与 Pydantic 校验；
* 每次调用写 `mcp_calls` 审计（只存参数摘要，不落原文）。

用法：
  python -m app.mcp_server                 # stdio，供 MCP 客户端拉起
  MCP_ALLOWED_LEVELS=public,internal python -m app.mcp_server
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from app.agent import tools
from app.config import settings
from app.ingest import meta

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "rag-agent", "version": "0.4.0"}

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "eval"

ALLOWED_LEVELS = tuple(x.strip() for x in
                       os.environ.get("MCP_ALLOWED_LEVELS", "public").split(",") if x.strip())
ALLOW_WRITE = os.environ.get("MCP_ALLOW_WRITE", "false").strip().lower() in ("1", "true", "yes")

PROMPT_REPORT = """你是 ETF 投研分析师。请按以下要求撰写《{topic}》深度报告（标的 {code}）：

1. 结论先行：给出 3-5 条投资要点，每条带数字（收益/波动/回撤/持仓纯度）。
2. 数据口径：收益、回撤、波动必须按复权净值计算，写清区间（近一年/近三年/成立以来）。
3. 结构：行业逻辑 → 产品与持仓 → 量化分析 → 风险提示；每个定性判断附 [n] 引用。
4. 合规：不写“买入/稳赚/必涨”，结尾附“不构成投资建议”。
5. 先用 search_docs 找证据、query_duckdb 取数，再动笔；数字只能来自工具结果。
"""


class McpError(Exception):
    """协议层错误：code 用 JSON-RPC 标准码。"""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class McpToolError(McpError):
    """工具级拒绝（越权/写保护）：按 MCP 规范返回 isError 结果而不是协议错误。

    区别很重要：协议错误通常被客户端当成传输故障，message 不一定进模型上下文；
    而 `isError: true` 会作为工具结果交给模型，让它知道「能调但被禁止」。
    """


def _log(msg: str) -> None:
    """协议只走 stdout；日志一律 stderr，避免污染 JSON-RPC 流。"""
    print(msg, file=sys.stderr, flush=True)


def _levels(requested: list[str] | None) -> list[str]:
    if not requested:
        return list(ALLOWED_LEVELS)
    bad = [x for x in requested if x not in ALLOWED_LEVELS]
    if bad:
        raise McpToolError(-32602,
                           f"越权：{bad} 不在允许的权限级别 {list(ALLOWED_LEVELS)}")
    return list(requested)


def _tool_specs() -> list[dict]:
    return [{
        "name": spec.name,
        "description": spec.description,
        "inputSchema": spec.args_model.model_json_schema(),
    } for spec in tools.TOOLS.values()]


def _call_tool(name: str, args: dict) -> dict:
    if name not in tools.TOOLS:
        raise McpError(-32602, f"未知工具：{name}")
    args = dict(args or {})

    if name == "search_docs":
        args["access_levels"] = _levels(args.get("access_levels"))
    if name == "generate_report" and not ALLOW_WRITE:
        raise McpToolError(-32602,
                           "写操作未开启：设置 MCP_ALLOW_WRITE=true 后才允许创建报告草稿")

    res = tools.call(name, args, timeout_s=settings.agent_tool_timeout)
    payload = res.to_dict()
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False,
                                                          default=str)}],
        "isError": not res.ok,
        "structuredContent": payload,
    }


# ── 资源 ────────────────────────────────────────────────────────────────
def _resources() -> list[dict]:
    return [
        {"uri": "rag://stats", "name": "知识库统计", "mimeType": "application/json",
         "description": "文档/块/待补向量/任务与来源状态"},
        {"uri": "rag://eval/agent-baseline", "name": "Agent 基线",
         "mimeType": "application/json", "description": "Week 1 30 条评估集结果"},
        {"uri": "rag://eval/retrieval-baseline", "name": "检索基线",
         "mimeType": "application/json", "description": "向量/关键词/混合/重排四路对比"},
        {"uri": "rag://docs/{doc_id}", "name": "文档详情",
         "mimeType": "application/json", "description": "按 id 读取文档元数据与块"},
        {"uri": "rag://reports/{report_id}", "name": "报告草稿",
         "mimeType": "text/markdown", "description": "按 id 读取 reports.narrative_md"},
    ]


def _read_json(path: Path) -> dict:
    if not path.exists():
        raise McpError(-32602, f"资源不存在：{path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_resource(uri: str) -> dict:
    if uri == "rag://stats":
        from app.rag.retriever import get_store
        try:
            vectors: int | None = get_store().count()
        except Exception:               # 向量库不可达时降级：meta 部分仍然可用
            vectors = None
        body = {"meta": meta.stats(), "mcp": meta.mcp_stats(), "vectors": vectors}
        return {"uri": uri, "mimeType": "application/json",
                "text": json.dumps(body, ensure_ascii=False, default=str)}
    if uri.startswith("rag://eval/"):
        name = uri.rsplit("/", 1)[-1]
        return {"uri": uri, "mimeType": "application/json",
                "text": json.dumps(_read_json(EVAL_DIR / f"{name}.json"),
                                   ensure_ascii=False)}
    if uri.startswith("rag://docs/"):
        doc_id = uri.rsplit("/", 1)[-1]
        if not doc_id.isdigit():
            raise McpError(-32602, "doc_id 必须是数字")
        doc = meta.find_document(int(doc_id))
        if not doc:
            raise McpError(-32602, "文档不存在或已删除")
        if doc.get("access_level") not in ALLOWED_LEVELS:
            raise McpError(-32602, f"越权：文档权限 {doc.get('access_level')} 不在允许范围")
        body = {"document": doc, "chunks": meta.chunks_of_doc(int(doc_id))}
        return {"uri": uri, "mimeType": "application/json",
                "text": json.dumps(body, ensure_ascii=False, default=str)}
    if uri.startswith("rag://reports/"):
        rid = uri.rsplit("/", 1)[-1]
        if not rid.isdigit():
            raise McpError(-32602, "report_id 必须是数字")
        row = meta.get_report(int(rid))
        if not row:
            raise McpError(-32602, "报告不存在")
        return {"uri": uri, "mimeType": "text/markdown",
                "text": (row.get("narrative_md") or "")[:20000]}
    raise McpError(-32602, f"未知资源：{uri}")


# ── 协议 ────────────────────────────────────────────────────────────────
class Server:
    def __init__(self) -> None:
        self.initialized = False

    def handle(self, req: Any) -> dict | None:
        """返回响应；通知（无 id）返回 None。协议错误抛 McpError。"""
        if not isinstance(req, dict) or req.get("jsonrpc") != "2.0":
            raise McpError(-32600, "非法请求：需要 JSON-RPC 2.0")
        method = req.get("method")
        rid = req.get("id")
        params = req.get("params") or {}

        if method == "initialize":
            self.initialized = True
            result = {
                "protocolVersion": params.get("protocolVersion") or PROTOCOL_VERSION,
                "serverInfo": SERVER_INFO,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                    "prompts": {"listChanged": False},
                },
                "instructions": "rag-agent：本地 ETF 投研知识库。先 search_docs 找证据，"
                                "再用 query_duckdb 取数；写操作（报告草稿）默认关闭。",
            }
        elif method in ("notifications/initialized", "notifications/cancelled"):
            return None
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            if not self.initialized:
                raise McpError(-32002, "服务未初始化：先发送 initialize")
            result = {"tools": _tool_specs()}
        elif method == "tools/call":
            if not self.initialized:
                raise McpError(-32002, "服务未初始化：先发送 initialize")
            name = params.get("name") or ""
            args = params.get("arguments") or {}
            if not isinstance(args, dict):
                raise McpError(-32602, "arguments 必须是对象")
            result = _call_tool(name, args)
        elif method == "resources/list":
            if not self.initialized:
                raise McpError(-32002, "服务未初始化：先发送 initialize")
            result = {"resources": _resources()}
        elif method == "resources/read":
            if not self.initialized:
                raise McpError(-32002, "服务未初始化：先发送 initialize")
            uri = params.get("uri") or ""
            content = _read_resource(uri)
            result = {"contents": [content]}
        elif method == "prompts/list":
            if not self.initialized:
                raise McpError(-32002, "服务未初始化：先发送 initialize")
            result = {"prompts": [{
                "name": "etf_research_report",
                "description": "生成 ETF 深度研报的工作指令（非直接成文）",
                "arguments": [
                    {"name": "code", "description": "6 位基金代码", "required": True},
                    {"name": "topic", "description": "报告主题", "required": True},
                ],
            }]}
        elif method == "prompts/get":
            if not self.initialized:
                raise McpError(-32002, "服务未初始化：先发送 initialize")
            args = params.get("arguments") or {}
            code = str(args.get("code") or "515880")
            topic = str(args.get("topic") or "AI 算力与光互联")
            text = PROMPT_REPORT.format(code=code, topic=topic)
            result = {"description": f"{code} {topic}",
                      "messages": [{"role": "user",
                                    "content": {"type": "text", "text": text}}]}
        else:
            raise McpError(-32601, f"未实现的方法：{method}")

        if rid is None:
            return None
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    def dispatch(self, req: Any) -> dict | None:
        """带审计与错误包装的入口：工具/资源调用失败要能追溯，但不能泄露堆栈。"""
        method = req.get("method") if isinstance(req, dict) else ""
        tool = ""
        args: Any = None
        if isinstance(req, dict) and method == "tools/call":
            params = req.get("params") or {}
            tool = params.get("name") or ""
            args = params.get("arguments")
        elif isinstance(req, dict) and method == "resources/read":
            args = (req.get("params") or {}).get("uri")
        t0 = time.time()
        ok, err = True, ""
        try:
            return self.handle(req)
        except McpToolError as e:       # 工具执行错误：结果级 isError，模型可读
            ok, err = False, e.message
            return _tool_error(req.get("id") if isinstance(req, dict) else None, e.message)
        except McpError as e:
            ok, err = False, e.message
            return _error(req.get("id") if isinstance(req, dict) else None, e.code, e.message)
        except Exception as e:                      # 未预期异常：日志留栈，客户端只拿摘要
            ok, err = False, f"{type(e).__name__}: {e}"
            _log(traceback.format_exc())
            return _error(req.get("id") if isinstance(req, dict) else None,
                          -32603, f"内部错误：{type(e).__name__}")
        finally:
            if method in ("tools/call", "resources/read"):
                try:
                    meta.log_mcp_call(method, tool, args, ok=ok, error=err,
                                      latency_ms=int((time.time() - t0) * 1000))
                except Exception:
                    _log("[mcp] 审计写入失败")


def _error(rid: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def _tool_error(rid: Any, message: str) -> dict:
    """工具执行失败：用 result.isError 表达，形状与正常 tools/call 一致。"""
    payload = {"ok": False, "error": message}
    return {"jsonrpc": "2.0", "id": rid, "result": {
        "content": [{"type": "text",
                     "text": json.dumps(payload, ensure_ascii=False)}],
        "isError": True,
        "structuredContent": payload,
    }}


def serve_stdio() -> int:
    meta.init_db()
    server = Server()
    _log(f"[mcp] rag-agent 已启动：levels={ALLOWED_LEVELS} write={ALLOW_WRITE}")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            resp: dict | None = _error(None, -32700, "JSON 解析失败")
        else:
            resp = server.dispatch(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False, default=str) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve_stdio())
