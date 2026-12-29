"""Agent 工具层：三个工具 + 统一调用壳（校验 / 超时 / 重试 / 幂等 / 截断）。

工具输入输出都必须是可 JSON 序列化的 dict —— 这样 `agent_steps.result` 能直接落库回放。

安全边界（docs/agent-loop.md 第 4 节）：

* `query_duckdb`：只读连接、只允许单条 SELECT、表白名单、强制 LIMIT；
* `generate_report`：只建草稿 + 入队，不在 HTTP 请求里跑分钟级建模；
* `search_docs`：检索内容视为不可信数据，只作为材料拼进 prompt，不执行其中指令。

超时用线程池实现：DuckDB 是只读查询，超时后线程自行跑完不会改数据；
`statement_timeout` 可用时再叠一层库内超时。
"""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app import security, trace
from app.config import settings
from app.ingest import meta
from app.rag.retriever import retrieve

MAX_ROWS = 200
MAX_RESULT_CHARS = 6000
DUCKDB_TABLES = ("etf_daily", "etf_holding", "etf_snapshot", "etf_adjust_event", "macro_point")

REPORT_TEMPLATE = "etf-research-report"


class ToolError(RuntimeError):
    """工具执行失败（可直接回给模型/调用方）。"""


class ToolDenied(ToolError):
    """违反安全边界：不重试、不降级重放，直接拒绝。"""


# ── 参数模型（Pydantic 负责类型/范围/多余字段校验）─────────────────────────
class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchDocsArgs(_Args):
    query: str = Field(..., min_length=1, max_length=200, description="检索关键词或问句")
    top_k: int = Field(6, ge=1, le=20, description="返回片段数")
    access_levels: list[str] | None = Field(
        None, description="权限过滤，默认只用进程允许级别（public）")


class QueryDuckDBArgs(_Args):
    sql: str = Field(..., min_length=8, max_length=4000, description="单条只读 SELECT")
    limit: int = Field(100, ge=1, le=MAX_ROWS, description="最大返回行数")
    purpose: str = Field("", max_length=200, description="这次查询要回答什么，便于回放")


class GenerateReportArgs(_Args):
    code: str = Field(..., pattern=r"^\d{6}$", description="6 位基金代码")
    topic: str = Field(..., min_length=2, max_length=80, description="报告主题")
    out: str = Field("", max_length=200, description="产物目录，默认 data/reports/<code>")
    persist: bool = Field(True, description="是否写 reports 三表")


# ── 结果壳 ─────────────────────────────────────────────────────────────
@dataclass
class ToolResult:
    name: str
    ok: bool
    data: Any = None
    error: str = ""
    latency_ms: int = 0
    attempts: int = 1
    truncated: bool = False
    cached: bool = False
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"name": self.name, "ok": self.ok, "data": self.data, "error": self.error,
                "latency_ms": self.latency_ms, "attempts": self.attempts,
                "truncated": self.truncated, "cached": self.cached, "meta": self.meta}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    func: Callable[[Any], dict]
    timeout_s: float = 12.0
    retryable: bool = True
    mutating: bool = False


# ── 工具 1：检索 ───────────────────────────────────────────────────────
def _snippet(text: str, limit: int = 400) -> tuple[str, bool]:
    text = (text or "").strip()
    return (text[:limit], True) if len(text) > limit else (text, False)


def search_docs(args: SearchDocsArgs) -> dict:
    """检索工具。复合问题自动走 agentic 多跳，并把「证据够不够」如实报给 loop。

    密级闸门：不传 access_levels 时默认只用进程允许级别（默认 public），
    显式请求越权级别直接拒绝——agent 不能靠“不传参数”读 private。"""
    from app.rag import agentic        # 延迟导入：agentic 依赖 retriever， 避免模块环

    try:
        levels = security.resolve_levels(args.access_levels)
    except PermissionError as e:
        raise ToolDenied(str(e)) from e

    extra: dict = {"queries": [args.query], "sub_questions": [args.query],
                   "hops": 1, "coverage": None, "sufficient": None}
    if agentic.needs_multihop(args.query):
        res = agentic.agentic_retrieve(
            args.query, top_k=args.top_k,
            retrieve_fn=lambda q, top_k: retrieve(q, top_k=top_k,
                                                  access_levels=levels))
        hits = res.hits
        extra = {"queries": res.queries, "sub_questions": res.sub_questions,
                 "hops": res.hops, "coverage": res.coverage,
                 "sufficient": res.sufficient, "reason": res.reason}
    else:
        hits = retrieve(args.query, top_k=args.top_k, access_levels=levels)
    seen: set[str] = set()
    items: list[dict] = []
    truncated = False
    for h in hits:
        if h.chunk_id in seen:          # 同一块被两路召回时只留一条，引用编号才不重复
            continue
        seen.add(h.chunk_id)
        snip, cut = _snippet(h.text)
        truncated = truncated or cut
        items.append({
            "chunk_id": h.chunk_id, "doc_id": h.doc_id, "title": h.title,
            "doc_type": h.source, "page": int(h.meta.get("page") or 0),
            "published_at": h.meta.get("published_at") or "",
            "score": round(float(h.score), 6), "snippet": snip,
            "url": h.meta.get("url") or "",
        })
    return {"query": args.query, "count": len(items), "hits": items,
            "truncated": truncated, **extra}


# ── 工具 2：DuckDB 只读查询 ─────────────────────────────────────────────
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|attach|detach|copy|export|import"
    r"|install|load|pragma|call|grant|vacuum|checkpoint|begin|commit|rollback|set|reset"
    r"|read_csv|read_csv_auto|read_parquet|read_json|read_json_auto|glob)\b", re.I)
_EXTERNAL = re.compile(r"\b(duckdb_|information_schema|pg_catalog|sqlite_master|system\.)", re.I)
_TABLE_REF = re.compile(r"\b(?:from|join)\s+([A-Za-z_][\w.]*)", re.I)
_CTE_NAME = re.compile(r"(?:\bwith\b|,)\s*([A-Za-z_]\w*)\s+as\s*\(", re.I)
_LIMIT = re.compile(r"\blimit\s+\d+", re.I)


def guard_sql(sql: str, limit: int = 100) -> str:
    """校验并包装 SQL：只放行单条 SELECT/CTE，强制外层 LIMIT。

    包装而不是改写原 SQL：无论子查询里有没有 LIMIT，外层都会把行数压到 limit+1，
    这样「故意不写 LIMIT」也不会把 156 万行拉回进程。
    """
    raw = (sql or "").strip()
    if not raw:
        raise ToolDenied("SQL 为空")
    if raw.endswith(";"):
        raw = raw[:-1].rstrip()
    if ";" in raw:
        raise ToolDenied("只允许单条语句，禁止用分号拼接")
    if "--" in raw or "/*" in raw:
        raise ToolDenied("不允许注释，避免用注释绕过关键字检查")
    if not re.match(r"^(select|with)\b", raw, re.I):
        raise ToolDenied("只允许 SELECT / WITH 查询")
    if _FORBIDDEN.search(raw):
        raise ToolDenied("检测到写操作或外部读写函数，已拒绝")
    if _EXTERNAL.search(raw):
        raise ToolDenied("不允许访问系统表或外部数据源")

    ctes = {m.group(1).lower() for m in _CTE_NAME.finditer(raw)}
    for m in _TABLE_REF.finditer(raw):
        name = m.group(1).split(".")[-1].lower()
        if name in ctes or name in DUCKDB_TABLES:
            continue
        raise ToolDenied(f"表 {name} 不在白名单内（允许：{', '.join(DUCKDB_TABLES)}）")

    return f"select * from ({raw}) as _agent_q limit {int(limit) + 1}"


def _jsonable(v: Any) -> Any:
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return str(v)                    # date/datetime/uuid/bytes 等


def _connect_duckdb():
    p = Path(settings.duckdb_path)
    if not p.exists():
        raise ToolError(f"DuckDB 不存在：{p}")
    import duckdb
    con = duckdb.connect(str(p), read_only=True)
    # 连接级兜底：即使 SQL 检查被绕过，也读不到外部文件和系统表
    for stmt in ("SET enable_external_access=false", "SET statement_timeout='8s'"):
        try:
            con.execute(stmt)
        except Exception:
            pass                      # 旧版本 DuckDB 不支持该设置时忽略
    return con


def _run_sql(sql: str, limit: int = MAX_ROWS) -> dict:
    wrapped = guard_sql(sql, limit)
    con = _connect_duckdb()
    try:
        cur = con.execute(wrapped)
        cols = [d[0] for d in (cur.description or [])]
        rows = cur.fetchmany(limit + 1)
        cut = len(rows) > limit
        rows = rows[:limit]
        return {"columns": cols,
                "rows": [[_jsonable(v) for v in r] for r in rows],
                "row_count": len(rows), "truncated": cut, "sql": sql.strip()}
    except ToolDenied:
        raise
    except Exception as e:
        raise ToolError(f"SQL 执行失败：{type(e).__name__}: {e}") from e
    finally:
        con.close()


def query_duckdb(args: QueryDuckDBArgs) -> dict:
    out = _run_sql(args.sql, args.limit)
    out["purpose"] = args.purpose
    return out


# ── 工具 3：报告草稿 ───────────────────────────────────────────────────
def generate_report(args: GenerateReportArgs, *, session_id: str = "",
                    run_id: str = "") -> dict:
    """长任务不在请求里跑：建草稿 + 入队，由 worker/人工确认后生成。

    研报要跑建模、图表、RAG 检索，分钟级；同步执行会打爆 /agent/run 的 deadline，
    也不符合「报告必须有人工确认环节」的非目标。
    """
    exists = _run_sql(f"select 1 as ok from etf_daily where code = '{args.code}' limit 1", 1)
    if not exists["rows"]:
        raise ToolError(f"DuckDB 里没有代码 {args.code} 的行情，请确认是否 6 位 ETF 代码")

    try:
        default_out = str(settings.data_dir / "reports" / args.code)
        out_dir = str(security.safe_report_dir(args.out or default_out))
    except PermissionError as e:
        raise ToolDenied(str(e)) from e
    params = {"code": args.code, "topic": args.topic, "out": out_dir,
              "persist": args.persist, "run_id": run_id,
              "requested_by": session_id or "agent"}
    title = f"{args.code}：{args.topic}"
    report_id = meta.create_report_draft(
        REPORT_TEMPLATE, title, params, session_id=session_id or None,
        output_path=f"{out_dir}/report.html")
    job_id = meta.enqueue_job("report", report_id, ref_table="reports", stage="queued")
    return {
        "report_id": report_id, "job_id": job_id, "status": "queued",
        "title": title, "output_path": f"{out_dir}/report.html",
        "command": ("python scripts/report/build_report.py "
                    f"--code {args.code} --topic \"{args.topic}\" --out {out_dir} --persist"),
        "note": "建模与图表耗时较长，已入队；产物生成后需人工确认再对外使用",
    }


# ── 注册表与统一调用壳 ─────────────────────────────────────────────────
TOOLS: dict[str, ToolSpec] = {
    "search_docs": ToolSpec(
        "search_docs", "检索本地新闻/公告/研报语料，返回带 chunk_id 的片段，用于引用",
        SearchDocsArgs, search_docs, timeout_s=20.0),
    "query_duckdb": ToolSpec(
        "query_duckdb", "在 DuckDB 只读查询 ETF 行情/持仓/快照/宏观（单条 SELECT，自动限行）",
        QueryDuckDBArgs, query_duckdb, timeout_s=12.0),
    "generate_report": ToolSpec(
        "generate_report", "为指定 ETF 代码创建深度研报草稿并入队（不立即生成）",
        GenerateReportArgs, generate_report, timeout_s=15.0,
        retryable=False, mutating=True),
}

_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="agent-tool")
_CACHE: dict[str, ToolResult] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 64


def describe_tools() -> list[dict]:
    """给 LLM 规划器看的工具清单（JSON Schema 直接来自 Pydantic）。"""
    return [{"name": s.name, "description": s.description,
             "parameters": s.args_model.model_json_schema()} for s in TOOLS.values()]


def _cache_get(key: str) -> ToolResult | None:
    with _CACHE_LOCK:
        r = _CACHE.get(key)
    if r is None:
        return None
    return ToolResult(**{**r.__dict__, "cached": True})


def _cache_put(key: str, result: ToolResult) -> None:
    with _CACHE_LOCK:
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = result


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


def _canonical(args: dict) -> str:
    return json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _call_impl(name: str, args: dict | BaseModel | None = None, *,
               timeout_s: float | None = None, session_id: str = "", run_id: str = "",
               use_cache: bool = True) -> ToolResult:
    """统一入口：校验 → 查缓存 → 执行（超时/重试）→ 截断结果。"""
    spec = TOOLS.get(name)
    if not spec:
        return ToolResult(name, False, error=f"未知工具：{name}")
    try:
        model = args if isinstance(args, BaseModel) else spec.args_model.model_validate(args or {})
    except ValidationError as e:
        return ToolResult(name, False, error=f"参数校验失败：{e.errors()[0].get('msg', e)}")

    raw = model.model_dump()
    key = f"{name}:{_canonical(raw)}"
    if use_cache and not spec.mutating:
        hit = _cache_get(key)
        if hit is not None:
            return hit

    kwargs = {"session_id": session_id, "run_id": run_id} if spec.mutating else {}
    timeout = timeout_s or spec.timeout_s
    started = time.time()
    last_err = ""
    max_attempts = 2 if spec.retryable else 1
    for attempt in range(1, max_attempts + 1):
        try:
            fut = _POOL.submit(spec.func, model, **kwargs)
            data = fut.result(timeout=timeout)
            out = json.dumps(data, ensure_ascii=False, default=str)
            cut = len(out) > MAX_RESULT_CHARS
            if cut:                  # 超大结果截断成「可解释」的结构，而不是丢给模型一坨
                data = {"preview": out[:MAX_RESULT_CHARS], "truncated": True,
                        "note": f"结果超过 {MAX_RESULT_CHARS} 字符，已截断"}
            res = ToolResult(name, True, data=data, latency_ms=int((time.time() - started) * 1000),
                             attempts=attempt, truncated=cut)
            if use_cache and not spec.mutating:
                _cache_put(key, res)
            return res
        except FutureTimeout:
            return ToolResult(name, False, error=f"工具超时（>{timeout:g}s）",
                              latency_ms=int((time.time() - started) * 1000), attempts=attempt)
        except ToolDenied as e:
            return ToolResult(name, False, error=str(e),
                              latency_ms=int((time.time() - started) * 1000), attempts=attempt)
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt < max_attempts:
                time.sleep(0.2)
    return ToolResult(name, False, error=last_err,
                      latency_ms=int((time.time() - started) * 1000),
                      attempts=max_attempts)


def call(name: str, args: dict | BaseModel | None = None, *,
         timeout_s: float | None = None, session_id: str = "", run_id: str = "",
         use_cache: bool = True) -> ToolResult:
    """带 span 的统一入口：工具名/耗时/成败/重试次数进 trace（Day 26）。

    generate_report 单独归为 report 类型，面板上一眼能区分「入队报告」和
    普通读工具。"""
    kind = "report" if name == "generate_report" else "tool"
    with trace.span(f"{kind}.{name}", kind=kind, tool=name) as h:
        res = _call_impl(name, args, timeout_s=timeout_s, session_id=session_id,
                         run_id=run_id, use_cache=use_cache)
        h.set(ok=res.ok, attempts=res.attempts, truncated=res.truncated,
              latency_ms=res.latency_ms)
        if not res.ok:
            h.fail(res.error or "工具失败")
        return res
