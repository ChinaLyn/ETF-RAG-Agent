"""FastAPI 入口：健康检查、入库（上传/单篇/采集）、检索、问答、任务与统计。

分层约定（数据库设计.md 第 7 节）：

* HTTP 层只做参数校验与拼装，不写 SQL、不碰 Milvus；
* 入库一律走 `app.ingest.indexer.ingest_document`，和 worker 是同一条路径；
* 慢活（PDF 解析、大批 embedding）入队给 worker，HTTP 只返回任务号。
"""
from __future__ import annotations

import json
import hmac
import queue
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import (Depends, FastAPI, File, Header, HTTPException, Query,
                     Request, UploadFile)
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import security, trace
from app.agent import events, llm
from app.agent import loop as agent_loop
from app.agent.planner import get_planner
from app.config import settings
from app.ingest import collector, indexer, market_sync, meta
from app.ingest import upload as upload_mod
from app.rag.retriever import get_store, retrieve
from app.rag.store import MilvusStore
from app.schema import Document

APP_VERSION = "0.4.0"


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.ensure_dirs()
    meta.init_db()
    collector.register_sources()
    yield


app = FastAPI(title="rag-agent", version=APP_VERSION, lifespan=lifespan,
              # /docs 要留给「文档列表」接口；Swagger 改到 /api-docs
              docs_url="/api-docs", redoc_url=None)

# 前端静态页：参考 smart-search-agent 的做法，FastAPI 直接托管 web/ 目录
WEB_DIR = Path(__file__).resolve().parent / "web"
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.middleware("http")
async def trace_http(request: Request, call_next):
    """每个业务请求一条 trace；面板/静态资源自身不追踪，避开自己看自己。"""
    path = request.url.path
    if not settings.trace_enabled or path.startswith(
            ("/static", "/traces", "/healthz", "/readyz")):
        return await call_next(request)
    with trace.span(f"{request.method} {path}", kind="http",
                    method=request.method, path=path) as h:
        resp = await call_next(request)
        h.set(status_code=resp.status_code)
        if resp.status_code >= 500:
            trace.mark_error(f"HTTP {resp.status_code}")
        return resp


def _require_admin(x_admin_token: str = Header(default=""), token: str = "") -> None:
    """管理接口令牌：`ADMIN_TOKEN` 为空=开发模式放行，否则要 header 或 ?token=。

    面板是 trace 数据的读取口（含用户 question），生产必须配 ADMIN_TOKEN；
    其他业务接口的鉴权留给 Day 29 反向代理统一处理。"""
    expected = settings.admin_token
    if not expected:
        return
    given = x_admin_token or token
    if not given or not hmac.compare_digest(given, expected):
        raise HTTPException(401, "需要管理员 token：X-Admin-Token 或 ?token=")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


class IndexReq(BaseModel):
    title: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1, max_length=200000)
    source: str = "upload"
    published_at: str = ""
    url: str = ""
    access_level: str = "public"


class ChatReq(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str = ""
    top_k: int | None = None
    access_levels: list[str] | None = None


class AgentRunReq(BaseModel):
    """0 表示用服务端默认值；deadline 上限 2 分钟，避免拖死 HTTP 连接。"""

    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str = ""
    max_turns: int = Field(0, ge=0, le=8)
    deadline_ms: int = Field(0, ge=0, le=120000)
    planner: str = ""                    # rule | llm | auto，空=服务端配置
    engine: Literal["", "loop", "graph"] = ""   # 空=AGENT_ENGINE 配置
    approval: bool | None = None         # HITL 恢复：None=只查询中断状态，True 放行 / False 拒绝
    resume_run_id: str = ""
    require_approval: bool | None = None  # 写工具是否需要审批；None=AGENT_REQUIRE_APPROVAL


class MemoryReq(BaseModel):
    """写入一条记忆。同 key 不同值默认落 conflicted，不覆盖旧值。"""

    scope: str = Field("session", pattern=r"^(session|project|user)$")
    scope_id: str = Field("", max_length=64)
    kind: str = Field("preference", pattern=r"^(preference|fact|project)$")
    key: str = Field(..., min_length=1, max_length=64)
    value: str = Field(..., min_length=1, max_length=2000)
    source: str = Field("user", max_length=32)
    confidence: float = Field(0.7, ge=0, le=1)
    ttl_days: int = Field(0, ge=0, le=3650)
    resolve_conflict: bool = False


@lru_cache(maxsize=1)
def _graph_available() -> bool:
    """graph 引擎是可选依赖：没装 langgraph 时 loop 路径必须照常可用。"""
    try:
        from app.agent import graph as _graph  # noqa: F401
        return True
    except ImportError:
        return False


def _load_graph_engine():
    """惰性导入：langgraph 缺失时给出明确指引，而不是让整个服务起不来。"""
    try:
        from app.agent import graph as agent_graph
        return agent_graph
    except ImportError as e:
        raise HTTPException(
            400, "graph 引擎不可用：未安装 langgraph（本地 pip install -r requirements-graph.txt）"
        ) from e


# ── 健康与统计 ──────────────────────────────────────────────────────────
@app.get("/healthz")
def healthz() -> dict:
    # 探活本身不能抛：store 构造/查询失败要映射成降级原因，而不是把 /healthz 打成 500
    try:
        st = get_store()
        vectors = st.count()
        store_name = type(st).__name__
    except Exception as e:
        st, vectors, store_name = None, -1, f"unavailable:{type(e).__name__}"
    if isinstance(vectors, bool) or not isinstance(vectors, int):
        vectors = -1
    # 降级判定只在「配置了 milvus」时生效：本地 STORE=memory 是合法模式，不算降级。
    # HTTP 仍返回 200（容器 healthcheck 只看状态码），监控按 status/degraded 字段报警。
    milvus_configured = settings.store.strip().lower() == "milvus"
    degraded: list[str] = []
    if milvus_configured:
        if st is None:
            degraded.append("milvus_unreachable")        # 探活异常（get_store/count 抛错）
        elif not isinstance(st, MilvusStore):
            degraded.append("milvus_fallback_memory")   # 启动时连不上，静默降级成内存库
        elif vectors < 0:
            degraded.append("milvus_unreachable")        # 运行中查询失败（count 返回 -1）
        elif vectors == 0:
            degraded.append("vectors_empty")             # 集合未建/未加载/被清空
    info = {
        "status": "degraded" if degraded else "ok",
        "degraded": degraded,
        "version": APP_VERSION,
        "store": store_name,
        "milvus_uri": settings.milvus_uri if milvus_configured else "",
        "embed_provider": settings.embed_provider,
        "embed_dim": settings.embed_dim,
        "text_model": settings.text_model,
        "llm_mode": settings.llm_mode,
        "local_model": settings.local_llm_model if settings.llm_mode in ("local", "auto") else "",
        "vision_model": settings.vision_model,
        "vision_enabled": settings.vision_enabled,
        "vision_api": settings.vision_api,
        # 只报是否配上，不回显 key 本体
        "keys": {
            "deepseek": bool(settings.text_key),
            "dashscope": bool(settings.embed_key),
            "vision": bool(settings.vision_key),
        },
        "vectors": vectors,
        "agent_engine": settings.agent_engine,
        "graph_available": _graph_available(),
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    try:
        info["meta"] = meta.stats()
    except Exception as e:      # 元数据库还没初始化时不拖垮健康检查
        info["meta_error"] = f"{type(e).__name__}: {e}"
    return info


@app.get("/readyz")
def readyz() -> JSONResponse:
    """就绪探针：/healthz 是 liveness（永远 200），这里把 degraded 映射成 503。

    负载均衡/监控 用本端点；容器 HEALTHCHECK 仍看 /healthz（Milvus 挂了
    重启容器也修不好，不应把容器判死触发无意义重启）。
    """
    info = healthz()
    return JSONResponse(info, status_code=200 if info["status"] == "ok" else 503)


@app.get("/stats")
def stats() -> dict:
    return {"meta": meta.stats(), "source": collector.source_status(),
            "market": market_sync.status()}


# ── 入库 ────────────────────────────────────────────────────────────────
@app.post("/index")
def index(req: IndexReq) -> dict:
    doc = Document(title=req.title, text=req.text, source=req.source,
                   published_at=req.published_at, url=req.url,
                   doc_type=req.source, access_level=req.access_level)
    try:
        return {"ok": True, **indexer.ingest_document(doc, origin=req.source)}
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}") from e


@app.post("/upload")
async def upload(file: UploadFile = File(...), access_level: str = "public") -> dict:
    data = await file.read()
    try:
        r = upload_mod.save(file.filename or "upload.bin", data, access_level=access_level)
    except upload_mod.UploadTooLarge as e:
        raise HTTPException(413, str(e)) from e
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}") from e
    return {"ok": True, **r,
            "hint": "已在队列，worker 抽取正文后自动切块入库；轮询 /docs/{id} 看 status"}


@app.get("/docs")
def docs(status: str = "", limit: int = 50, offset: int = 0) -> dict:
    rows = meta.list_documents(status=status, limit=min(limit, 500), offset=offset)
    keys = ("id", "doc_key", "origin", "doc_type", "title", "status", "media",
            "access_level", "published_at", "error", "created_at")
    return {"total": meta.count_documents(),
            "items": [{k: r.get(k) for k in keys} for r in rows]}


@app.get("/docs/{doc_id}")
def doc_detail(doc_id: int) -> dict:
    d = meta.find_document(doc_id)
    if not d:
        raise HTTPException(404, "文档不存在或已删除")
    return {"document": d,
            "chunks": meta.count_chunks_of_doc(doc_id),
            "uploads": meta.uploads_of_doc(doc_id)}


@app.post("/docs/{doc_id}/reindex")
def doc_reindex(doc_id: int) -> dict:
    try:
        return {"ok": True, **indexer.reindex_document(doc_id)}
    except ValueError as e:
        raise HTTPException(404, str(e)) from e
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}") from e


# ── 报告库（Week 2 补全：历史报告列表 / 查看 / 下载 HTML）────────────────
_REPORT_BASE = (Path(settings.data_dir) / "reports").resolve()


def _report_file(row: dict, *, required: bool = False) -> Path | None:
    """报告产物必须落在 data/reports 下，防目录穿越；缺失时按需 404。"""
    raw = (row.get("output_path") or "").strip()
    if not raw:
        if required:
            raise HTTPException(404, "报告还没有产物文件")
        return None
    root = Path(__file__).resolve().parents[2]
    p = Path(raw)
    p = (p if p.is_absolute() else root / p).resolve()
    if _REPORT_BASE not in p.parents:
        raise HTTPException(400, "报告产物路径不合法")
    if required and not p.exists():
        raise HTTPException(404, "报告产物文件不存在")
    return p


def _report_or_404(report_id: int) -> dict:
    row = meta.get_report(report_id)
    if not row:
        raise HTTPException(404, "报告不存在")
    return row


@app.get("/reports")
def reports_list(limit: int = 50) -> dict:
    """报告库列表：状态、图表/引用计数、产物是否可下载。"""
    items = []
    for r in meta.list_reports(min(max(limit, 1), 200)):
        f = _report_file(r)
        exists = bool(f and f.exists())
        items.append({
            "id": r["id"], "title": r.get("title") or "",
            "status": r.get("status") or "", "template_id": r.get("template_id") or "",
            "created_at": r.get("created_at") or "", "finished_at": r.get("finished_at") or "",
            "assets": int(r.get("n_assets") or 0), "citations": int(r.get("n_citations") or 0),
            "available": exists,
            "size_kb": round(f.stat().st_size / 1024) if exists else 0,
        })
    return {"items": items}


@app.get("/reports/{report_id}")
def report_item(report_id: int) -> dict:
    row = _report_or_404(report_id)
    f = _report_file(row)
    return {"report": {**row, "available": bool(f and f.exists())},
            "assets": meta.report_assets(report_id),
            "citations": meta.report_citations(report_id)}


@app.get("/reports/{report_id}/view", include_in_schema=False)
def report_view(report_id: int) -> FileResponse:
    """浏览器内联打开报告（打印 / 导出 PDF 在报告页里操作）。"""
    f = _report_file(_report_or_404(report_id), required=True)
    if not f:
        raise HTTPException(404, "报告产物文件不存在")
    return FileResponse(f, media_type="text/html")


@app.get("/reports/{report_id}/download")
def report_download(report_id: int) -> FileResponse:
    row = _report_or_404(report_id)
    f = _report_file(row, required=True)
    if not f:
        raise HTTPException(404, "报告产物文件不存在")
    name = f"{row.get('template_id') or 'report'}-{report_id}.html"
    return FileResponse(f, media_type="text/html", filename=name)


@app.delete("/docs/{doc_id}")
def doc_delete(doc_id: int) -> dict:
    if not meta.find_document(doc_id):
        raise HTTPException(404, "文档不存在或已删除")
    try:
        return {"ok": True, **indexer.purge_document(doc_id)}
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}") from e


# ── 检索与问答 ──────────────────────────────────────────────────────────
@app.get("/search")
def search(q: str = Query(..., min_length=1, max_length=500), top_k: int = 5,
           access_level: str = "") -> dict:
    try:
        levels = security.resolve_levels([access_level] if access_level else None)
    except PermissionError as e:
        raise HTTPException(403, str(e)) from e
    hits = retrieve(q, top_k=top_k, access_levels=levels)
    return {
        "query": q,
        "hits": [{"chunk_id": h.chunk_id, "doc_id": h.doc_id, "score": round(h.score, 6),
                  "doc_type": h.source, "title": security.redact(h.title),
                  "page": h.meta.get("page", 0),
                  "published_at": h.meta.get("published_at", ""),
                  "text": security.redact(h.text[:300])} for h in hits],
    }


@app.post("/chat")
def chat(req: ChatReq) -> dict:
    sid = req.session_id or f"s-{uuid.uuid4().hex[:12]}"
    trace.annotate(session_id=sid)
    meta.ensure_session(sid)
    meta.add_message(sid, "user", req.question)

    # 用 recall_k 召回（写引用日志），真正进 prompt 的只有 final_k 条 —— 两者之差
    # 就是「召回到了但被上下文挤掉」，message_citations.used 里能直接数出来
    try:
        levels = security.resolve_levels(req.access_levels)
    except PermissionError as e:
        raise HTTPException(403, str(e)) from e
    hits = retrieve(req.question, top_k=settings.recall_k, access_levels=levels)
    used = hits[:req.top_k or settings.final_k]

    t0 = time.time()
    try:
        text, usage = llm.answer(req.question, used,
                                 history=meta.recent_messages(sid, 8))
    except llm.LLMError as e:
        meta.add_message(sid, "assistant", f"[生成失败] {e}", status="error")
        raise HTTPException(503, str(e)) from e
    latency = int((time.time() - t0) * 1000)
    # 输出过滤：材料里若夹带密钥，不原样回给调用方，也不落库（Day 22 登记的缺口）
    text = security.redact(text)

    items = []
    for i, h in enumerate(hits, 1):
        items.append({
            "kind": "text", "chunk_id": h.chunk_id,
            "doc_id": int(h.doc_id) if str(h.doc_id).isdigit() else None,
            "rank": i, "score": h.score, "source": "vector",
            "quote": security.redact((h.text or "")[:300]), "used": i <= len(used),
        })
    mid = meta.add_message(
        sid, "assistant", text, tokens_in=int(usage.get("prompt_tokens") or 0),
        tokens_out=int(usage.get("completion_tokens") or 0),
        latency_ms=latency, citations=items)

    return {
        "ok": True, "session_id": sid, "message_id": mid, "answer": text,
        "latency_ms": latency,
        "tokens": {"in": int(usage.get("prompt_tokens") or 0),
                   "out": int(usage.get("completion_tokens") or 0)},
        "citations": [{"rank": it["rank"], "chunk_id": it["chunk_id"],
                       "doc_id": it["doc_id"], "score": round(it["score"], 6),
                       "used": it["used"], "title": used[it["rank"] - 1].title
                       if it["rank"] <= len(used) else ""} for it in items],
    }


@app.get("/messages/{message_id}/citations")
def citations(message_id: int) -> dict:
    return {"message_id": message_id, "items": meta.citations_of_message(message_id)}


# ── Agent Loop ────────────────────────────────────────────────────────
_SSE_HEADERS = {"Cache-Control": "no-cache", "Connection": "keep-alive",
                "X-Accel-Buffering": "no"}
_TERMINAL_STATUS = {"done", "error", "timeout", "cancelled"}


def _sse(ev: dict) -> str:
    return (f"event: {ev.get('type', 'message')}\n"
            f"data: {json.dumps(ev, ensure_ascii=False, default=str)}\n\n")


def _execute_agent_run(req: AgentRunReq, on_event=None) -> dict:
    """同步/流式两个入口共用：选引擎 → 跑 → 脱敏 → trace。"""
    engine = req.engine or settings.agent_engine
    if req.resume_run_id and not req.engine:
        row = meta.get_agent_run(req.resume_run_id)
        if row:
            stored = json.loads(row.get("meta") or "{}").get("engine")
            engine = stored or engine
    kwargs = dict(question=req.question, session_id=req.session_id,
                  max_turns=req.max_turns or None,
                  deadline_ms=req.deadline_ms or None,
                  planner=get_planner(req.planner) if req.planner else None,
                  resume_run_id=req.resume_run_id,
                  require_approval=req.require_approval,
                  on_event=on_event)
    with trace.span("agent.run", kind="agent", engine=engine,
                    question=req.question[:200]) as h:
        try:
            if engine == "graph":
                out = _load_graph_engine().run(approval=req.approval, **kwargs)
            else:
                out = agent_loop.run(approval=req.approval, **kwargs)
        except HTTPException as e:
            h.fail(f"HTTP {e.status_code}: {e.detail}")
            raise
        except ValueError as e:
            h.fail(str(e))
            raise HTTPException(400, str(e)) from e
        except Exception as e:
            msg = security.redact(f"{type(e).__name__}: {e}")
            h.fail(msg)
            raise HTTPException(500, msg) from e
        # run_id 供 trace → /agent/runs/{id} 回放（计划/工具/答案全在 agent_steps）
        if isinstance(out.get("answer"), str):
            out["answer"] = security.redact(out["answer"])
        h.set(run_id=out.get("run_id", ""), run_status=out.get("status", ""),
              session_id=out.get("session_id", req.session_id))
        return out


@app.post("/agent/run")
def agent_run(req: AgentRunReq) -> dict:
    """跑一次 Agent 循环，返回 steps/citations/usage；步骤同时落 agent_steps。

    engine=loop 走手写循环（Week 2），engine=graph 走 LangGraph（Week 3，带 checkpoint/HITL）。
    resume 时如果没显式指定 engine，按 run 创建时落库的 engine 恢复。
    """
    return _execute_agent_run(req)


@app.post("/agent/run/stream", dependencies=[Depends(_require_admin)])
def agent_run_stream(req: AgentRunReq) -> StreamingResponse:
    """以 SSE 推送一次运行的事件；执行在后台线程，客户端断开不会取消 run。

    一段执行（到 run.finished 或 run.awaiting）后关流；审批后用
    resume_run_id + approval 再开一段。运行台用 GET .../events 持续跟随。
    """
    q: queue.Queue = queue.Queue()
    error_box: dict[str, str] = {}

    def on_event(ev: dict) -> None:
        q.put(ev)

    def work() -> None:
        try:
            _execute_agent_run(req, on_event=on_event)
        except HTTPException as e:
            error_box["error"] = str(e.detail)
        except Exception as e:
            error_box["error"] = security.redact(f"{type(e).__name__}: {e}")
        finally:
            q.put(None)              # 哨兵：让生成器收尾

    threading.Thread(target=work, daemon=True).start()

    def gen():
        yield ": connected\n\n"
        while True:
            try:
                ev = q.get(timeout=15)
            except queue.Empty:
                yield ": ping\n\n"
                continue
            if ev is None:
                break
            yield _sse(ev)
            if ev.get("type") in (events.RUN_FINISHED, events.RUN_AWAITING):
                break                # 本段结束；审批后开新一段流
        if error_box.get("error"):
            yield _sse({"type": "run.error", "data": {"error": error_box["error"]}})

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers=_SSE_HEADERS)


@app.get("/agent/runs", dependencies=[Depends(_require_admin)])
def agent_runs(limit: int = 20, status: str = "", session_id: str = "") -> dict:
    rows = meta.list_agent_runs(limit=min(limit, 100), status=status,
                                session_id=session_id)
    return {"total": len(rows), "items": [{k: r.get(k) for k in
            ("id", "session_id", "question", "intent", "status", "turns",
             "latency_ms", "created_at")} for r in rows]}


@app.get("/agent/runs/{run_id}", dependencies=[Depends(_require_admin)])
def agent_run_detail(run_id: str) -> dict:
    run = meta.get_agent_run(run_id)
    if not run:
        raise HTTPException(404, "run 不存在")
    run.pop("meta", None)
    return {"run": run, "steps": meta.list_agent_steps(run_id)}


@app.get("/agent/runs/{run_id}/events", dependencies=[Depends(_require_admin)])
def agent_run_events(run_id: str, after_seq: int = 0) -> StreamingResponse:
    """补播 after_seq 之后的历史事件，并持续推送新事件（多客户端可同时看）。

    run 已到终态则补播完即关；运行中/等审批时保持连接（15s 心跳，
    空闲 15 分钟无业务事件则关闭，前端重连时用 after_seq 续播）。
    """
    run = meta.get_agent_run(run_id)
    if not run:
        raise HTTPException(404, "run 不存在")
    backlog, q = events.bus.subscribe(run_id, after_seq)

    def gen():
        last = after_seq
        try:
            for ev in backlog:
                last = ev["seq"]
                yield _sse(ev)
            # 补播里已有终态事件，或 DB 已终态：直接关流（避开订阅时的快照竞态）
            if any(e.get("type") == events.RUN_FINISHED for e in backlog):
                return
            if run["status"] in _TERMINAL_STATUS:
                return
            idle = 0
            while True:
                try:
                    ev = q.get(timeout=15)
                except queue.Empty:
                    idle += 15
                    if idle > 900:
                        return
                    yield ": ping\n\n"
                    continue
                idle = 0
                if ev["seq"] <= last:          # 补播与订阅边界可能重叠
                    continue
                last = ev["seq"]
                yield _sse(ev)
                if ev.get("type") == events.RUN_FINISHED:
                    return
        finally:
            events.bus.unsubscribe(run_id, q)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers=_SSE_HEADERS)


@app.post("/agent/runs/{run_id}/cancel")
def agent_run_cancel(run_id: str) -> dict:
    if not meta.get_agent_run(run_id):
        raise HTTPException(404, "run 不存在")
    return {"ok": True, "cancelled": meta.cancel_agent_run(run_id)}


@app.get("/agent/ui", include_in_schema=False)
def agent_ui() -> FileResponse:
    return FileResponse(WEB_DIR / "agent.html")


@app.get("/agent/stats")
def agent_stats() -> dict:
    return {"agent": meta.agent_run_stats()}


# ── Trace 面板（Week 4 Day 26）─────────────────────────────────────
@app.get("/traces/ui", include_in_schema=False)
def traces_ui() -> FileResponse:
    return FileResponse(WEB_DIR / "traces.html")


@app.get("/traces", dependencies=[Depends(_require_admin)])
def traces(limit: int = 20, status: str = "", min_ms: int = 0) -> dict:
    """trace 列表：status=error 只看有错误的，min_ms 只看慢于阈值的。"""
    items = meta.list_traces(limit=min(limit, 100), status=status, min_ms=min_ms)
    return {"total": len(items), "items": items, "stats": meta.trace_stats(),
            "config": {"sample_rate": settings.trace_sample_rate,
                       "slow_ms": settings.trace_slow_ms,
                       "price_in": settings.trace_price_in,
                       "price_out": settings.trace_price_out}}


@app.get("/traces/{trace_id}", dependencies=[Depends(_require_admin)])
def trace_detail(trace_id: str) -> dict:
    data = meta.get_trace(trace_id)
    if not data:
        raise HTTPException(404, "trace 不存在")
    return data


@app.post("/agent/reap")
def agent_reap(minutes: int = 30) -> dict:
    ids = meta.stale_agent_run_ids(minutes)
    n = meta.reap_stale_agent_runs(minutes)
    purged = 0
    if ids:
        try:                # 顺带删 LangGraph checkpoint；没装 langgraph 时跳过
            purged = _load_graph_engine().purge_checkpoints(ids)
        except HTTPException:
            purged = 0
    return {"ok": True, "reaped": n, "checkpoints_purged": purged}


# ── Memory（Week 2）──────────────────────────────────────────────────────
@app.post("/memory")
def memory_add(req: MemoryReq) -> dict:
    try:
        res = meta.add_memory(req.scope, req.scope_id, req.key, req.value,
                              kind=req.kind, source=req.source,
                              confidence=req.confidence, ttl_days=req.ttl_days,
                              resolve_conflict=req.resolve_conflict)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {**res, "memory": meta.get_memory(res["id"])}


@app.get("/memory/stats")
def memory_stats() -> dict:
    return meta.memory_stats()


@app.get("/memory")
def memory_list(scope: str = "", scope_id: str = "", status: str = "active",
                limit: int = 50) -> dict:
    rows = meta.list_memories(scope, scope_id, status=status, limit=min(limit, 200))
    return {"count": len(rows), "items": rows}


@app.get("/memory/search")
def memory_search(q: str = Query(..., min_length=1, max_length=500),
                  session_id: str = "", limit: int = 8) -> dict:
    """按当前查询语义+词项混合召回最相关的长期记忆。"""
    from app.agent import memory as agent_memory
    items = agent_memory.recall(session_id, q, limit=min(max(limit, 1), 30))
    return {"query": q, "session_id": session_id, "count": len(items), "items": items}


class MemoryExtractReq(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=64)
    text: str = Field(..., min_length=1, max_length=2000)
    answer: str = Field("", max_length=2000)
    mode: Literal["", "rule", "llm", "auto"] = ""


@app.post("/memory/extract")
def memory_extract(req: MemoryExtractReq) -> dict:
    """从对话文本自动抽取长期记忆并写入（触发去重/冲突判定）。"""
    from app.agent import memory as agent_memory
    saved = agent_memory.consolidate_turn(
        req.session_id, req.text, req.answer, mode=req.mode or None)
    return {"ok": True, "session_id": req.session_id, "count": len(saved), "items": saved}


@app.post("/memory/expire")
def memory_expire() -> dict:
    return {"expired": meta.expire_memories()}


@app.get("/memory/{memory_id}")
def memory_get(memory_id: int) -> dict:
    row = meta.get_memory(memory_id)
    if not row:
        raise HTTPException(404, "记忆不存在")
    return row


@app.delete("/memory/{memory_id}")
def memory_delete(memory_id: int) -> dict:
    if not meta.delete_memory(memory_id):
        raise HTTPException(404, "记忆不存在或已删除")
    return {"ok": True, "id": memory_id}


@app.post("/memory/{memory_id}/resolve")
def memory_resolve(memory_id: int, keep: bool = True) -> dict:
    if not meta.resolve_memory(memory_id, keep=keep):
        raise HTTPException(404, "记忆不存在或状态不允许裁决")
    return {"ok": True, "id": memory_id, "kept": keep,
            "memory": meta.get_memory(memory_id)}


class EvalJobReq(BaseModel):
    """批量评估入队（离线，零 LLM）；limit=0 跑全量。"""

    limit: int = Field(0, ge=0, le=1000)
    idem_key: str = Field("", max_length=100)


# ── 任务与运维 ──────────────────────────────────────────────────────────
def _job_view(job: dict) -> dict:
    for key in ("payload", "result"):
        try:
            job[key] = json.loads(job.get(key) or "{}")
        except (TypeError, ValueError):
            pass
    return job


@app.get("/jobs")
def jobs(kind: str = "", status: str = "", limit: int = 20) -> dict:
    items = meta.list_jobs(kind=kind, status=status, limit=min(limit, 100))
    return {"stats": meta.job_stats(), "items": [_job_view(j) for j in items],
            "dead": [_job_view(j) for j in meta.list_jobs(status="failed", limit=5)]}


@app.post("/jobs/compensate")
def compensate(limit: int = 500) -> dict:
    return {"ok": True, **indexer.compensate(limit)}


@app.get("/jobs/{job_id}")
def job_detail(job_id: int) -> dict:
    job = meta.get_job(job_id)
    if not job:
        raise HTTPException(404, "任务不存在")
    return _job_view(job)


@app.post("/jobs/{job_id}/retry")
def job_retry(job_id: int, reset_attempt: bool = False) -> dict:
    """死信重投。只接受 failed：queued/running 不能抢回来。"""
    job = meta.get_job(job_id)
    if not job:
        raise HTTPException(404, "任务不存在")
    if job["status"] != "failed":
        raise HTTPException(409, f"只有死信可以重投，当前 {job['status']}")
    return {"ok": meta.requeue_job(job_id, reset_attempt=reset_attempt),
            "job_id": job_id, "status": "queued"}


@app.post("/reports/{report_id}/build")
def report_build(report_id: int,
                 x_idem_key: str = Header(default="", alias="Idempotency-Key")) -> dict:
    """把报告草稿入队（重复请求命中同一活跃任务或同一幂等键）。"""
    if not meta.get_report(report_id):
        raise HTTPException(404, "报告不存在")
    job_id = meta.enqueue_job("report", report_id, ref_table="reports",
                              stage="queued", idem_key=x_idem_key)
    deduped = job_id is None
    if deduped:
        active = meta.find_active_job("report", "reports", report_id)
        job_id = active["id"] if active else None
    return {"ok": True, "report_id": report_id, "job_id": job_id, "deduped": deduped}


@app.post("/eval/jobs")
def eval_jobs(req: EvalJobReq,
               x_idem_key: str = Header(default="", alias="Idempotency-Key")) -> dict:
    """批量评估入队：同一幂等键/同一活跃任务不会重复建（不重复扣费的前提）。"""
    key = req.idem_key or x_idem_key
    job_id = meta.enqueue_job("eval", 0, ref_table="eval",
                              payload={"limit": req.limit}, idem_key=key)
    deduped = job_id is None
    if deduped:
        active = meta.find_active_job("eval", "eval", 0)
        job_id = active["id"] if active else None
    return {"ok": True, "job_id": job_id, "deduped": deduped,
            "limit": req.limit}


@app.post("/collect")
def collect(name: str = "", limit: int = 200) -> dict:
    if name:
        return {"ok": True, **collector.collect(name, limit=limit)}
    return {"ok": True, "result": collector.collect_all(limit=limit)}