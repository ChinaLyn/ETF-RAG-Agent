"""手写 Agent Loop：计划 → 调工具 → 观察 → 生成回答 → 落库可回放。

为什么不用框架（ADR-001）：Week 1 要看清每一步的状态与失败语义，
一个 200 行的显式循环比框架的隐式状态更容易评估和调试。

一次 run 的步骤：

    plan            规划器给出 intent + calls
    tool            每个工具调用一行（成功/失败/超时/恢复复用）
    answer          最终回答
    error           整体异常（仍然保留前面的步骤）

停止条件（whichever first）：计划执行完、max_turns、deadline、用户取消、不可恢复错误。
工具失败不终止循环：降级为「少一个证据源」，回答里明确说明哪一部分没查到。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field

from app.agent import context, events, llm, memory, tools
from app.agent.planner import get_planner
from app.agent.tools import ToolResult
from app.config import settings
from app.ingest import meta
from app.schema import Hit

STATUS_DONE = "done"
STATUS_TIMEOUT = "timeout"
STATUS_CANCELLED = "cancelled"
STATUS_ERROR = "error"
STATUS_AWAITING = "awaiting_approval"   # 与 graph 同值：停在写操作前等人工审批

# 写工具从 ToolSpec.mutating 推导，与 graph.WRITE_TOOLS 保持同一口径
WRITE_TOOLS = {name for name, spec in tools.TOOLS.items() if spec.mutating}


@dataclass
class LoopResult:
    run_id: str
    session_id: str
    status: str
    intent: str = ""
    answer: str = ""
    steps: list[dict] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    turns: int = 0
    degraded: bool = False
    planner: str = ""
    error: str = ""
    context_stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"ok": self.status == STATUS_DONE, "run_id": self.run_id,
                "session_id": self.session_id, "status": self.status,
                "intent": self.intent, "planner": self.planner, "answer": self.answer,
                "steps": self.steps, "citations": self.citations,
                "usage": {"in": self.tokens_in, "out": self.tokens_out,
                          "latency_ms": self.latency_ms, "turns": self.turns},
                "degraded": self.degraded, "error": self.error,
                "context": self.context_stats}


def emit_event(run_id: str, type_: str, data: dict | None = None,
               on_event=None) -> dict:
    """发一条运行事件：进进程内总线（SSE 用），并回调调用方（测试/自定义转发）。"""
    ev = events.bus.publish(run_id, type_, data or {})
    if on_event is not None:
        try:
            on_event(ev)
        except Exception:            # 观察者不能影响主流程
            pass
    return ev


class _Recorder:
    """步骤写入 agent_steps，同时留一份给 HTTP 响应、发 step 事件。

    恢复时 seq 从上次最大值续。status=running 表示步骤尚未结束
    （如 HITL 等待审批），只发 step.started，不发 step.finished。
    """

    def __init__(self, run_id: str, start_seq: int = 0, on_event=None) -> None:
        self.run_id = run_id
        self.seq = start_seq
        self.items: list[dict] = []
        self.on_event = on_event

    def add(self, kind: str, name: str = "", args: dict | None = None, *,
            status: str = "ok", result: str = "", error: str = "",
            latency_ms: int = 0, tokens_in: int = 0, tokens_out: int = 0,
            step_key: str = "") -> None:
        self.seq += 1
        head = {"seq": self.seq, "kind": kind, "name": name, "args": args or {}}
        emit_event(self.run_id, events.STEP_STARTED, head, self.on_event)
        sid = meta.start_agent_step(self.run_id, self.seq, kind, name, args, step_key)
        meta.finish_agent_step(sid, status=status, result=result, error=error,
                               latency_ms=latency_ms, tokens_in=tokens_in,
                               tokens_out=tokens_out)
        item = {"seq": self.seq, "kind": kind, "name": name,
                "status": status, "latency_ms": latency_ms,
                "args": args or {},
                "result": _clip(result, 1200), "error": error,
                "tokens_in": tokens_in, "tokens_out": tokens_out}
        self.items.append(item)
        if status != "running":
            emit_event(self.run_id, events.STEP_FINISHED, item, self.on_event)


def finalize_pending_approval(run_id: str, approval: bool, on_event=None) -> None:
    """resume 时结束等待中的 approval 步骤（同一 seq 补 step.finished）。

    HITL 暂停时先落一条 status=running 的步骤；恢复后若不补结束，
    时间线会永远停在「等待人工确认」。approval=False 补成 skipped。
    """
    if not run_id:
        return
    status = "ok" if approval else "skipped"
    result = "人工确认放行" if approval else "人工拒绝写操作，已从计划移除"
    for s in meta.list_agent_steps(run_id):
        if (s.get("kind"), s.get("name"), s.get("status")) != ("plan", "approval", "running"):
            continue
        meta.finish_agent_step(s["id"], status=status, result=result)
        try:
            args = json.loads(s.get("args") or "{}")
        except (TypeError, ValueError):
            args = {}
        emit_event(run_id, events.STEP_FINISHED, {
            "seq": s["seq"], "kind": "plan", "name": "approval",
            "status": status, "latency_ms": s.get("latency_ms") or 0,
            "args": args, "result": result, "error": "",
            "tokens_in": s.get("tokens_in") or 0,
            "tokens_out": s.get("tokens_out") or 0,
        }, on_event)


def _clip(text: str, limit: int) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit] + "…"


def _step_key(name: str, args: dict) -> str:
    raw = json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(f"tool|{name}|{raw}".encode()).hexdigest()


def _collect_readonly_batch(calls: list, start: int, max_count: int) -> list:
    """从 calls[start:] 收集连续的只读工具批次（遇写工具或重复 step_key 即截断）。"""
    if not calls or start >= len(calls):
        return []
    if not settings.agent_parallel_tools or max_count <= 1:
        return calls[start:start + 1]
    workers = max(1, int(settings.agent_parallel_workers))
    cap = min(max_count, workers)
    batch = []
    seen_keys: set[str] = set()
    for c in calls[start:]:
        if len(batch) >= cap or c.name in WRITE_TOOLS:
            break
        k = _step_key(c.name, c.args)
        if k in seen_keys:
            break
        seen_keys.add(k)
        batch.append(c)
    return batch or calls[start:start + 1]


def _run_readonly_batch(batch: list, runner, *, done: dict[str, str],
                        remaining_s: float, run_id: str, session_id: str) -> list[dict]:
    """并发执行只读工具批次，按原计划顺序返回结果（写库由主线程串行完成）。"""
    pending: list[tuple[int, object, str]] = []
    results: list[dict | None] = [None] * len(batch)
    for idx, call in enumerate(batch):
        key = _step_key(call.name, call.args)
        if key in done:
            results[idx] = {"call": call, "key": key, "resumed": True,
                            "data": json.loads(done[key]), "res": None,
                            "latency_ms": 0, "exc": None}
        else:
            pending.append((idx, call, key))

    timeout_s = min(settings.agent_tool_timeout, max(remaining_s, 0.1))

    def _exec(call):
        t0 = time.time()
        try:
            res = runner(call.name, call.args, timeout_s=timeout_s,
                         run_id=run_id, session_id=session_id)
            return res, int((time.time() - t0) * 1000), None
        except Exception as exc:
            return None, int((time.time() - t0) * 1000), exc

    if len(pending) >= 2:
        max_workers = min(len(pending), max(1, int(settings.agent_parallel_workers)))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [(idx, call, key, pool.submit(_exec, call))
                    for idx, call, key in pending]
            for idx, call, key, fut in futs:
                res, latency, exc = fut.result()
                results[idx] = {"call": call, "key": key, "resumed": False,
                                "data": None, "res": res,
                                "latency_ms": latency, "exc": exc}
    elif len(pending) == 1:
        idx, call, key = pending[0]
        res, latency, exc = _exec(call)
        results[idx] = {"call": call, "key": key, "resumed": False,
                        "data": None, "res": res,
                        "latency_ms": latency, "exc": exc}
    return [r for r in results if r is not None]


def _elapsed_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _is_cancelled(run_id: str) -> bool:
    row = meta.get_agent_run(run_id)
    return bool(row and row["status"] == STATUS_CANCELLED)


def _default_tool_runner(name: str, args: dict, *, timeout_s: float,
                         run_id: str, session_id: str) -> ToolResult:
    return tools.call(name, args, timeout_s=timeout_s, run_id=run_id, session_id=session_id)


def _hits_from(observation: dict) -> list[Hit]:
    """search_docs 的 observation 还原成 Hit，供 context 编号与 citations 复用。"""
    data = observation.get("data") or {}
    out = []
    for h in data.get("hits") or []:
        out.append(Hit(h.get("chunk_id", ""), h.get("doc_id", ""), h.get("snippet", ""),
                       float(h.get("score") or 0), h.get("doc_type", ""),
                       h.get("title", ""),
                       {"page": h.get("page", 0), "published_at": h.get("published_at", ""),
                        "url": h.get("url", "")}))
    return out


def _table_md(cols: list[str], rows: list[list], max_rows: int = 10) -> str:
    if not cols:
        return "（空结果）"
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for r in rows[:max_rows]:
        lines.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    if len(rows) > max_rows:
        lines.append(f"| … | 共 {len(rows)} 行 |")
    return "\n".join(lines)


def _fallback_answer(plan, observations: list[dict], hits: list, note: str = "") -> str:
    """模型不可用时的确定性答案：只列工具结果，不编结论。"""
    lines: list[str] = []
    if note:
        lines.append(f"（{note}）")
    if plan is not None and plan.intent in ("numeric", "mixed"):
        rows = 0
        for ob in observations:
            if not ob.get("ok") or ob.get("tool") != "query_duckdb":
                continue
            data = ob.get("data") or {}
            title = (ob.get("args") or {}).get("purpose") or "查询结果"
            lines.append(f"**{title}**\n\n{_table_md(data.get('columns') or [], data.get('rows') or [])}")
            rows += 1
        if rows == 0:
            lines.append("没有查到可用数据：请确认基金代码存在，且该区间有行情/持仓记录。")
    failures = [ob for ob in observations if not ob.get("ok")]
    if failures:
        lines.append("未完成的工具：" + "；".join(
            f"{ob.get('tool')}（{ob.get('error', '失败')}）" for ob in failures))
    if hits:
        lines.append("**检索到的材料**")
        for i, h in enumerate(hits[:3], 1):
            lines.append(f"[{i}] 《{h.title}》{h.meta.get('published_at', '')}\n{h.text[:300]}")
    if not lines:
        lines.append("没有检索到相关材料，可以换个关键词或缩小范围再试。")
    lines.append("以上为历史数据与公开信息的整理，不构成投资建议。")
    return "\n\n".join(lines)


def _memory_block(session_id: str, query: str = "") -> str:
    """按当前问题混合召回会话与项目级 active 记忆；读不到（未建库）就当没有。"""
    return memory.format_block(session_id, query, limit=8)


def _invoke_planner(planner, question: str, history: list[dict] | None = None,
                    memory_block: str = ""):
    """兼容自定义/单测 1 参 planner 与新版多轮+记忆 planner。"""
    try:
        return planner.plan(question, history=history, memory_block=memory_block)
    except TypeError:
        try:
            return planner.plan(question, history)
        except TypeError:
            return planner.plan(question)


def _invoke_replan(planner, question: str, observations: list[dict], *,
                   history: list[dict] | None = None, memory_block: str = "",
                   executed_keys: set[str] | None = None,
                   remaining_turns: int = 1) -> tuple[list, str, dict]:
    fn = getattr(planner, "replan", None)
    if not callable(fn):
        return [], "", {}
    try:
        return fn(question, observations, history=history,
                  memory_block=memory_block, executed_keys=executed_keys,
                  remaining_turns=remaining_turns)
    except Exception:
        return [], "", {}


def _search_insufficient(observations: list[dict]) -> dict | None:
    """所有检索都明确判「证据不足」时返回摘要，否则 None。

    简单查询的 sufficient 是 None（不判定），不会被误拒；只有 agentic 检索
    做了覆盖率检查并判 False 才触发。
    """
    searches = [o for o in observations if o.get("tool") == "search_docs" and o.get("ok")]
    if not searches:
        return None
    if not all((o.get("data") or {}).get("sufficient") is False for o in searches):
        return None
    rounds = sum(int((o.get("data") or {}).get("hops") or 1) for o in searches)
    covs = [float((o.get("data") or {}).get("coverage") or 0) for o in searches]
    return {"rounds": rounds, "coverage": round(min(covs), 3),
            "reasons": [(o.get("data") or {}).get("reason", "") for o in searches]}


def _no_evidence_answer(info: dict) -> str:
    return ("没有检索到足够的证据来回答这个问题。\n\n"
            f"- 已进行 {info['rounds']} 次检索（含改写/多跳），"
            f"材料覆盖率 {info['coverage']:.0%}，低于阈值。\n"
            "- 可能原因：语料未覆盖该主题，或问法过于宽泛。\n"
            "- 建议：补充公司/行业/时间范围，或换用具体指标名重试。\n\n"
            "以上为材料检索结果，不构成投资建议。")


def _report_answer(observations: list[dict]) -> str:
    for ob in observations:
        if ob.get("tool") != "generate_report":
            continue
        if not ob.get("ok"):
            return f"报告创建失败：{ob.get('error', '未知错误')}"
        d = ob.get("data") or {}
        return (f"已创建研报草稿 #{d.get('report_id')}（任务 {d.get('job_id')}），状态 queued。\n\n"
                f"- 标题：{d.get('title', '')}\n"
                f"- 产物：`{d.get('output_path', '')}`\n"
                f"- 生成命令：`{d.get('command', '')}`\n\n"
                f"{d.get('note', '')}。生成完成后建议先核对 facts.json 与引用，再对外使用。")
    return "报告任务没有创建成功，请稍后重试。"


def _citations(hits: list, observations: list[dict]) -> list[dict]:
    items: list[dict] = []
    seen: set[str] = set()
    for h in hits:
        if h.chunk_id in seen:            # 多次检索命中的同一块只引用一次
            continue
        seen.add(h.chunk_id)
        items.append({"kind": "text", "chunk_id": h.chunk_id,
                      "doc_id": int(h.doc_id) if str(h.doc_id).isdigit() else None,
                      "rank": len(items) + 1, "score": float(h.score or 0), "source": "vector",
                      "title": h.title,
                      "quote": (h.text or "")[:300], "used": True})
    for ob in observations:
        if ob.get("tool") != "query_duckdb" or not ob.get("ok"):
            continue
        sql = ((ob.get("data") or {}).get("sql") or "").strip()
        if not sql:
            continue
        items.append({"kind": "sql", "chunk_id": "", "doc_id": None,
                      "rank": len(items) + 1, "score": 1.0, "source": "duckdb",
                      "quote": sql[:300], "used": True,
                      "_sql_hash": hashlib.sha1(sql.encode()).hexdigest()})
    return items


def _compose(question: str, plan, observations: list[dict], hits: list,
             history: list[dict], budget: int, answer_fn=None,
             memory_block: str = "", session_summary: str = "") -> tuple[str, list, dict, int, int]:
    system = context.NUMERIC_PROMPT if plan.intent == "numeric" else context.SYSTEM_PROMPT
    if session_summary:
        system += ("\n\n<历史会话摘要>\n"
                   "以下是本会话较早轮次的压缩摘要，供理解上下文指代；"
                   "与当前工具结果冲突时以工具结果为准。\n" + session_summary + "\n</历史会话摘要>")
    if memory_block:
        system += ("\n\n<已确认的记忆>\n"
                   "以下是用户/项目已确认的长期偏好与事实，回答时遵守；"
                   "与材料冲突时以材料为准。\n" + memory_block + "\n</已确认的记忆>")
    messages, used_hits, stats = context.assemble(
        question, hits=hits, observations=observations, history=history,
        budget_chars=budget, system=system)
    if answer_fn:
        return answer_fn(question, messages), used_hits, stats, 0, 0
    try:
        # numeric 必须走云端（口径/数字不能交给 8B）；其余短材料问答可走本地
        # 1200 token：本地 8B 列举类回答在 900 处会截断（与 llm.answer 一致）
        task = "numeric" if plan.intent == "numeric" else "answer"
        text, usage = llm.chat_full(messages, temperature=0.2, max_tokens=1200,
                                    task=task)
        return text, used_hits, stats, int(usage.get("prompt_tokens") or 0), \
            int(usage.get("completion_tokens") or 0)
    except llm.LLMError as e:
        return _fallback_answer(plan, observations, used_hits, f"模型不可用：{e}"), \
            used_hits, stats, 0, 0


def run(question: str, *, session_id: str = "", max_turns: int | None = None,
        deadline_ms: int | None = None, planner=None, resume_run_id: str = "",
        access_levels: list[str] | None = None,
        tool_runner=None, answer_fn=None, history: list[dict] | None = None,
        require_approval: bool | None = None, approval: bool | None = None,
        on_event=None) -> dict:
    """执行一次 Agent 运行。参数都可注入，便于测试与后续 LangGraph 迁移对照。

    require_approval：写工具执行前是否等人工审批；None 时读配置
    （与 graph 的 AGENT_REQUIRE_APPROVAL 同一开关）。
    approval：resume 时的审批结果；True 放行写工具，False 跳过全部写工具
    （与 graph 拒绝时的降级语义一致）。
    on_event：可选的事件回调（事件同时也进 events.bus，供 SSE 推送）。
    """
    started = time.monotonic()
    budget_ms = int(deadline_ms or settings.agent_deadline_ms)
    turns_limit = int(max_turns or settings.agent_max_turns)
    runner = tool_runner or _default_tool_runner
    planner = planner or get_planner()

    sid = session_id or f"s-{uuid.uuid4().hex[:12]}"
    done: dict[str, str] = {}
    steps: list[dict] = []
    degraded = False
    tokens_in = tokens_out = turns = 0     # 恢复时从上次累计值续（与 graph 的全量口径一致）

    if resume_run_id:
        prev = meta.get_agent_run(resume_run_id)
        if not prev:
            raise ValueError(f"run 不存在：{resume_run_id}")
        if prev["status"] == STATUS_DONE:
            raise ValueError("该 run 已完成，不能恢复")
        prev_status = prev["status"]
        if prev_status == STATUS_AWAITING and approval is None:
            raise ValueError("该运行在等待写操作审批，请带 approval=true/false 恢复")
        run_id = resume_run_id
        question = prev["question"] or question
        sid = prev["session_id"] or sid
        prev_meta = json.loads(prev.get("meta") or "{}")
        run_meta = dict(prev_meta)
        # 审批开关在建 run 时固化，重启/改配置不影响已挂起的运行（与 graph 对齐）
        requires_approval = bool(prev_meta.get("require_approval",
                                                settings.agent_require_approval))
        emit_event(run_id, events.RUN_STARTED,
                   {"question": question, "session_id": sid, "resume": True,
                    "prev_status": prev_status, "approval": approval}, on_event)
        meta.update_agent_run(run_id, status="running", error="")
        finalize_pending_approval(run_id, bool(approval), on_event)
        done = meta.completed_steps(run_id)
        old = meta.list_agent_steps(run_id)
        recorder = _Recorder(run_id, start_seq=max((s["seq"] for s in old), default=0),
                             on_event=on_event)
        resume_plan = prev_meta.get("plan")
        tokens_in = int(prev.get("tokens_in") or 0)
        tokens_out = int(prev.get("tokens_out") or 0)
        turns = int(prev.get("turns") or 0)
    else:
        run_id = f"run-{uuid.uuid4().hex[:12]}"
        sid = sid
        requires_approval = bool(settings.agent_require_approval
                                 if require_approval is None else require_approval)
        meta.ensure_session(sid)
        meta.add_message(sid, "user", question)
        run_meta = {"max_turns": turns_limit, "engine": "loop",
                    "require_approval": requires_approval}
        meta.create_agent_run(run_id, question, session_id=sid,
                              planner=getattr(planner, "name", "rule"),
                              deadline_ms=budget_ms, meta_extra=run_meta)
        emit_event(run_id, events.RUN_STARTED,
                   {"question": question, "session_id": sid, "resume": False,
                    "planner": getattr(planner, "name", "rule"),
                    "require_approval": requires_approval}, on_event)
        recorder = _Recorder(run_id, on_event=on_event)
        resume_plan = None

    observations: list[dict] = []
    plan = None
    status = STATUS_DONE
    error = ""
    answer = ""
    hits: list[Hit] = []
    msg_id = None
    context_stats: dict = {}
    awaiting = False
    rejected = False                  # 人工拒绝：跳过全部写工具，降级成普通回答
    approved_keys: set[str] = set()   # resume 放行的写工具（按 step_key）
    pending_calls: list[dict] = []

    prior_history = list(history) if history is not None else [
        m for m in meta.recent_messages(sid, 8)
        if not (m.get("role") == "user" and (m.get("content") or "").strip() == (question or "").strip())
    ][-6:]
    mem_block = _memory_block(sid, question)
    max_replans = max(0, int(settings.agent_max_replans))
    replans = 0
    executed_keys: set[str] = set()

    try:
        # ── 1. 计划（恢复时直接用上次落库的计划，保证可重放）────────────
        if resume_plan:
            from app.agent.router import ToolCall
            plan = _PlanProxy(resume_plan["intent"], resume_plan.get("answer", ""),
                              resume_plan.get("reason", ""), resume_plan.get("planner", "rule"),
                              [ToolCall(c["name"], c["args"]) for c in resume_plan.get("calls", [])])
            recorder.add("plan", "resume", {"calls": resume_plan.get("calls", [])},
                         result=json.dumps(resume_plan, ensure_ascii=False), status="skipped")
        else:
            plan = _invoke_planner(planner, question, prior_history, mem_block)
            tokens_in += int((plan.usage or {}).get("prompt_tokens") or 0)
            tokens_out += int((plan.usage or {}).get("completion_tokens") or 0)
            # 计划落库时合并而不是覆盖：保留建 run 时写入的 engine / require_approval
            run_meta.update({"plan": plan.to_dict(), "max_turns": turns_limit})
            meta.update_agent_run(run_id, intent=plan.intent, meta=run_meta)
            recorder.add("plan", plan.intent, {"calls": [c.name for c in plan.calls]},
                         result=json.dumps(plan.to_dict(), ensure_ascii=False),
                         tokens_in=int((plan.usage or {}).get("prompt_tokens") or 0),
                         tokens_out=int((plan.usage or {}).get("completion_tokens") or 0))

        # 审批结果作用于本次恢复：True 放行全部写工具，False 跳过（与 graph 一致）
        if resume_run_id and approval is not None and plan is not None:
            if approval:
                approved_keys = {_step_key(c.name, c.args) for c in plan.calls
                                 if c.name in WRITE_TOOLS}
            else:
                rejected = True

        # ── 2. 执行工具 + 受控只读并发 + ReAct 反思重规划 ──
        pending_queue = list(plan.calls)
        while pending_queue:
            if turns >= turns_limit:
                degraded = True
                recorder.add("error", "max_turns", status="error",
                             error=f"达到 max_turns={turns_limit}，剩余工具未执行")
                break
            if _elapsed_ms(started) >= budget_ms:
                status = STATUS_TIMEOUT
                degraded = True
                recorder.add("error", "deadline", status="error",
                             error=f"超过 deadline {budget_ms}ms，停止工具调用")
                break
            if _is_cancelled(run_id):
                status = STATUS_CANCELLED
                break

            batch = _collect_readonly_batch(pending_queue, 0, turns_limit - turns)
            if len(batch) >= 2:
                del pending_queue[:len(batch)]
                remaining_s = max((budget_ms - _elapsed_ms(started)) / 1000, 0.1)
                outcomes = _run_readonly_batch(
                    batch, runner, done=done, remaining_s=remaining_s,
                    run_id=run_id, session_id=sid)
                for item in outcomes:
                    call = item["call"]
                    key = item["key"]
                    executed_keys.add(key)
                    if item["resumed"]:
                        data = item["data"]
                        obs = {"tool": call.name, "args": call.args, "ok": True,
                               "data": data, "error": ""}
                        observations.append(obs)
                        recorder.add("tool", call.name, call.args, status="ok",
                                     result=json.dumps(data, ensure_ascii=False),
                                     step_key=key, error="resumed")
                        turns += 1
                        if call.name == "search_docs":
                            hits.extend(_hits_from(obs))
                        continue
                    if item["exc"] is not None:
                        raise item["exc"]
                    res = item["res"]
                    turns += 1
                    obs = {"tool": call.name, "args": call.args, "ok": res.ok,
                           "data": res.data, "error": res.error}
                    observations.append(obs)
                    if res.ok:
                        done[key] = json.dumps(res.data, ensure_ascii=False)
                    recorder.add("tool", call.name, call.args,
                                 status="ok" if res.ok else "error",
                                 result=json.dumps(res.data, ensure_ascii=False) if res.ok else "",
                                 error=("" if res.ok else res.error) + ("（恢复复用）" if res.cached else ""),
                                 latency_ms=item["latency_ms"], step_key=key)
                    if not res.ok:
                        degraded = True
                    elif call.name == "search_docs":
                        hits.extend(_hits_from(obs))
            else:
                call = pending_queue.pop(0)
                key = _step_key(call.name, call.args)
                if call.name in WRITE_TOOLS and requires_approval:
                    if rejected:
                        # 拒绝后不执行写工具，但在时间线上留一条 skipped 记录（可回放）
                        recorder.add("tool", call.name, call.args, status="skipped",
                                     error="人工拒绝，未执行", step_key=key)
                        continue
                    if key not in approved_keys:
                        # 两段式：读工具先跑，到第一个待审批的写工具前停下
                        awaiting = True
                        pending_calls.append({"name": call.name, "args": call.args,
                                              "step_key": key})
                        break

                executed_keys.add(key)
                if key in done:                       # 断点续跑：同一工具+参数不重复执行
                    data = json.loads(done[key])
                    observations.append({"tool": call.name, "args": call.args, "ok": True,
                                         "data": data, "error": ""})
                    recorder.add("tool", call.name, call.args, status="ok",
                                 result=json.dumps(data, ensure_ascii=False),
                                 step_key=key, error="resumed")
                    turns += 1
                    if call.name == "search_docs":
                        hits.extend(_hits_from(observations[-1]))
                else:
                    remaining_s = max((budget_ms - _elapsed_ms(started)) / 1000, 0.1)
                    t0 = time.time()
                    res = runner(call.name, call.args,
                                 timeout_s=min(settings.agent_tool_timeout, remaining_s),
                                 run_id=run_id, session_id=sid)
                    latency = int((time.time() - t0) * 1000)
                    turns += 1
                    obs = {"tool": call.name, "args": call.args, "ok": res.ok,
                           "data": res.data, "error": res.error}
                    observations.append(obs)
                    if res.ok:
                        done[key] = json.dumps(res.data, ensure_ascii=False)
                    recorder.add("tool", call.name, call.args,
                                 status="ok" if res.ok else "error",
                                 result=json.dumps(res.data, ensure_ascii=False) if res.ok else "",
                                 error=("" if res.ok else res.error) + ("（恢复复用）" if res.cached else ""),
                                 latency_ms=latency, step_key=key)
                    if not res.ok:
                        degraded = True
                    elif call.name == "search_docs":
                        hits.extend(_hits_from(obs))

            # 本批工具执行完毕后，若仍有预算与重规划配额，触发 ReAct 反思重规划
            if (not pending_queue and status == STATUS_DONE and not awaiting
                    and not rejected and observations
                    and replans < max_replans and turns < turns_limit
                    and _elapsed_ms(started) < budget_ms
                    and plan.intent not in ("direct", "clarify", "refusal", "report")):
                extra_calls, replan_reason, r_usage = _invoke_replan(
                    planner, question, observations,
                    history=prior_history, memory_block=mem_block,
                    executed_keys=executed_keys,
                    remaining_turns=turns_limit - turns)
                extra_calls = [
                    c for c in extra_calls
                    if c.name not in WRITE_TOOLS
                    and _step_key(c.name, c.args) not in executed_keys
                ]
                if extra_calls:
                    replans += 1
                    rti = int((r_usage or {}).get("prompt_tokens") or 0)
                    rto = int((r_usage or {}).get("completion_tokens") or 0)
                    tokens_in += rti
                    tokens_out += rto
                    recorder.add(
                        "replan", "reflect",
                        {"calls": [c.name for c in extra_calls]},
                        result=json.dumps({
                            "reason": replan_reason,
                            "calls": [{"name": c.name, "args": c.args} for c in extra_calls],
                        }, ensure_ascii=False),
                        tokens_in=rti, tokens_out=rto,
                    )
                    pending_queue.extend(extra_calls)

        # ── 2.5 写操作审批：停在写工具前，等 resume（不写 assistant 消息）──
        if awaiting:
            latency = _elapsed_ms(started)
            recorder.add("plan", "approval", {"calls": pending_calls},
                         status="running", result="等待人工确认")
            meta.update_agent_run(run_id, status=STATUS_AWAITING, turns=turns,
                                  tokens_in=tokens_in, tokens_out=tokens_out)
            emit_event(run_id, events.RUN_AWAITING,
                       {"calls": pending_calls, "turns": turns,
                        "tokens_in": tokens_in, "tokens_out": tokens_out,
                        "latency_ms": latency}, on_event)
            result = LoopResult(run_id, sid, STATUS_AWAITING,
                                plan.intent if plan else "", "", recorder.items, [],
                                tokens_in, tokens_out, latency, turns, degraded,
                                getattr(plan, "planner", ""), "",
                                {"awaiting_approval": [c["name"] for c in pending_calls]})
            out = result.to_dict()
            out["pending_calls"] = pending_calls
            return out

        # ── 3. 回答 ────────────────────────────────────────────────────
        if status == STATUS_DONE and _elapsed_ms(started) >= budget_ms:
            status = STATUS_TIMEOUT
            degraded = True

        if status in (STATUS_TIMEOUT, STATUS_CANCELLED):
            tail = "超时" if status == STATUS_TIMEOUT else "已取消"
            answer = (f"任务{tail}，以下是已完成部分的摘要。\n\n"
                      + _fallback_answer(plan, observations, hits, f"{tail}，结果不完整"))
        elif plan.intent in ("direct", "clarify", "refusal"):
            answer = plan.answer
            if not answer:
                try:
                    answer, usage = llm.chat_full(
                        [{"role": "system", "content": context.SYSTEM_PROMPT},
                         {"role": "user", "content": question}], max_tokens=500,
                        task="direct")
                    tokens_in += int(usage.get("prompt_tokens") or 0)
                    tokens_out += int(usage.get("completion_tokens") or 0)
                except llm.LLMError as e:
                    answer = _fallback_answer(plan, observations, hits, f"模型不可用：{e}")
        elif plan.intent == "report":
            if rejected:
                answer = "已按你的要求跳过报告生成（写操作未执行），本次没有创建研报。"
            else:
                answer = _report_answer(observations)
        else:
            weak = _search_insufficient(observations)
            numeric_ok = any(o.get("ok") and o.get("tool") == "query_duckdb"
                             for o in observations)
            if weak and not numeric_ok:
                # 有材料但不够：宁可拒答，也不让模型把半份证据写成确定结论
                answer = _no_evidence_answer(weak)
                context_stats = {"sufficient": False, **weak}
                recorder.add("observation", "evidence", {"sufficient": False},
                             result=json.dumps(context_stats, ensure_ascii=False))
            elif not hits and not any(o.get("ok") for o in observations):
                answer = _fallback_answer(plan, observations, hits)
            else:
                answer, used, cstats, ti, to = _compose(
                    question, plan, observations, hits,
                    history if history is not None else meta.recent_messages(sid, 6),
                    settings.agent_context_chars, answer_fn,
                    memory_block=mem_block,
                    session_summary=memory.session_summary(sid))
                hits = used
                tokens_in += ti
                tokens_out += to
                context_stats = cstats
                recorder.add("observation", "context", {"stats": cstats},
                             result=json.dumps(cstats, ensure_ascii=False))
                if not answer:
                    answer = _fallback_answer(plan, observations, hits)
    except Exception as e:                        # 兜底：保留步骤，状态置 error
        status = STATUS_ERROR
        error = f"{type(e).__name__}: {e}"
        answer = answer or _fallback_answer(plan, observations, hits, f"运行失败：{error}")

    citations = _citations(hits, observations)
    latency = _elapsed_ms(started)

    # 引用与消息同事务落库（复用 /chat 的 citations 结构）
    try:
        items = [{"kind": c["kind"], "chunk_id": c["chunk_id"], "doc_id": c["doc_id"],
                  "rank": c["rank"], "score": c["score"], "source": c["source"],
                  "quote": c["quote"], "used": True} for c in citations]
        msg_id = meta.add_message(sid, "assistant", answer, tokens_in=tokens_in,
                                  tokens_out=tokens_out, latency_ms=latency,
                                  status="ok" if status == STATUS_DONE else status,
                                  citations=items)
    except Exception as e:
        msg_id = None
        error = error or f"消息落库失败：{type(e).__name__}: {e}"

    # 自动沉淀长期记忆 & 触发长会话滚动摘要（失败不影响主响应）
    if status == STATUS_DONE and settings.memory_auto_extract:
        try:
            memory.consolidate_turn(
                sid, question, answer,
                mode="rule" if answer_fn is not None else None)
            memory.compact_session(sid, use_llm=False)
        except Exception:
            pass

    recorder.add("answer", plan.intent if plan else "", status="ok",
                 result=_clip(answer, 2000), tokens_in=tokens_in, tokens_out=tokens_out)
    meta.finish_agent_run(run_id, status, answer=answer, error=error, turns=turns,
                          tokens_in=tokens_in, tokens_out=tokens_out, latency_ms=latency)
    usage = {"in": tokens_in, "out": tokens_out, "latency_ms": latency, "turns": turns}
    emit_event(run_id, events.RUN_ANSWER,
               {"answer": _clip(answer, 4000), "intent": plan.intent if plan else "",
                "citations": citations[:20], "usage": usage}, on_event)
    emit_event(run_id, events.RUN_FINISHED,
               {"status": status, "error": error, "message_id": msg_id,
                "usage": usage}, on_event)

    result = LoopResult(run_id, sid, status, plan.intent if plan else "", answer,
                        recorder.items, citations, tokens_in, tokens_out, latency, turns,
                        degraded, getattr(plan, "planner", ""), error,
                        context_stats)
    out = result.to_dict()
    out["message_id"] = msg_id
    return out


@dataclass
class _PlanProxy:
    intent: str
    answer: str = ""
    reason: str = ""
    planner: str = "rule"
    calls: list = field(default_factory=list)

    @property
    def usage(self) -> dict:
        return {}

    def to_dict(self) -> dict:
        return {"intent": self.intent, "answer": self.answer, "reason": self.reason,
                "planner": self.planner,
                "calls": [{"name": c.name, "args": c.args} for c in self.calls]}
