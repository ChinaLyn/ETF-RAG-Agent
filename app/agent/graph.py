"""LangGraph 版 Agent 主循环（Week 3 Day 16：从手写 loop 迁到图）。

行为对齐 `loop.run`：plan → approve(HITL) → act（受轮次/预算/取消约束）→ answer → persist，
`agent_steps` / `message_citations` / `LoopResult` 的落库格式与 loop 保持一致。

与 loop 的语义差异（见 docs/week3-langgraph.md 对比表）：

* 状态机显式化：checkpoint 存 `data/checkpoints.db`（thread_id=run_id），
  进程重启后从「最近一次完成的节点」恢复；
* HITL：计划含写工具时 approve 节点 interrupt，`Command(resume=True/False)` 恢复；
  中断期间 `agent_runs.status=awaiting_approval`，不会被 /agent/reap 误判为超时；
* 预算与时钟只在本次调用内生效：`started/deadline` 是本段运行参数，不写进 checkpoint，
  人工等待或停机时间不会吃掉预算（与 loop 每次 resume 重算一致）；
* 崩溃恢复：act 开始前合并 `agent_steps` 里已成功的工具（completed_steps，粒度=单次工具），
  计划里的写工具若在重启后没有对应的 `approved_keys` 会被跳过，避免重复执行或绕过审批。

引擎开关：`AGENT_ENGINE=loop|graph`（config.settings.agent_engine），
`AGENT_REQUIRE_APPROVAL=1` 时写工具需要人工确认（默认 0，不改变现网行为）。
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.agent import context, events, llm, memory, tools
from app.agent.loop import (STATUS_CANCELLED, STATUS_DONE, STATUS_ERROR,
                            STATUS_TIMEOUT, LoopResult, _Recorder, _citations,
                            _collect_readonly_batch, _compose, _elapsed_ms,
                            _fallback_answer, _hits_from, _invoke_planner,
                            _invoke_replan, _is_cancelled, _memory_block,
                            _no_evidence_answer, _report_answer,
                            _run_readonly_batch, _search_insufficient,
                            _step_key, emit_event, finalize_pending_approval)
from app.agent.planner import get_planner
from app.agent.router import ToolCall
from app.agent.tools import ToolResult
from app.config import settings
from app.ingest import meta
from app.schema import Hit

STATUS_INTERRUPTED = "interrupted"      # HTTP 语义：本次调用停在中断点
STATUS_AWAITING = "awaiting_approval"   # DB 语义：等待人工审批（reaper 只收 running，不会误伤）

# 写工具从 ToolSpec.mutating 推导：新增写工具不会漏审批
WRITE_TOOLS = {name for name, spec in tools.TOOLS.items() if spec.mutating}

# 同一 run 的并发恢复保护（单实例部署；跨实例靠 snapshot.next + 状态校验兜底）
_RESUME_LOCKS: set[str] = set()
_RESUME_LOCK = threading.Lock()


class AgentState(TypedDict, total=False):
    """图状态：全部字段可 JSON 序列化（checkpoint 要求）。"""

    question: str
    run_id: str
    session_id: str
    plan: dict
    intent: str
    planner: str
    observations: list[dict]
    hits: list[dict]
    done_keys: dict[str, str]        # step_key -> result JSON（崩溃恢复复用）
    approved_keys: dict[str, str]   # 已人工放行的写工具 step_key
    requires_approval: bool         # 建 run 时的 HITL 开关（重启后不随进程配置变化）
    cursor: int                     # 已执行到 plan.calls 的第几个（act 自环推进）
    halt: str                       # act 停止原因：max_turns / deadline / cancelled
    turns: int
    replans: int
    status: str
    degraded: bool
    tokens_in: int
    tokens_out: int
    answer: str
    context_stats: dict
    citations: list[dict]
    msg_id: int | None
    error: str


def _default_tool_runner(name: str, args: dict, *, timeout_s: float,
                         run_id: str, session_id: str) -> ToolResult:
    return tools.call(name, args, timeout_s=timeout_s, run_id=run_id, session_id=session_id)


def _plan_proxy(plan: dict):
    """plan dict 还原成 loop 兼容的轻量对象（answer/compose 都要用到）。"""
    from app.agent.loop import _PlanProxy
    return _PlanProxy(plan.get("intent", "search"), plan.get("answer", ""),
                      plan.get("reason", ""), plan.get("planner", "rule"),
                      [ToolCall(c["name"], c.get("args") or {})
                       for c in plan.get("calls") or []])


def _hit_to_dict(h: Hit) -> dict:
    return {"chunk_id": h.chunk_id, "doc_id": h.doc_id, "text": h.text,
            "score": float(h.score or 0), "source": h.source, "title": h.title,
            "meta": dict(h.meta or {})}


def _hit_from_dict(d: dict) -> Hit:
    return Hit(d.get("chunk_id", ""), d.get("doc_id", ""), d.get("text", ""),
               float(d.get("score") or 0), d.get("source", ""), d.get("title", ""),
               dict(d.get("meta") or {}))


def _state_hits(state: AgentState) -> list[Hit]:
    return [_hit_from_dict(d) for d in state.get("hits") or []]


def _interrupt_payload(snapshot) -> dict:
    """从 StateSnapshot 里取 interrupt 载荷（要审批哪些调用），拿不到返回空 dict。"""
    for task in getattr(snapshot, "tasks", ()) or ():
        for it in getattr(task, "interrupts", ()) or ():
            val = getattr(it, "value", None)
            if isinstance(val, dict):
                return val
            return {"value": val}
    return {}


def _claim_resume(run_id: str) -> bool:
    with _RESUME_LOCK:
        if run_id in _RESUME_LOCKS:
            return False
        _RESUME_LOCKS.add(run_id)
        return True


def _release_resume(run_id: str) -> None:
    with _RESUME_LOCK:
        _RESUME_LOCKS.discard(run_id)


# ── 节点 ────────────────────────────────────────────────────────────────
def _make_plan_node(planner, recorder: _Recorder, run_id: str, sid: str,
                    turns_limit: int, history: list[dict] | None):
    def plan_node(state: AgentState) -> dict:
        if state.get("plan"):                    # 防御：正常恢复路径从 approve/act 续跑
            plan = state["plan"]
            recorder.add("plan", "resume", {"calls": plan.get("calls") or []},
                         result=json.dumps(plan, ensure_ascii=False), status="skipped")
            return {}
        q = state["question"]
        prior = list(history) if history is not None else [
            m for m in meta.recent_messages(sid, 8)
            if not (m.get("role") == "user" and (m.get("content") or "").strip() == (q or "").strip())
        ][-6:]
        plan = _invoke_planner(planner, q, prior, _memory_block(sid, q))
        ti = int((plan.usage or {}).get("prompt_tokens") or 0)
        to = int((plan.usage or {}).get("completion_tokens") or 0)
        meta.update_agent_run(run_id, intent=plan.intent,
                              meta={"plan": plan.to_dict(), "max_turns": turns_limit,
                                    "engine": "graph"})
        recorder.add("plan", plan.intent, {"calls": [c.name for c in plan.calls]},
                     result=json.dumps(plan.to_dict(), ensure_ascii=False),
                     tokens_in=ti, tokens_out=to)
        return {"plan": plan.to_dict(), "intent": plan.intent,
                "planner": getattr(plan, "planner", ""),
                "tokens_in": int(state.get("tokens_in") or 0) + ti,
                "tokens_out": int(state.get("tokens_out") or 0) + to}
    return plan_node


def _make_approve_node(recorder: _Recorder):
    """写工具人工确认：interrupt 等 `Command(resume=bool)`。

    是否要求审批读 state（建 run 时写入），不读当前进程配置——重启后
    已挂起的 run 不会因为配置被临时关掉而「无审批放行」。
    """
    def approve_node(state: AgentState) -> dict:
        plan = dict(state.get("plan") or {})
        calls = plan.get("calls") or []
        risky = [c for c in calls if c.get("name") in WRITE_TOOLS]
        if not state.get("requires_approval") or not risky:
            return {}
        payload = {"type": "approval",
                   "question": "计划里包含写操作，是否继续？",
                   "run_id": state.get("run_id", ""),
                   "calls": [{"name": c.get("name"), "args": c.get("args")} for c in risky]}
        rid = state.get("run_id", "")
        # 先记 pending：重启后 /agent/runs/{id} 能看到「在等什么」。
        # 若中断点重跑（已有 running 的 approval）则不重复记。
        pending = any(s.get("kind") == "plan" and s.get("name") == "approval"
                      and s.get("status") == "running"
                      for s in meta.list_agent_steps(rid))
        if not pending:
            recorder.add("plan", "approval", {"calls": payload["calls"]},
                         status="running", result="等待人工确认")
        decision = interrupt(payload)
        # 同一 seq 补 step.finished：时间线不会永远停在「等待人工确认」
        finalize_pending_approval(rid, bool(decision), recorder.on_event)
        if decision:
            return {"approved_keys": {_step_key(c["name"], c.get("args") or {}): "1"
                                      for c in risky}}
        plan["calls"] = [c for c in calls if c.get("name") not in WRITE_TOOLS]
        if plan.get("intent") == "report" and not plan["calls"]:
            # 拒绝后不再走 _report_answer 的「创建失败」话术，直接说明已跳过
            plan["intent"] = "direct"
            plan["answer"] = "已按你的要求跳过报告生成（写操作未执行），本次没有创建研报。"
        return {"plan": plan, "degraded": True}
    return approve_node


def _make_act_node(runner, recorder: _Recorder, run_id: str, sid: str, *,
                   started: float, deadline_ms: int, turns_limit: int):
    """单工具节点：每次只执行 plan.calls[cursor] 一个调用。

    节点粒度=单次工具，checkpoint 也只能恢复到工具边界；崩溃后重跑时
    act 开头合并 agent_steps 里已成功的工具（completed_steps），同一调用不重复执行。
    """
    def act_node(state: AgentState) -> dict:
        plan = _plan_proxy(state.get("plan") or {})
        cursor = int(state.get("cursor") or 0)
        if cursor >= len(plan.calls):
            return {}
        call = plan.calls[cursor]
        observations = list(state.get("observations") or [])
        hits = list(state.get("hits") or [])
        # 防御性合并：checkpoint 与 agent_steps 通常一致，崩溃窗口内以前者为准
        done = {**meta.completed_steps(run_id), **(state.get("done_keys") or {})}
        approved = state.get("approved_keys") or {}
        require_approval = bool(state.get("requires_approval"))
        turns = int(state.get("turns") or 0)
        degraded = bool(state.get("degraded"))

        if turns >= turns_limit:
            recorder.add("error", "max_turns", status="error",
                         error=f"达到 max_turns={turns_limit}，剩余工具未执行")
            return {"halt": "max_turns", "degraded": True}
        if _elapsed_ms(started) >= deadline_ms:
            recorder.add("error", "deadline", status="error",
                         error=f"超过 deadline {deadline_ms}ms，停止工具调用")
            return {"halt": "deadline", "status": STATUS_TIMEOUT, "degraded": True}
        if _is_cancelled(run_id):
            return {"halt": "cancelled", "status": STATUS_CANCELLED, "degraded": True}

        batch = _collect_readonly_batch(plan.calls, cursor, turns_limit - turns)
        if len(batch) >= 2:
            remaining_s = max((deadline_ms - _elapsed_ms(started)) / 1000, 0.1)
            outcomes = _run_readonly_batch(
                batch, runner, done=done, remaining_s=remaining_s,
                run_id=run_id, session_id=sid)
            for item in outcomes:
                b_call = item["call"]
                b_key = item["key"]
                if item["resumed"]:
                    data = item["data"]
                    obs = {"tool": b_call.name, "args": b_call.args,
                           "ok": True, "data": data, "error": ""}
                    observations.append(obs)
                    recorder.add("tool", b_call.name, b_call.args, status="ok",
                                 result=json.dumps(data, ensure_ascii=False),
                                 step_key=b_key, error="resumed")
                    turns += 1
                    if b_call.name == "search_docs":
                        hits.extend(_hit_to_dict(h) for h in _hits_from(obs))
                    continue
                if item["exc"] is not None:
                    raise item["exc"]
                res = item["res"]
                turns += 1
                obs = {"tool": b_call.name, "args": b_call.args, "ok": res.ok,
                       "data": res.data, "error": res.error}
                observations.append(obs)
                if res.ok:
                    done[b_key] = json.dumps(res.data, ensure_ascii=False)
                recorder.add("tool", b_call.name, b_call.args,
                             status="ok" if res.ok else "error",
                             result=json.dumps(res.data, ensure_ascii=False) if res.ok else "",
                             error=("" if res.ok else res.error) + ("（恢复复用）" if res.cached else ""),
                             latency_ms=item["latency_ms"], step_key=b_key)
                if not res.ok:
                    degraded = True
                elif b_call.name == "search_docs":
                    hits.extend(_hit_to_dict(h) for h in _hits_from(obs))
            return {"cursor": cursor + len(batch), "observations": observations,
                    "hits": hits, "done_keys": done, "turns": turns,
                    "degraded": degraded}

        key = _step_key(call.name, call.args)
        if require_approval and call.name in WRITE_TOOLS and key not in approved:
            # 写工具没有人工放行记录（崩溃恢复 / 配置变更）：宁可跳过也不绕过审批
            recorder.add("tool", call.name, call.args, status="error", step_key=key,
                         error="写操作未获人工确认（恢复后未重新审批），已跳过")
            return {"cursor": cursor + 1, "degraded": True}
        if key in done:                    # 恢复后重跑节点时复用已完成的调用
            data = json.loads(done[key])
            observations.append({"tool": call.name, "args": call.args,
                                 "ok": True, "data": data, "error": ""})
            recorder.add("tool", call.name, call.args, status="ok",
                         result=json.dumps(data, ensure_ascii=False),
                         step_key=key, error="resumed")
            if call.name == "search_docs":
                hits.extend(_hit_to_dict(h) for h in _hits_from(observations[-1]))
            return {"cursor": cursor + 1, "observations": observations, "hits": hits,
                    "done_keys": done, "turns": turns + 1}

        remaining_s = max((deadline_ms - _elapsed_ms(started)) / 1000, 0.1)
        t0 = time.time()
        res = runner(call.name, call.args,
                     timeout_s=min(settings.agent_tool_timeout, remaining_s),
                     run_id=run_id, session_id=sid)
        latency = int((time.time() - t0) * 1000)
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
            hits.extend(_hit_to_dict(h) for h in _hits_from(obs))
        return {"cursor": cursor + 1, "observations": observations, "hits": hits,
                "done_keys": done, "turns": turns + 1, "degraded": degraded}
    return act_node


def _make_answer_node(answer_fn: Callable | None, history: list[dict] | None,
                      sid: str, recorder: _Recorder, *, started: float,
                      deadline_ms: int):
    def answer_node(state: AgentState) -> dict:
        plan = _plan_proxy(state.get("plan") or {})
        observations = list(state.get("observations") or [])
        hits = _state_hits(state)
        status = state.get("status") or STATUS_DONE
        answer = ""
        context_stats: dict = {}
        ti = int(state.get("tokens_in") or 0)
        to = int(state.get("tokens_out") or 0)
        degraded = bool(state.get("degraded"))

        # 与 loop 对齐：进入回答前复核预算（工具都在预算内返回也可能整体超时）
        if status == STATUS_DONE and _elapsed_ms(started) >= deadline_ms:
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
                         {"role": "user", "content": state["question"]}], max_tokens=500,
                        task="direct")
                    ti += int(usage.get("prompt_tokens") or 0)
                    to += int(usage.get("completion_tokens") or 0)
                except llm.LLMError as e:
                    answer = _fallback_answer(plan, observations, hits, f"模型不可用：{e}")
        elif plan.intent == "report":
            answer = _report_answer(observations)
        else:
            weak = _search_insufficient(observations)
            numeric_ok = any(o.get("ok") and o.get("tool") == "query_duckdb"
                             for o in observations)
            if weak and not numeric_ok:
                answer = _no_evidence_answer(weak)
                context_stats = {"sufficient": False, **weak}
                recorder.add("observation", "evidence", {"sufficient": False},
                             result=json.dumps(context_stats, ensure_ascii=False))
            elif not hits and not any(o.get("ok") for o in observations):
                answer = _fallback_answer(plan, observations, hits)
            else:
                answer, used, cstats, cti, cto = _compose(
                    state["question"], plan, observations, hits,
                    history if history is not None else meta.recent_messages(sid, 6),
                    settings.agent_context_chars, answer_fn,
                    memory_block=_memory_block(sid, state["question"]),
                    session_summary=memory.session_summary(sid))
                hits = used
                ti += cti
                to += cto
                context_stats = cstats
                recorder.add("observation", "context", {"stats": cstats},
                             result=json.dumps(cstats, ensure_ascii=False))
                if not answer:
                    answer = _fallback_answer(plan, observations, hits)

        return {"answer": answer, "status": status,
                "hits": [_hit_to_dict(h) for h in hits],
                "tokens_in": ti, "tokens_out": to,
                "context_stats": context_stats, "degraded": degraded}
    return answer_node


def _make_persist_node(recorder: _Recorder, run_id: str, sid: str, started: float,
                       answer_fn: Callable | None = None):
    def persist_node(state: AgentState) -> dict:
        hits = _state_hits(state)
        observations = list(state.get("observations") or [])
        status = state.get("status") or STATUS_DONE
        answer = state.get("answer") or ""
        citations = _citations(hits, observations)
        latency = _elapsed_ms(started)          # 本段耗时（与 loop 一致，不含人工等待）
        msg_id = None
        error = state.get("error") or ""
        try:
            items = [{"kind": c["kind"], "chunk_id": c["chunk_id"], "doc_id": c["doc_id"],
                      "rank": c["rank"], "score": c["score"], "source": c["source"],
                      "quote": c["quote"], "used": True} for c in citations]
            msg_id = meta.add_message(sid, "assistant", answer,
                                      tokens_in=int(state.get("tokens_in") or 0),
                                      tokens_out=int(state.get("tokens_out") or 0),
                                      latency_ms=latency,
                                      status="ok" if status == STATUS_DONE else status,
                                      citations=items)
        except Exception as e:
            error = error or f"消息落库失败：{type(e).__name__}: {e}"
        recorder.add("answer", state.get("intent") or "", status="ok",
                     result=answer[:2000],
                     tokens_in=int(state.get("tokens_in") or 0),
                     tokens_out=int(state.get("tokens_out") or 0))
        if status == STATUS_DONE and settings.memory_auto_extract:
            try:
                memory.consolidate_turn(
                    sid, state.get("question") or "", answer,
                    mode="rule" if answer_fn is not None else None)
                memory.compact_session(sid, use_llm=False)
            except Exception:
                pass
        meta.finish_agent_run(run_id, status, answer=answer, error=error,
                              turns=int(state.get("turns") or 0),
                              tokens_in=int(state.get("tokens_in") or 0),
                              tokens_out=int(state.get("tokens_out") or 0),
                              latency_ms=latency)
        return {"citations": citations, "msg_id": msg_id, "error": error}
    return persist_node


def _make_reflect_node(planner, recorder: _Recorder, sid: str, history: list[dict] | None,
                       *, started: float, deadline_ms: int, turns_limit: int):
    """ReAct 反思重规划节点：受 max_replans / turns / deadline 约束，仅追加只读调用。"""
    def reflect_node(state: AgentState) -> dict:
        max_replans = max(0, int(settings.agent_max_replans))
        replans = int(state.get("replans") or 0)
        turns = int(state.get("turns") or 0)
        observations = list(state.get("observations") or [])
        plan = dict(state.get("plan") or {})
        if (state.get("halt") or not observations or replans >= max_replans
                or turns >= turns_limit or _elapsed_ms(started) >= deadline_ms
                or plan.get("intent") in ("direct", "clarify", "refusal", "report")):
            return {}
        executed_keys = {
            _step_key(c.get("name", ""), c.get("args") or {})
            for c in (plan.get("calls") or [])
        }
        q = state.get("question") or ""
        extra_calls, replan_reason, r_usage = _invoke_replan(
            planner, q, observations,
            history=history, memory_block=_memory_block(sid, q),
            executed_keys=executed_keys,
            remaining_turns=turns_limit - turns)
        extra_calls = [
            c for c in extra_calls
            if c.name not in WRITE_TOOLS
            and _step_key(c.name, c.args) not in executed_keys
        ]
        if not extra_calls:
            return {}
        rti = int((r_usage or {}).get("prompt_tokens") or 0)
        rto = int((r_usage or {}).get("completion_tokens") or 0)
        recorder.add(
            "replan", "reflect",
            {"calls": [c.name for c in extra_calls]},
            result=json.dumps({
                "reason": replan_reason,
                "calls": [{"name": c.name, "args": c.args} for c in extra_calls],
            }, ensure_ascii=False),
            tokens_in=rti, tokens_out=rto,
        )
        calls = list(plan.get("calls") or []) + [
            {"name": c.name, "args": c.args} for c in extra_calls
        ]
        plan["calls"] = calls
        return {
            "plan": plan,
            "replans": replans + 1,
            "tokens_in": int(state.get("tokens_in") or 0) + rti,
            "tokens_out": int(state.get("tokens_out") or 0) + rto,
        }
    return reflect_node


# ── 图构建 ──────────────────────────────────────────────────────────────
def _build(planner, recorder: _Recorder, runner, run_id: str, sid: str, *,
           answer_fn: Callable | None, history: list[dict] | None,
           checkpointer, turns_limit: int, started: float,
           deadline_ms: int) -> Any:
    builder = StateGraph(AgentState)
    builder.add_node("plan", _make_plan_node(planner, recorder, run_id, sid, turns_limit, history))
    builder.add_node("approve", _make_approve_node(recorder))
    builder.add_node("act", _make_act_node(runner, recorder, run_id, sid,
                                           started=started, deadline_ms=deadline_ms,
                                           turns_limit=turns_limit))
    builder.add_node("reflect", _make_reflect_node(planner, recorder, sid, history,
                                                   started=started, deadline_ms=deadline_ms,
                                                   turns_limit=turns_limit))
    builder.add_node("answer", _make_answer_node(answer_fn, history, sid, recorder,
                                                 started=started, deadline_ms=deadline_ms))
    builder.add_node("persist", _make_persist_node(recorder, run_id, sid, started, answer_fn))

    builder.add_edge(START, "plan")
    builder.add_edge("plan", "approve")
    builder.add_conditional_edges(
        "approve",
        lambda s: "act" if (s.get("plan") or {}).get("calls") else "answer",
        {"act": "act", "answer": "answer"})
    builder.add_conditional_edges("act", _route_after_act,
                                  {"act": "act", "reflect": "reflect", "answer": "answer"})
    builder.add_conditional_edges("reflect", _route_after_reflect,
                                  {"act": "act", "answer": "answer"})
    builder.add_edge("answer", "persist")
    builder.add_edge("persist", END)
    return builder.compile(checkpointer=checkpointer)


def _route_after_act(state: AgentState) -> str:
    """act 自环推进 cursor；被叫停直接 answer，执行完进 reflect 决定是否补查。"""
    if state.get("halt"):
        return "answer"
    calls = (state.get("plan") or {}).get("calls") or []
    return "act" if int(state.get("cursor") or 0) < len(calls) else "reflect"


def _route_after_reflect(state: AgentState) -> str:
    calls = (state.get("plan") or {}).get("calls") or []
    return "act" if int(state.get("cursor") or 0) < len(calls) else "answer"


def _checkpoint_path() -> Path:
    return Path(settings.data_dir) / "checkpoints.db"


def _open_checkpoint_db() -> sqlite3.Connection:
    db_path = _checkpoint_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def purge_checkpoints(run_ids: list[str]) -> int:
    """删除已终态 run 的 checkpoint（/agent/reap 顺带调用，避免库无限增长）。"""
    if not run_ids or not _checkpoint_path().exists():
        return 0
    conn = _open_checkpoint_db()
    try:
        saver = SqliteSaver(conn)
        removed = 0
        for rid in run_ids:
            try:
                saver.delete_thread(rid)
                removed += 1
            except Exception:
                continue
        return removed
    finally:
        conn.close()


def run(question: str, *, session_id: str = "", max_turns: int | None = None,
        deadline_ms: int | None = None, planner=None, resume_run_id: str = "",
        approval: bool | None = None, tool_runner=None, answer_fn=None,
        history: list[dict] | None = None, require_approval: bool | None = None,
        on_event=None) -> dict:
    """执行一次图运行，参数与 `loop.run` 对齐。

    ``approval`` 只对 resume 有意义：None=只查询中断状态（不消费 interrupt），
    True/False=放行/拒绝并继续；新建 run 时忽略。
    ``require_approval`` 只在建 run 时生效（写入 state，重启后不变）；None 读配置。
    ``on_event`` 与 loop 一致：进 events.bus 供 SSE 推送。
    """
    started = time.monotonic()          # 本段预算起点：不写 checkpoint，resume 重新计时
    budget_ms = int(deadline_ms or settings.agent_deadline_ms)
    turns_limit = int(max_turns or settings.agent_max_turns)
    runner = tool_runner or _default_tool_runner
    planner = planner or get_planner()
    need_approval = bool(settings.agent_require_approval
                         if require_approval is None else require_approval)

    if resume_run_id:
        prev = meta.get_agent_run(resume_run_id)
        if not prev:
            raise ValueError(f"run 不存在：{resume_run_id}")
        if prev["status"] == STATUS_DONE:
            raise ValueError("该 run 已完成，不能恢复")
        run_id = resume_run_id
        question = prev["question"] or question
        sid = prev["session_id"] or session_id or f"s-{uuid.uuid4().hex[:12]}"
        prev_status = prev["status"]
        old = meta.list_agent_steps(run_id)
        recorder = _Recorder(run_id, start_seq=max((s["seq"] for s in old), default=0),
                             on_event=on_event)
    else:
        run_id = f"run-{uuid.uuid4().hex[:12]}"
        sid = session_id or f"s-{uuid.uuid4().hex[:12]}"
        meta.ensure_session(sid)
        meta.add_message(sid, "user", question)
        meta.create_agent_run(run_id, question, session_id=sid,
                              planner=getattr(planner, "name", "rule"),
                              deadline_ms=budget_ms,
                              meta_extra={"max_turns": turns_limit, "engine": "graph"})
        recorder = _Recorder(run_id, on_event=on_event)
        emit_event(run_id, events.RUN_STARTED,
                   {"question": question, "session_id": sid, "resume": False,
                    "planner": getattr(planner, "name", "rule"),
                    "require_approval": need_approval}, on_event)

    if resume_run_id and not _claim_resume(run_id):
        raise ValueError("该 run 正在被另一次恢复执行")

    conn = _open_checkpoint_db()
    graph = None
    try:
        graph = _build(planner, recorder, runner, run_id, sid,
                       answer_fn=answer_fn, history=history,
                       checkpointer=SqliteSaver(conn),
                       turns_limit=turns_limit, started=started,
                       deadline_ms=budget_ms)
        config = {"configurable": {"thread_id": run_id}}
        if resume_run_id:
            snapshot = graph.get_state(config)
            if snapshot is None or not snapshot.values:
                raise ValueError("该 run 没有 LangGraph checkpoint，无法恢复"
                                 "（可能是 loop 引擎发起的）")
            if not snapshot.next:
                raise ValueError("该 run 没有待恢复的节点（已结束或从未中断）")
            # 只有断在 approve 才需要人工决策；崩溃恢复（断在 act）直接续跑
            needs_decision = "approve" in (snapshot.next or ())
            if needs_decision and approval is None:
                st = snapshot.values
                res = LoopResult(run_id, sid, STATUS_INTERRUPTED, st.get("intent", ""), "",
                                 [], [], int(st.get("tokens_in") or 0),
                                 int(st.get("tokens_out") or 0), _elapsed_ms(started),
                                 int(st.get("turns") or 0), bool(st.get("degraded")),
                                 st.get("planner", ""), "", {}).to_dict()
                res["interrupt"] = _interrupt_payload(snapshot)
                return res
            old_plan = snapshot.values.get("plan") or {}
            meta.update_agent_run(run_id, status="running", error="")
            emit_event(run_id, events.RUN_STARTED,
                       {"question": question, "session_id": sid, "resume": True,
                        "prev_status": prev_status, "approval": approval}, on_event)
            if old_plan:                # 与 loop 对齐：恢复先记一条 plan/resume
                recorder.add("plan", "resume", {"calls": old_plan.get("calls") or []},
                             result=json.dumps(old_plan, ensure_ascii=False), status="skipped")
            if needs_decision:
                out = graph.invoke(Command(resume=bool(approval)), config)
            else:
                out = graph.invoke(None, config)
        else:
            out = graph.invoke({
                "question": question, "run_id": run_id, "session_id": sid,
                "plan": {}, "intent": "", "observations": [], "hits": [],
                "done_keys": {}, "approved_keys": {}, "cursor": 0, "halt": "",
                "requires_approval": need_approval,
                "turns": 0, "replans": 0, "status": STATUS_DONE, "degraded": False,
                "tokens_in": 0, "tokens_out": 0, "context_stats": {}, "error": "",
            }, config)
        snapshot = graph.get_state(config)
        interrupted = bool(snapshot and snapshot.next)
    except ValueError:
        raise
    except Exception as e:
        # 兜底对齐 loop：run 不能停在 running，HTTP 也不该 500
        error = f"{type(e).__name__}: {e}"
        state: dict = {}
        try:
            if graph is not None:
                snap = graph.get_state({"configurable": {"thread_id": run_id}})
                state = dict(snap.values) if snap and snap.values else {}
        except Exception:
            state = {}
        plan = _plan_proxy(state.get("plan") or {"intent": "search"})
        observations = list(state.get("observations") or [])
        hits = [_hit_from_dict(d) for d in state.get("hits") or []]
        answer = _fallback_answer(plan, observations, hits, f"运行失败：{error}")
        latency = _elapsed_ms(started)
        msg_id = None
        try:
            msg_id = meta.add_message(sid, "assistant", answer, status="error")
        except Exception:
            pass
        recorder.add("answer", plan.intent, result=answer[:2000],
                     tokens_in=int(state.get("tokens_in") or 0),
                     tokens_out=int(state.get("tokens_out") or 0))
        meta.finish_agent_run(run_id, STATUS_ERROR, answer=answer, error=error,
                              turns=int(state.get("turns") or 0),
                              tokens_in=int(state.get("tokens_in") or 0),
                              tokens_out=int(state.get("tokens_out") or 0),
                              latency_ms=latency)
        res = LoopResult(run_id, sid, STATUS_ERROR, plan.intent, answer,
                         recorder.items, [], int(state.get("tokens_in") or 0),
                         int(state.get("tokens_out") or 0), latency,
                         int(state.get("turns") or 0), True, plan.planner, error,
                         {}).to_dict()
        res["message_id"] = msg_id
        emit_event(run_id, events.RUN_FINISHED,
                   {"status": STATUS_ERROR, "error": error, "message_id": msg_id,
                    "usage": {"in": int(state.get("tokens_in") or 0),
                              "out": int(state.get("tokens_out") or 0),
                              "latency_ms": latency,
                              "turns": int(state.get("turns") or 0)}}, on_event)
        return res
    finally:
        conn.close()
        if resume_run_id:
            _release_resume(run_id)

    if interrupted:
        meta.update_agent_run(run_id, status=STATUS_AWAITING,
                              intent=out.get("intent") or "",
                              turns=int(out.get("turns") or 0),
                              tokens_in=int(out.get("tokens_in") or 0),
                              tokens_out=int(out.get("tokens_out") or 0))
        res = LoopResult(run_id, sid, STATUS_INTERRUPTED, out.get("intent", ""), "",
                         recorder.items, [], int(out.get("tokens_in") or 0),
                         int(out.get("tokens_out") or 0), _elapsed_ms(started),
                         int(out.get("turns") or 0), bool(out.get("degraded")),
                         out.get("planner", ""), "", {}).to_dict()
        payload = _interrupt_payload(snapshot)
        res["interrupt"] = payload
        emit_event(run_id, events.RUN_AWAITING,
                   {**payload, "turns": int(out.get("turns") or 0)}, on_event)
        return res

    res = LoopResult(
        run_id, sid, out.get("status") or STATUS_DONE,
        out.get("intent", ""), out.get("answer", ""), recorder.items,
        out.get("citations") or [], int(out.get("tokens_in") or 0),
        int(out.get("tokens_out") or 0),
        _elapsed_ms(started), int(out.get("turns") or 0),
        bool(out.get("degraded")), out.get("planner", "") or "",
        out.get("error") or "", out.get("context_stats") or {}).to_dict()
    res["message_id"] = out.get("msg_id")
    usage = {"in": int(out.get("tokens_in") or 0),
             "out": int(out.get("tokens_out") or 0),
             "latency_ms": _elapsed_ms(started), "turns": int(out.get("turns") or 0)}
    emit_event(run_id, events.RUN_ANSWER,
               {"answer": (out.get("answer") or "")[:4000],
                "intent": out.get("intent", ""),
                "citations": (out.get("citations") or [])[:20],
                "usage": usage}, on_event)
    emit_event(run_id, events.RUN_FINISHED,
               {"status": res.get("status", ""), "error": out.get("error") or "",
                "message_id": out.get("msg_id"), "usage": usage}, on_event)
    return res
