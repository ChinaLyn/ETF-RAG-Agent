"""Week 3 Day 16/17：LangGraph 引擎回归测试（不依赖 pytest，容器内直接跑）。

覆盖：
1. 结构对齐：同一 fake 依赖下 loop / graph 的 answer/citations/steps/turns 一致；
2. deadline 复核：慢工具导致两版都判 timeout（Major-5 回归）；
3. HITL 放行：interrupt 载荷 + DB awaiting_approval + resume 后执行写工具；
4. HITL 拒绝：计划剔除写工具、intent 降级、按用户意图结束；
5. approval=None：只查询中断状态，不消费 interrupt、不改 DB；
6. 长时延审批：人工等待超过 deadline 后恢复仍能完成（Blocker-2 回归）；
7. 崩溃恢复：act 中途异常 → status=error 兜底；恢复后已完成工具不重跑；
8. 重复 resume：已结束的 run 拒绝恢复；reap 不误伤 awaiting_approval。

运行：docker compose exec -T -e PYTHONPATH=/app api python tests/test_week3_graph.py
"""
from __future__ import annotations

import os
import tempfile
import time

# 必须在 import app.* 前设置：隔离元数据库/数据目录，避免写生产库
TMP = os.environ.get("W3_TEST_DIR") or tempfile.mkdtemp(prefix="w3graph-")
os.environ["META_DB"] = os.path.join(TMP, "meta.db")
os.environ["DATA_DIR"] = TMP
os.environ["STORE"] = "memory"
os.environ["EMBED_PROVIDER"] = "hash"

from app.agent import graph, loop  # noqa: E402
from app.agent.router import ToolCall  # noqa: E402
from app.agent.tools import ToolResult  # noqa: E402
from app.config import settings  # noqa: E402
from app.ingest import meta  # noqa: E402


def fake_plan(intent: str, calls=(), answer: str = ""):
    class Plan:
        planner = "fake"
        usage: dict = {}

        def __init__(self) -> None:
            self.intent = intent
            self.answer = answer
            self.calls = [ToolCall(n, a) for n, a in calls]

        def to_dict(self) -> dict:
            return {"intent": self.intent, "answer": self.answer, "reason": "",
                    "planner": "fake",
                    "calls": [{"name": c.name, "args": c.args} for c in self.calls]}
    return Plan()


class FakePlanner:
    name = "fake"

    def __init__(self, plan) -> None:
        self._plan = plan

    def plan(self, question: str):
        return self._plan


def _hits_data(n: int) -> dict:
    # doc_id 留空：隔离库里没有 documents 行，写非空 doc_id 会触发
    # message_citations.doc_id -> documents(id) 的外键（不是引擎问题）
    return {"hits": [{"chunk_id": f"c{i + 1}", "doc_id": "",
                      "snippet": f"材料{i + 1}", "score": 0.9 - i * 0.1,
                      "doc_type": "text", "title": f"测试标题{i + 1}",
                      "page": i + 1, "published_at": "2026-12-01", "url": ""}
                     for i in range(n)],
            "sufficient": True}


def fake_runner(hits: int = 1, delay: float = 0.0):
    def runner(name, args, *, timeout_s, run_id, session_id):
        if delay:
            time.sleep(delay)
        return ToolResult(name=name, ok=True, data=_hits_data(hits), latency_ms=5)
    return runner


def counting_runner(fail_first: str = ""):
    """记录每个工具的执行次数；fail_first 指定的工具第一次调用时抛异常。"""
    counts: dict[str, int] = {}

    def runner(name, args, *, timeout_s, run_id, session_id):
        counts[name] = counts.get(name, 0) + 1
        if name == fail_first and counts[name] == 1:
            raise RuntimeError(f"模拟 {name} 执行中崩溃")
        return ToolResult(name=name, ok=True, data=_hits_data(0), latency_ms=5)
    return runner, counts


def answer_fn(question, messages): return "基于材料的测试回答 [1]"


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print("  PASS", msg)


def with_approval_on(fn):
    def wrapper():
        settings.agent_require_approval = True
        try:
            fn()
        finally:
            settings.agent_require_approval = False
    return wrapper


def test_structure_parity() -> None:
    print("[1] loop / graph 结构对齐")
    plan = fake_plan("search", [("search_docs", {"query": "测试", "top_k": 2})])
    outs = {}
    for engine, fn in (("loop", loop.run), ("graph", graph.run)):
        out = fn("测试问题", planner=FakePlanner(plan),
                 tool_runner=fake_runner(2), answer_fn=answer_fn, history=[])
        outs[engine] = out
        check(out["status"] == "done", f"{engine}: status=done")
        check(out["answer"] == "基于材料的测试回答 [1]", f"{engine}: answer 一致")
        check(len(out["citations"]) == 2, f"{engine}: citations=2")
        check(any(s["kind"] == "tool" and s["name"] == "search_docs"
                  for s in out["steps"]), f"{engine}: tool step 落库")
        check(out["usage"]["turns"] == 1, f"{engine}: turns=1")
        check(out.get("message_id"), f"{engine}: 响应带 message_id")
        stored = meta.get_agent_run(out["run_id"])
        check(stored["status"] == "done", f"{engine}: agent_runs.status=done")


def test_deadline_parity() -> None:
    print("[2] deadline 复核：慢工具两版都判 timeout")
    plan = fake_plan("search", [("search_docs", {"query": "慢查询", "top_k": 1})])
    for engine, fn in (("loop", loop.run), ("graph", graph.run)):
        out = fn("测试超时", planner=FakePlanner(plan),
                 tool_runner=fake_runner(1, delay=0.08),
                 answer_fn=answer_fn, history=[], deadline_ms=50)
        check(out["status"] == "timeout", f"{engine}: status=timeout")


def _make_interrupted(plan) -> str:
    out = graph.run("写一份研报", planner=FakePlanner(plan),
                    tool_runner=fake_runner(0), answer_fn=answer_fn, history=[])
    check(out["status"] == "interrupted", "首次运行 interrupted")
    check(out["interrupt"].get("calls"), "响应带 interrupt 载荷（要批什么）")
    run_id = out["run_id"]
    check(meta.get_agent_run(run_id)["status"] == "awaiting_approval",
          "中断时 DB=awaiting_approval")
    return run_id


@with_approval_on
def test_hitl_approve() -> None:
    print("[3] HITL 放行")
    plan = fake_plan("report", [("generate_report", {"code": "515880", "topic": "测试"})])
    run_id = _make_interrupted(plan)
    check(meta.reap_stale_agent_runs(0) == 0, "reap 不误伤 awaiting_approval")
    check(meta.get_agent_run(run_id)["status"] == "awaiting_approval",
          "reap 后仍是 awaiting_approval")

    out = graph.run("", planner=FakePlanner(plan), tool_runner=fake_runner(0),
                    answer_fn=answer_fn, history=[],
                    resume_run_id=run_id, approval=True)
    check(out["status"] == "done", "resume 后 done")
    check(any(s["kind"] == "tool" and s["name"] == "generate_report"
              for s in out["steps"]), "写工具已执行")
    check(meta.get_agent_run(run_id)["status"] == "done", "DB=done")


@with_approval_on
def test_hitl_reject() -> None:
    print("[4] HITL 拒绝")
    plan = fake_plan("report", [("generate_report", {"code": "515880", "topic": "测试"})])
    run_id = _make_interrupted(plan)
    out = graph.run("", planner=FakePlanner(plan), tool_runner=fake_runner(0),
                    answer_fn=answer_fn, history=[],
                    resume_run_id=run_id, approval=False)
    check(out["status"] == "done", "拒绝后流程正常结束")
    check(not any(s["kind"] == "tool" and s["name"] == "generate_report"
                  for s in out["steps"]), "写工具未执行")
    check("跳过" in out["answer"], "拒绝文案说明已跳过（不再是「创建失败」）")


@with_approval_on
def test_peek_only() -> None:
    print("[5] approval=None 只查询")
    plan = fake_plan("report", [("generate_report", {"code": "515880", "topic": "测试"})])
    run_id = _make_interrupted(plan)
    out = graph.run("", planner=FakePlanner(plan), resume_run_id=run_id)
    check(out["status"] == "interrupted", "查询返回 interrupted")
    check(out["interrupt"].get("calls"), "查询返回审批载荷")
    check(meta.get_agent_run(run_id)["status"] == "awaiting_approval",
          "查询不消费中断（DB 不变）")
    out2 = graph.run("", planner=FakePlanner(plan), tool_runner=fake_runner(0),
                     answer_fn=answer_fn, history=[],
                     resume_run_id=run_id, approval=True)
    check(out2["status"] == "done", "查询后仍可正常放行完成")


@with_approval_on
def test_long_wait_resume() -> None:
    print("[6] 长时延审批：等待超过 deadline 后恢复仍完成（预算重置）")
    plan = fake_plan("report", [("generate_report", {"code": "515880", "topic": "测试"})])
    run_id = _make_interrupted(plan)
    time.sleep(0.4)                       # 模拟人工思考 > deadline
    out = graph.run("", planner=FakePlanner(plan), tool_runner=fake_runner(0),
                    answer_fn=answer_fn, history=[], deadline_ms=150,
                    resume_run_id=run_id, approval=True)
    check(out["status"] == "done", "人工等待不吃预算，恢复后 done")


@with_approval_on
def test_crash_recovery() -> None:
    print("[7] 崩溃恢复：act 异常兜底 + 已完成工具不重跑")
    plan = fake_plan("report", [("search_docs", {"query": "测试", "top_k": 1}),
                                ("generate_report", {"code": "515880", "topic": "测试"})])
    run_id = _make_interrupted(plan)
    runner, counts = counting_runner(fail_first="generate_report")
    out = graph.run("", planner=FakePlanner(plan), tool_runner=runner,
                    answer_fn=answer_fn, history=[],
                    resume_run_id=run_id, approval=True)
    check(out["status"] == "error", "act 崩溃 → status=error（不再 500/卡 running）")
    check(meta.get_agent_run(run_id)["status"] == "error", "DB=error")

    out2 = graph.run("", planner=FakePlanner(plan), tool_runner=runner,
                     answer_fn=answer_fn, history=[],
                     resume_run_id=run_id)      # 崩溃恢复不需要审批决策
    check(out2["status"] == "done", "恢复后正常完成")
    check(counts.get("search_docs") == 1, "search_docs 未重复执行（completed_steps 复用）")
    check(counts.get("generate_report") == 2, "写工具补做（已审批，第一次失败）")


def test_resume_guards() -> None:
    print("[8] 重复 resume / 不存在的 run")
    plan = fake_plan("direct", [], answer="直接回答")
    out = graph.run("你好", planner=FakePlanner(plan), tool_runner=fake_runner(0),
                    answer_fn=answer_fn, history=[])
    try:
        graph.run("", planner=FakePlanner(plan), resume_run_id=out["run_id"])
        raise AssertionError("应拒绝恢复已完成的 run")
    except ValueError as e:
        check("已完成" in str(e) or "待恢复" in str(e), f"已结束 run 拒绝恢复：{e}")


def main() -> None:
    meta.init_db()
    test_structure_parity()
    test_deadline_parity()
    test_hitl_approve()
    test_hitl_reject()
    test_peek_only()
    test_long_wait_resume()
    test_crash_recovery()
    test_resume_guards()
    print("\nALL PASS")


if __name__ == "__main__":
    main()
