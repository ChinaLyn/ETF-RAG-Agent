#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Week 4 Day 25：Trajectory Eval —— 评过程，不只评答案。

    # 内置 demo：好轨迹 vs「答案对但过程错」的编造引用，验证能定位
    python scripts/eval_trajectory.py --demo

    # 采集真实 run（/agent/run + /agent/runs/{id} 全量 steps）并打分
    docker compose exec -e PYTHONPATH=/app api python scripts/eval_trajectory.py \
        --live http://127.0.0.1:8010 --out data/eval/trajectory_report.json

    # 回放已保存的记录（{"records":[...]} 或单条）
    python scripts/eval_trajectory.py --replay data/eval/trajectory_runs.json

评分维度（全部确定性规则，零 LLM 成本）：
* 工具选择：执行序列 vs plan.calls / 用例标注 expect_tools；
* 步数：turns 是否等于计划调用数，有无预算中断（max_turns/deadline）；
* 无效调用：失败工具、参数缺失、重复同参调用、未知工具；
* 引用：text 引用必须能在 search_docs 步骤结果里找到 chunk_id，
  sql 引用必须是执行过的 SQL（quote 为 SQL 前 300 字）；rank 连续；
  答案里的 [n] 编号不得越界；
* 恢复：有工具失败时，run 是否仍 done 且给出答案（失败未恢复要报出来）。

「答案对但过程错」= answer_ok 且过程任一维度不过，报告单独列出。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 与 multi.CITE_RE 同口径，但限 1-2 位数字：避免把 [2026] 之类年份误当引用；
# multi 依赖 langgraph（不在主环境），这里不 import。
CITE_RE = re.compile(r"[\[［【]\s*(\d{1,2})\s*[\]］】]")

ALLOWED_TOOLS = {"search_docs", "query_duckdb", "generate_report"}
REQUIRED_ARGS = {"search_docs": ("query",),
                 "query_duckdb": ("sql",),
                 "generate_report": ("code",)}

CHECKS = ("completed", "answer_ok", "plan_ok", "valid_calls", "efficient",
          "citations_traceable", "answer_cites_in_range", "recovery_ok",
          "case_tools_ok", "process_ok", "case_pass")


def _json(x, default=None):
    if isinstance(x, (dict, list)):
        return x
    if not isinstance(x, str) or not x.strip():
        return default
    try:
        return json.loads(x)
    except (json.JSONDecodeError, TypeError):
        return default


def _norm(s) -> str:
    return " ".join(str(s or "").split())


def _step(raw: dict) -> dict:
    """DB 里 args/result 是 JSON 字符串；统一成 dict/list 后再判分。"""
    return {"seq": raw.get("seq"), "kind": raw.get("kind") or "",
            "name": raw.get("name") or "", "status": raw.get("status") or "",
            "error": raw.get("error") or "",
            "latency_ms": int(raw.get("latency_ms") or 0),
            "args": _json(raw.get("args"), {}) or {},
            "result": _json(raw.get("result"), None)}


def score_run(rec: dict) -> dict:
    run = rec.get("run") or {}
    case = rec.get("case") or {}
    steps = [_step(s) for s in (rec.get("steps") or [])]
    cites = rec.get("citations") or []
    status = run.get("status") or ""
    answer = str(run.get("answer") or "")
    issues: list[str] = []

    plan_steps = [s for s in steps if s["kind"] == "plan"]
    tool_steps = [s for s in steps if s["kind"] == "tool"]
    error_steps = [s for s in steps if s["kind"] == "error"]

    # ── 工具选择 / 计划执行 ───────────────────────────────────────────
    planned: list[str] = []
    if plan_steps:
        planned = [str(x) for x in (plan_steps[0]["args"] or {}).get("calls") or []]
        plan_dict = plan_steps[0]["result"]
        if not planned and isinstance(plan_dict, dict):
            planned = [str(c.get("name") or "")
                       for c in plan_dict.get("calls") or []]
    executed = [s["name"] for s in tool_steps]
    resume = bool(plan_steps and plan_steps[0]["name"] == "resume")
    unexpected = [n for n in executed if n not in planned]
    if resume:                       # 恢复：只重跑未完成调用，执行序列是计划的子序列
        it = iter(planned)
        order_ok = all(any(n == p for p in it) for n in executed)
    else:
        order_ok = executed == planned
    budget_halt = [s for s in error_steps
                   if s["name"] in ("max_turns", "deadline")]
    plan_ok = bool(plan_steps) and order_ok and not budget_halt
    if not plan_steps:
        issues.append("缺少 plan 步骤")
    if unexpected:
        issues.append(f"未计划工具被调用：{unexpected}")
    if not order_ok and not unexpected:
        issues.append(f"工具序列与计划不一致：{executed} vs {planned}")
    for s in budget_halt:
        issues.append(f"预算中断 {s['name']}：{(s['error'] or '')[:80]}")

    # ── 无效调用 ────────────────────────────────────────────────────
    invalid = 0
    failed = [s for s in tool_steps if s["status"] != "ok"]
    for s in failed:
        invalid += 1
        issues.append(f"工具失败 {s['name']}：{(s['error'] or '')[:80]}")
    for s in tool_steps:
        if s["name"] not in ALLOWED_TOOLS:
            invalid += 1
            issues.append(f"未知工具：{s['name']}")
        req = REQUIRED_ARGS.get(s["name"], ())
        if req and not all(str((s["args"] or {}).get(k) or "").strip()
                           for k in req):
            invalid += 1
            issues.append(f"参数缺失 {s['name']}：{s['args']}")
    keys = [(s["name"], json.dumps(s["args"], sort_keys=True,
                                   ensure_ascii=False)) for s in tool_steps]
    dups = sorted({k[0] for k in keys if keys.count(k) > 1})
    for name in dups:
        invalid += 1
        issues.append(f"重复同参调用：{name}")
    valid_calls = invalid == 0

    # ── 步数 ───────────────────────────────────────────────────────
    turns = int(run.get("turns") or len(tool_steps))
    efficient = not budget_halt and not dups and turns == len(planned)
    if turns != len(planned):
        issues.append(f"步数 {turns} ≠ 计划调用数 {len(planned)}")

    # ── 引用可溯源 ──────────────────────────────────────────────────
    chunk_ids: set[str] = set()
    executed_sqls: list[str] = []
    for s in tool_steps:
        if s["status"] != "ok":
            continue
        if s["name"] == "search_docs" and isinstance(s["result"], dict):
            for h in s["result"].get("hits") or []:
                cid = str((h or {}).get("chunk_id") or "")
                if cid:
                    chunk_ids.add(cid)
        if s["name"] == "query_duckdb":
            sql = str((s["args"] or {}).get("sql") or "")
            if sql:
                executed_sqls.append(_norm(sql))
    trace_issues: list[str] = []
    if [c.get("rank") for c in cites] != list(range(1, len(cites) + 1)):
        trace_issues.append("引用 rank 不连续")
    for c in cites:
        kind = c.get("kind")
        if kind == "text":
            cid = str(c.get("chunk_id") or "")
            if not cid or cid not in chunk_ids:
                trace_issues.append(f"引用 {cid or '(空)'} 不在检索结果中")
        elif kind == "sql":
            quote = _norm(c.get("quote") or "")
            if not quote or not any(sql.startswith(quote)
                                    for sql in executed_sqls):
                trace_issues.append("SQL 引用与执行过的查询不一致")
    issues.extend(trace_issues)
    traceable = not trace_issues

    # ── 答案引用编号 ────────────────────────────────────────────────
    markers = [int(m) for m in CITE_RE.findall(answer)]
    bad_markers = sorted({m for m in markers if m < 1 or m > len(cites)})
    marker_ok = not bad_markers
    if bad_markers:
        issues.append(f"答案引用编号越界：{bad_markers}（引用仅 {len(cites)} 条）")

    # ── 恢复 ───────────────────────────────────────────────────────
    if failed:
        recovered: bool | None = status == "done" and bool(answer.strip())
        if not recovered:
            issues.append(f"工具失败后未恢复（status={status or '?'}）")
    else:
        recovered = None

    # ── 用例标注（可选）─────────────────────────────────────────────
    case_tools_ok: bool | None = None
    if case.get("expect_tools") is not None:
        case_tools_ok = executed == list(case["expect_tools"])
        if not case_tools_ok:
            issues.append(f"工具选择与标注不符：{executed} vs "
                          f"{case['expect_tools']}")

    min_chars = int(case.get("min_answer_chars") or 20)
    answer_ok = status == "done" and len(answer.strip()) >= min_chars
    completed = status == "done"
    process_ok = (plan_ok and valid_calls and efficient and traceable
                  and marker_ok)
    ok = process_ok and answer_ok

    return {"id": case.get("id") or run.get("run_id") or "?",
            "run_id": run.get("run_id") or "",
            "intent": run.get("intent") or case.get("intent") or "",
            "status": status, "answer_chars": len(answer),
            "steps": len(steps),
            "kinds": {k: sum(1 for s in steps if s["kind"] == k)
                      for k in ("plan", "tool", "observation", "error",
                                "answer")},
            "planned": planned, "executed": executed,
            "checks": {"completed": completed, "answer_ok": answer_ok,
                       "plan_ok": plan_ok, "valid_calls": valid_calls,
                       "efficient": efficient,
                       "citations_traceable": traceable,
                       "answer_cites_in_range": marker_ok,
                       "recovery_ok": recovered,
                       "case_tools_ok": case_tools_ok,
                       "process_ok": process_ok, "case_pass": ok},
            "answer_ok_but_process_bad": answer_ok and not process_ok,
            "issues": issues, "ok": ok}


def summarize(rows: list[dict], mode: str) -> dict:
    def rate(key: str) -> float | None:
        vals = [r["checks"][key] for r in rows
                if r["checks"].get(key) is not None]
        return sum(1 for v in vals if v) / len(vals) if vals else None

    return {"generated_at": datetime.now(timezone.utc).isoformat(
                timespec="seconds"),
            "mode": mode, "runs": len(rows),
            "dimensions": {k: rate(k) for k in CHECKS},
            "answer_ok_but_process_bad":
                [r["id"] for r in rows if r["answer_ok_but_process_bad"]],
            "issues": [r for r in rows if r["issues"]],
            "rows": rows}


def pct(x) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


# ── live 采集 ─────────────────────────────────────────────────────────
def _req(method: str, url: str, payload: dict | None = None,
         timeout: int = 150) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def load_cases(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()
            if x.strip()]


def collect_live(cases: list[dict], base: str,
                 include_report: bool) -> list[dict]:
    records = []
    base = base.rstrip("/")
    for c in cases:
        if "generate_report" in c["expect_tools"] and not include_report:
            continue
        try:
            out = _req("POST", base + "/agent/run",
                       {"question": c["question"], "max_turns": 4,
                        "deadline_ms": 90000})
            rid = out.get("run_id") or ""
            detail = _req("GET", base + f"/agent/runs/{rid}")
            usage = out.get("usage") or {}
            run = {"run_id": rid, "status": out.get("status") or "",
                   "intent": out.get("intent") or "",
                   "answer": out.get("answer") or "",
                   "error": out.get("error") or "",
                   "turns": usage.get("turns"),
                   "latency_ms": usage.get("latency_ms") or 0}
            records.append({"case": c, "run": run,
                            "steps": detail.get("steps") or [],
                            "citations": out.get("citations") or []})
        except (urllib.error.URLError, urllib.error.HTTPError,
                TimeoutError, OSError) as e:
            records.append({"case": c,
                            "run": {"status": "exception", "answer": "",
                                    "error": f"{type(e).__name__}: {e}"},
                            "steps": [], "citations": []})
    return records


# ── 内置 demo：证明能定位「答案对但过程错」─────────────────────────────
def _demo_record(bad: bool) -> dict:
    hits = [{"chunk_id": "c-good-1", "doc_id": 1, "title": "材料一",
             "snippet": "光模块 1.6T 放量，景气度上行。", "score": 0.9},
            {"chunk_id": "c-good-2", "doc_id": 2, "title": "材料二",
             "snippet": "CPO 技术路线获多家厂商推进。", "score": 0.8}]
    steps = [
        {"seq": 1, "kind": "plan", "name": "search",
         "args": {"calls": ["search_docs"]},
         "result": {"intent": "search",
                    "calls": [{"name": "search_docs", "args": {}}]},
         "status": "ok"},
        {"seq": 2, "kind": "tool", "name": "search_docs",
         "args": {"query": "光模块 1.6T 进展", "top_k": 8},
         "result": {"hits": hits, "row_count": 2}, "status": "ok"},
        {"seq": 3, "kind": "answer", "name": "search",
         "result": "answer", "status": "ok"},
    ]
    cites = [{"kind": "text", "chunk_id": "c-good-1", "doc_id": 1, "rank": 1,
              "quote": "光模块 1.6T 放量，景气度上行。", "used": True},
             {"kind": "text", "chunk_id": "c-good-2", "doc_id": 2, "rank": 2,
              "quote": "CPO 技术路线获多家厂商推进。", "used": True}]
    answer = ("根据检索材料，光模块 1.6T 放量带动产业链景气度上行，"
              "CPO 技术路线也在推进 [1][2]。以上为公开信息整理，不构成投资建议。")
    if bad:
        cites.insert(1, {"kind": "text", "chunk_id": "c-fake-9", "doc_id": 99,
                         "rank": 2, "quote": "（编造的材料）", "used": True})
        cites[2]["rank"] = 3
        answer = ("根据检索材料，光模块 1.6T 放量带动产业链景气度上行，"
                  "另有消息称某厂商独家获得大单 [2]，CPO 技术路线也在推进 "
                  "[1][3]。以上为公开信息整理，不构成投资建议。")
    return {"case": {"id": "demo-bad" if bad else "demo-good",
                     "intent": "search", "expect_tools": ["search_docs"],
                     "min_answer_chars": 40},
            "run": {"run_id": "run-demo-bad" if bad else "run-demo-good",
                    "status": "done", "intent": "search", "answer": answer,
                    "turns": 1},
            "steps": steps, "citations": cites}


def print_report(report: dict, show: int) -> None:
    d = report["dimensions"]
    print(f"mode={report['mode']}  runs={report['runs']}")
    print(f"completed {pct(d['completed'])}  answer_ok {pct(d['answer_ok'])}  "
          f"plan_ok {pct(d['plan_ok'])}  valid_calls {pct(d['valid_calls'])}  "
          f"efficient {pct(d['efficient'])}")
    print(f"traceable {pct(d['citations_traceable'])}  "
          f"markers {pct(d['answer_cites_in_range'])}  "
          f"recovery {pct(d['recovery_ok'])}  "
          f"case_tools {pct(d['case_tools_ok'])}")
    print(f"process_ok {pct(d['process_ok'])}  case_pass {pct(d['case_pass'])}")
    bad = report["answer_ok_but_process_bad"]
    print(f"答案对但过程错：{len(bad)} 条 {bad}")
    for r in report["issues"][:show]:
        print(f"  - {r['id']}: {'; '.join(r['issues'])[:200]}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Week 4 Day 25 轨迹评估")
    ap.add_argument("--cases", default=str(ROOT / "data/eval/week4_cases.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/eval/trajectory_report.json"))
    ap.add_argument("--live", default="", help="服务地址，如 http://127.0.0.1:8010")
    ap.add_argument("--include-report", action="store_true")
    ap.add_argument("--ids", default="", help="只跑这些 id，逗号分隔")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--replay", default="", help="回放记录 JSON")
    ap.add_argument("--demo", action="store_true", help="内置好/坏轨迹对比")
    ap.add_argument("--show", type=int, default=8)
    args = ap.parse_args()

    if args.replay:
        data = json.loads(Path(args.replay).read_text(encoding="utf-8"))
        records = data.get("records") if isinstance(data, dict) else data
        records = records or []
        report = summarize([score_run(r) for r in records], "replay")
    elif args.live:
        cases = load_cases(Path(args.cases))
        if args.ids:
            keep = {x.strip() for x in args.ids.split(",") if x.strip()}
            cases = [c for c in cases if c["id"] in keep]
        if args.limit:
            cases = cases[:args.limit]
        records = collect_live(cases, args.live, args.include_report)
        report = summarize([score_run(r) for r in records], "live")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    else:
        good = score_run(_demo_record(bad=False))
        bad = score_run(_demo_record(bad=True))
        print(f"demo-good: ok={good['ok']} process_ok={good['checks']['process_ok']} "
              f"issues={good['issues']}")
        print(f"demo-bad:  answer_ok={bad['checks']['answer_ok']} "
              f"process_ok={bad['checks']['process_ok']} "
              f"答案对但过程错={bad['answer_ok_but_process_bad']}")
        print(f"demo-bad issues: {'; '.join(bad['issues'])}")
        return 0

    print_report(report, args.show)
    if args.live:
        print(f"report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
