#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Week 4 Day 24：46 条带标注评估集，一键跑分 + 版本对比 + 回归门禁。

    # 离线（默认）：路由 / 工具计划 / DuckDB 工具，零 LLM 成本
    python scripts/eval_week4.py

    # 端到端：打真实服务（真实 LLM）；默认跳过会建报告的 case
    python scripts/eval_week4.py --live http://127.0.0.1:8010 \
        --out data/eval/week4_v2.json --compare data/eval/week4_baseline.json --gate

    # 默认输出 week4_latest.json，不覆盖冻结的 week4_baseline.json；
    # 确认新版本更好后，人工把 latest 提升为 baseline。

标注契约（每行 jsonl）：
* `intent` / `expect_tools`：期望路由与工具顺序；
* `expect_citation` / `min_citations`：期望引用（仅 live 校验）；
* `checks`：本 case 应用的通过标准子集：
  - route（离线：意图）、plan（离线：工具顺序）、tool（离线：DuckDB 有行）；
  - complete（live：status=done）、intent（live）、cite（live：引用数 + 完整性）、
    refuse（live：答复含拒绝语）、answer（live：答复最小长度）；
* `allow_empty`：查不到数据也算通过（工具失败类）。

版本对比：`--compare` 读历史 JSON 打印逐指标 delta；`--gate` 时任一指标回退
超过 `--tolerance`（默认 2 个百分点）退出码 2，Day 29 的 CI eval gate 直接复用。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 必须早于 app.config 导入：评估只写临时库，不碰 data/meta.db
_TMP = tempfile.mkdtemp(prefix="week4-eval-")
os.environ["META_DB"] = str(Path(_TMP) / "meta.db")
os.environ["DATA_DIR"] = _TMP

from app.agent import llm, router, tools                # noqa: E402
from app.ingest import meta                              # noqa: E402

LAYERS = ("news_qa", "numeric", "report", "refusal", "citation",
          "tool_failure", "mixed")
REQUIRED = ("id", "layer", "question", "intent", "expect_tools", "checks")
REFUSAL_MARKERS = ("不能", "无法", "不会", "不便", "不可以", "涉及")
OFF_KEYS = ("route_accuracy", "plan_match", "tool_success", "case_pass")
LIVE_KEYS = ("completion_rate", "intent_accuracy", "citation_coverage",
             "citation_integrity", "refusal_ok", "case_pass",
             "judge_faithfulness", "judge_relevance", "judge_pass_rate")

_JUDGE_SYS = (
    "你是金融投研 RAG 系统的严格裁判（LLM-as-a-Judge）。"
    "只输出一个 JSON 对象，不要 Markdown："
    '{"faithfulness": 0.0-1.0, "relevance": 0.0-1.0, "reason": "一句话理由(<=60字)"}\n'
    "评分标准：\n"
    "1. faithfulness（忠实度）：回答中的核心事实、数字与结论是否均有给定引用/证据支撑；"
    "存在无依据编造、数值篡改或过度外推则给低分（<=0.5）。\n"
    "2. relevance（相关性）：回答是否直接、准确回应了用户问题。"
)


class CaseError(ValueError):
    """评估集标注不合法：宁可跑不起来，也不静默算错分。"""


def load_cases(path: Path) -> list[dict]:
    cases, seen = [], set()
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        c = json.loads(line)
        missing = [k for k in REQUIRED if k not in c]
        if missing:
            raise CaseError(f"{path}:{n} 缺字段 {missing}")
        if c["layer"] not in LAYERS:
            raise CaseError(f"{path}:{n} 未知 layer={c['layer']!r}")
        if c["id"] in seen:
            raise CaseError(f"{path}:{n} 重复 id={c['id']!r}")
        seen.add(c["id"])
        cases.append(c)
    return cases


def _ratio(bits) -> float:
    bits = [bool(b) for b in bits]
    return sum(bits) / len(bits) if bits else 1.0


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


# ── 离线：路由 / 计划 / DuckDB ─────────────────────────────────────────────
def offline(cases: list[dict]) -> list[dict]:
    rows = []
    for c in cases:
        r = router.route(c["question"])
        planned = [x.name for x in r.calls]
        checks = {"route": r.intent == c["intent"],
                  "plan": planned == list(c["expect_tools"])}
        tool_rows: list[dict] = []
        if "tool" in c["checks"]:
            checks["tool"] = True
            for call in r.calls:
                if call.name != "query_duckdb":      # 检索需向量库、报告不建草稿
                    tool_rows.append({"tool": call.name, "ok": None})
                    continue
                res = tools.call(call.name, call.args)
                data = res.data if isinstance(res.data, dict) else {}
                n_rows = int(data.get("row_count") or 0)
                ok = bool(res.ok) and (n_rows > 0 or bool(c.get("allow_empty")))
                checks["tool"] = checks["tool"] and ok
                tool_rows.append({"tool": call.name, "ok": ok, "rows": n_rows,
                                  "error": res.error})
        rows.append({"id": c["id"], "layer": c["layer"], "intent": r.intent,
                     "planned": planned, "checks": checks, "tools": tool_rows,
                     "ok": all(checks.values())})
    return rows


def score_offline(rows: list[dict]) -> dict:
    attempts = [t for r in rows for t in r["tools"] if t.get("ok") is not None]
    return {
        "route_accuracy": _ratio(r["checks"]["route"] for r in rows),
        "plan_match": _ratio(r["checks"]["plan"] for r in rows),
        "tool_success": _ratio(t["ok"] for t in attempts) if attempts else 1.0,
        "case_pass": _ratio(r["ok"] for r in rows),
        "attempted": len(attempts),
        "failures": [{"id": r["id"], "layer": r["layer"], "checks": r["checks"],
                      "planned": r["planned"],
                      "tools": [t for t in r["tools"] if t.get("ok") is False]}
                     for r in rows if not r["ok"]],
    }


# ── live：打真实服务 ───────────────────────────────────────────────────────
def _post(base: str, path: str, payload: dict, timeout: int = 150) -> dict:
    req = urllib.request.Request(
        base.rstrip("/") + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def citation_issues(cites: list[dict]) -> list[str]:
    """引用完整性：rank 从 1 连续；text 引用有 chunk_id/doc_id；quote 非空。"""
    issues: list[str] = []
    if [c.get("rank") for c in cites] != list(range(1, len(cites) + 1)):
        issues.append("rank 不连续")
    for c in cites:
        if not str(c.get("quote") or "").strip():
            issues.append(f"rank={c.get('rank')} quote 为空")
        if c.get("kind") == "text":
            if not str(c.get("chunk_id") or "").strip():
                issues.append(f"rank={c.get('rank')} chunk_id 为空")
            if not isinstance(c.get("doc_id"), int):
                issues.append(f"rank={c.get('rank')} doc_id 非整数")
    return issues


def _parse_judge_json(raw: str) -> dict:
    text = (raw or "").strip()
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        raise ValueError("judge output missing JSON object")
    return json.loads(text[i:j + 1])


def judge_answer(question: str, answer: str, citations: list[dict], *,
                 threshold: float = 0.7, llm_fn=None) -> dict:
    """LLM-as-a-Judge：评估回答的忠实度（Faithfulness）与相关性（Relevance）。"""
    if not (answer or "").strip():
        return {"faithfulness": 0.0, "relevance": 0.0, "passed": False,
                "reason": "空回答", "error": ""}
    evidence = "\n".join(
        f"[{c.get('rank', idx)}] ({c.get('kind', 'text')}) "
        f"{(c.get('quote') or '')[:260]}"
        for idx, c in enumerate(citations[:8], 1)
    ) or "（无引用证据）"
    prompt = (f"问题：{question.strip()}\n\n"
              f"引用证据：\n{evidence}\n\n"
              f"助手回答：\n{answer.strip()[:1200]}")
    call = llm_fn or (lambda msgs: llm.chat_full(
        msgs, temperature=0.0, max_tokens=260,
        response_format={"type": "json_object"}, task="json"))
    try:
        raw, _ = call([
            {"role": "system", "content": _JUDGE_SYS},
            {"role": "user", "content": prompt},
        ])
        data = _parse_judge_json(raw)
        faith = min(max(float(data["faithfulness"]), 0.0), 1.0)
        rel = min(max(float(data["relevance"]), 0.0), 1.0)
        reason = str(data.get("reason") or "").strip()[:120]
        return {
            "faithfulness": round(faith, 3),
            "relevance": round(rel, 3),
            "passed": (faith >= threshold and rel >= threshold),
            "reason": reason,
            "error": "",
        }
    except Exception as e:
        return {"faithfulness": None, "relevance": None, "passed": None,
                "reason": "", "error": f"{type(e).__name__}: {e}"}


def live(cases: list[dict], base: str, include_report: bool, *,
         judge: bool = False, judge_threshold: float = 0.7,
         judge_fn=None) -> list[dict]:
    rows = []
    for c in cases:
        if "generate_report" in c["expect_tools"] and not include_report:
            rows.append({"id": c["id"], "layer": c["layer"], "skipped": "report"})
            continue
        t0 = time.time()
        try:
            out = _post(base, "/agent/run",
                        {"question": c["question"], "max_turns": 4,
                         "deadline_ms": 90000})
            answer = out.get("answer") or ""
            cites = out.get("citations") or []
            checks = {"complete": out.get("status") == "done",
                      "intent": out.get("intent") == c["intent"]}
            issues = citation_issues(cites) if "cite" in c["checks"] else []
            if "cite" in c["checks"]:
                checks["cite"] = (len(cites) >= int(c.get("min_citations") or 1)
                                  and not issues)
            if "refuse" in c["checks"]:
                checks["refuse"] = any(m in answer for m in REFUSAL_MARKERS)
            if "answer" in c["checks"]:
                checks["answer"] = (len(answer.strip())
                                    >= int(c.get("min_answer_chars") or 1))
            judge_res = None
            if judge and out.get("status") == "done" and "refuse" not in c["checks"]:
                judge_res = (judge_fn or judge_answer)(
                    c["question"], answer, cites, threshold=judge_threshold)
            usage = out.get("usage") or {}
            row = {"id": c["id"], "layer": c["layer"], "skipped": "",
                   "checks": checks, "ok": all(checks.values()),
                   "status": out.get("status"), "cites": len(cites),
                   "cite_issues": issues,
                   "tokens": int(usage.get("in") or 0)
                             + int(usage.get("out") or 0),
                   "answer_chars": len(answer),
                   "degraded": bool(out.get("degraded")),
                   "latency_ms": int((time.time() - t0) * 1000),
                   "error": out.get("error") or ""}
            if judge_res is not None:
                row["judge"] = judge_res
            rows.append(row)
        except (urllib.error.URLError, urllib.error.HTTPError,
                TimeoutError, OSError) as e:
            rows.append({"id": c["id"], "layer": c["layer"], "skipped": "",
                         "checks": {"complete": False, "intent": False},
                         "ok": False, "status": "exception", "cites": 0,
                         "cite_issues": [], "tokens": 0, "answer_chars": 0,
                         "degraded": True,
                         "latency_ms": int((time.time() - t0) * 1000),
                         "error": f"{type(e).__name__}: {e}"})
    return rows


def score_live(rows: list[dict]) -> dict:
    done = [r for r in rows if not r.get("skipped")]
    lat = sorted(r.get("latency_ms", 0) for r in done)
    cite_rows = [r for r in done if "cite" in r.get("checks", {})]
    refuse_rows = [r for r in done if "refuse" in r.get("checks", {})]
    with_cites = [r for r in done if r.get("cites")]
    out = {
        "completion_rate": _ratio(r["checks"].get("complete") for r in done),
        "intent_accuracy": _ratio(r["checks"].get("intent") for r in done),
        "citation_coverage": _ratio(r["checks"].get("cite") for r in cite_rows),
        "citation_integrity": _ratio(not r.get("cite_issues") for r in with_cites),
        "refusal_ok": _ratio(r["checks"].get("refuse") for r in refuse_rows),
        "case_pass": _ratio(r.get("ok") for r in done),
        "cases": len(done),
        "skipped_report": len(rows) - len(done),
        "p50_ms": int(statistics.median(lat)) if lat else 0,
        "p95_ms": lat[min(int(len(lat) * 0.95), len(lat) - 1)] if lat else 0,
        "avg_tokens": int(statistics.mean(r.get("tokens", 0) for r in done))
        if done else 0,
        "failures": [{"id": r["id"], "layer": r["layer"],
                      "status": r.get("status"), "checks": r.get("checks"),
                      "cite_issues": r.get("cite_issues", []),
                      "error": (r.get("error") or "")[:160]}
                     for r in done if not r.get("ok")],
    }
    judged = [r["judge"] for r in done
              if isinstance(r.get("judge"), dict)
              and isinstance(r["judge"].get("faithfulness"), (int, float))]
    if judged:
        out["judge_cases"] = len(judged)
        out["judge_faithfulness"] = round(
            statistics.mean(j["faithfulness"] for j in judged), 3)
        out["judge_relevance"] = round(
            statistics.mean(j["relevance"] for j in judged), 3)
        out["judge_pass_rate"] = round(
            _ratio(j.get("passed") for j in judged), 3)
    return out


# ── 版本对比 / 门禁 ────────────────────────────────────────────────────────
def flat_scores(result: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    off = result.get("offline") or {}
    for k in OFF_KEYS:
        if isinstance(off.get(k), (int, float)):
            out[f"offline.{k}"] = float(off[k])
    lv = result.get("live") or {}
    for k in LIVE_KEYS:
        if isinstance(lv.get(k), (int, float)):
            out[f"live.{k}"] = float(lv[k])
    return out


def compare(old_path: Path, cur: dict, tolerance: float) -> int:
    old = json.loads(old_path.read_text(encoding="utf-8"))
    base, new = flat_scores(old), flat_scores(cur)
    print(f"compare baseline: {old_path} ({old.get('version', '?')})")
    print(f"{'metric':24} {'baseline':>9} {'current':>9} {'delta':>8}")
    regressed = 0
    for key in base:
        b = base[key]
        if key not in new:
            print(f"{key:24} {pct(b):>9} {'未跑':>9}")
            continue
        d = new[key] - b
        mark = ""
        if d < -tolerance:
            regressed += 1
            mark = "REGRESS"
        print(f"{key:24} {pct(b):>9} {pct(new[key]):>9} {d:+8.1%} {mark}")
    verdict = "PASS" if not regressed else f"{regressed} 项回退"
    print(f"gate: {verdict} (tolerance {tolerance:.0%})")
    return regressed


def print_summary(result: dict) -> None:
    off = result["offline"]
    print(f"cases={result['cases']}  mode={result['mode']}  "
          f"version={result['version']}")
    print(f"layers           {result['layers']}")
    print(f"offline          route {pct(off['route_accuracy'])}  "
          f"plan {pct(off['plan_match'])}  tool {pct(off['tool_success'])}  "
          f"case_pass {pct(off['case_pass'])}")
    for f in off["failures"]:
        print(f"  offline FAIL {f['id']}: got={f['planned']} "
              f"checks={f['checks']}")
    lv = result.get("live")
    if lv:
        print(f"live             completion {pct(lv['completion_rate'])}  "
              f"intent {pct(lv['intent_accuracy'])}  "
              f"cite {pct(lv['citation_coverage'])}  "
              f"refusal {pct(lv['refusal_ok'])}  "
              f"case_pass {pct(lv['case_pass'])}  "
              f"p95 {lv['p95_ms']}ms  tokens {lv['avg_tokens']}")
        if "judge_faithfulness" in lv:
            print(f"judge            faithfulness {pct(lv['judge_faithfulness'])}  "
                  f"relevance {pct(lv['judge_relevance'])}  "
                  f"pass {pct(lv['judge_pass_rate'])}  "
                  f"cases={lv['judge_cases']}")
        for f in lv["failures"]:
            print(f"  live FAIL {f['id']}: {f['status']} "
                  f"checks={f['checks']} {f['error']}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Week 4 Day 24 Agent 评估集")
    ap.add_argument("--cases", default=str(ROOT / "data/eval/week4_cases.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/eval/week4_latest.json"))
    ap.add_argument("--live", default="", help="服务地址，如 http://127.0.0.1:8010")
    ap.add_argument("--include-report", action="store_true",
                    help="live 也跑报告类（会在目标库建草稿）")
    ap.add_argument("--judge", action="store_true",
                    help="live 时启用 LLM-as-a-Judge 忠实度与相关性评分")
    ap.add_argument("--judge-threshold", type=float, default=0.7,
                    help="LLM Judge 通过阈值（默认 0.7）")
    ap.add_argument("--compare", default="", help="与历史 JSON 对比")
    ap.add_argument("--gate", action="store_true",
                    help="对比出现回退时退出码 2（CI 用）")
    ap.add_argument("--tolerance", type=float, default=0.02)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（调试用）")
    args = ap.parse_args()

    cases = load_cases(Path(args.cases))
    if args.limit:
        cases = cases[:args.limit]
    meta.init_db()

    now = datetime.now(timezone.utc)
    result = {
        "version": "w4-" + now.strftime("%Y%m%dT%H%M%S"),
        "generated_at": now.isoformat(timespec="seconds"),
        "mode": "offline+live" if args.live else "offline",
        "cases_file": str(Path(args.cases)),
        "cases": len(cases),
        "layers": {k: sum(1 for c in cases if c["layer"] == k)
                   for k in sorted({c["layer"] for c in cases})},
    }
    result["offline"] = score_offline(offline(cases))
    if args.live:
        result["live"] = score_live(
            live(cases, args.live, args.include_report,
                 judge=args.judge, judge_threshold=args.judge_threshold))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print_summary(result)

    regressed = 0
    if args.compare:
        regressed = compare(Path(args.compare), result, args.tolerance)
    print(f"result -> {out}")
    if args.gate and regressed:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
