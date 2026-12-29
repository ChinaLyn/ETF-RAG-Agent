#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Agent 评估：一条命令跑完 30 条 Week 1 评估集，产出基线数字。

    # 离线（默认）：路由 + 计划 + 数值 SQL + 报告草稿，零 LLM 成本
    python scripts/eval_agent.py --out data/eval/agent_baseline.json

    # 端到端：打真实服务，会调用 LLM；默认跳过报告类，避免污染 reports 表
    python scripts/eval_agent.py --live http://127.0.0.1:8010 --limit 20

设计取舍：
* 离线只评「规划与工具」，不评生成质量 —— 生成质量需要人工/LLM-as-judge，放 Week 4；
* 所有写操作落在临时 META_DB 里，脚本不碰 data/meta.db；
* 数字、失败清单都写进 JSON，方便和周初基线对比（Week 4 的 eval gate 直接读它）。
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

# 必须早于 app.config 导入：评估只写临时库
_TMP = tempfile.mkdtemp(prefix="agent-eval-")
os.environ["META_DB"] = str(Path(_TMP) / "meta.db")
os.environ["DATA_DIR"] = _TMP

from app.agent import router, tools                     # noqa: E402
from app.agent.planner import RulePlanner                # noqa: E402
from app.config import settings                          # noqa: E402
from app.ingest import meta                              # noqa: E402


def load_cases(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def offline(cases: list[dict], run_tools: bool = True) -> dict:
    route_rows, plan_rows, tool_rows = [], [], []
    confusion: dict[str, dict[str, int]] = {}
    for c in cases:
        r = router.route(c["question"])
        want, got = c["intent"], r.intent
        route_rows.append({"id": c["id"], "want": want, "got": got, "ok": want == got})
        confusion.setdefault(want, {}).setdefault(got, 0)
        confusion[want][got] += 1
        planned = [x.name for x in r.calls]
        plan_rows.append({"id": c["id"], "planned": planned,
                          "want": c.get("tools", []),
                          "ok": planned == c.get("tools", [])})

    if run_tools:
        for c in cases:
            plan = RulePlanner().plan(c["question"])
            for call in plan.calls:
                if call.name == "search_docs":
                    tool_rows.append({"id": c["id"], "tool": call.name, "ok": None,
                                      "note": "离线跳过：需要语料/向量库"})
                    continue
                res = tools.call(call.name, call.args)
                rows = 0
                if res.ok and isinstance(res.data, dict):
                    rows = int(res.data.get("row_count") or 0)
                ok = bool(res.ok)
                if ok and call.name == "query_duckdb" and not c.get("allow_empty"):
                    ok = rows > 0
                tool_rows.append({"id": c["id"], "tool": call.name, "ok": ok,
                                  "rows": rows, "error": res.error})

    attempts = [t for t in tool_rows if t["ok"] is not None]
    refused = [r for r in route_rows if r["want"] == "refusal"]
    predicted_refusal = [r for r in route_rows if r["got"] == "refusal"]
    return {
        "routing": {
            "accuracy": _ratio(route_rows),
            "by_layer": _by_layer(cases, route_rows),
            "confusion": confusion,
            "failures": [r for r in route_rows if not r["ok"]],
        },
        "planning": {
            "tool_match": _ratio(plan_rows),
            "failures": [r for r in plan_rows if not r["ok"]],
        },
        "refusal": {
            "precision": (sum(1 for r in predicted_refusal if r["want"] == "refusal")
                          / len(predicted_refusal)) if predicted_refusal else 1.0,
            "recall": (sum(1 for r in refused if r["got"] == "refusal")
                       / len(refused)) if refused else 1.0,
        },
        "tools": {
            "success_rate": (sum(1 for t in attempts if t["ok"]) / len(attempts))
            if attempts else 1.0,
            "attempted": len(attempts),
            "skipped": len(tool_rows) - len(attempts),
            "details": tool_rows,
        },
    }


def _ratio(rows: list[dict]) -> float:
    return sum(1 for r in rows if r["ok"]) / len(rows) if rows else 1.0


def _by_layer(cases: list[dict], route_rows: list[dict]) -> dict:
    by_id = {c["id"]: c["layer"] for c in cases}
    out: dict[str, list[bool]] = {}
    for r in route_rows:
        out.setdefault(by_id.get(r["id"], "?"), []).append(r["ok"])
    return {k: round(sum(v) / len(v), 4) for k, v in out.items()}


def _post(base: str, path: str, payload: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(
        base.rstrip("/") + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def live(cases: list[dict], base: str, include_report: bool) -> dict:
    rows, skipped = [], 0
    for c in cases:
        if c["layer"] == "report" and not include_report:
            skipped += 1
            continue
        t0 = time.time()
        try:
            out = _post(base, "/agent/run", {"question": c["question"],
                                             "max_turns": 4, "deadline_ms": 60000})
            latency = int((time.time() - t0) * 1000)
            steps = out.get("steps") or []
            tool_steps = [s for s in steps if s.get("kind") == "tool"]
            rows.append({
                "id": c["id"], "layer": c["layer"],
                "intent_ok": out.get("intent") == c["intent"],
                "status": out.get("status"), "latency_ms": latency,
                "tokens": (out.get("usage") or {}).get("in", 0)
                          + (out.get("usage") or {}).get("out", 0),
                "tools": len(tool_steps),
                "tools_ok": sum(1 for s in tool_steps if s.get("status") == "ok"),
                "citations": len(out.get("citations") or []),
                "degraded": bool(out.get("degraded")),
                "answer_chars": len(out.get("answer") or ""),
                "error": out.get("error", ""),
            })
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            rows.append({"id": c["id"], "layer": c["layer"], "intent_ok": False,
                         "status": "exception", "latency_ms": int((time.time() - t0) * 1000),
                         "tokens": 0, "tools": 0, "tools_ok": 0, "citations": 0,
                         "degraded": True, "answer_chars": 0, "error": str(e)})

    lat = sorted(r["latency_ms"] for r in rows)
    tools_total = sum(r["tools"] for r in rows)
    need_citation = [r for r in rows if r["layer"] in ("retrieval", "mixed")]
    return {
        "base": base, "cases": len(rows), "skipped_report": skipped,
        "completion_rate": (sum(1 for r in rows if r["status"] == "done") / len(rows))
        if rows else 0.0,
        "intent_accuracy": (sum(1 for r in rows if r["intent_ok"]) / len(rows))
        if rows else 0.0,
        "tool_success_rate": (sum(r["tools_ok"] for r in rows) / tools_total)
        if tools_total else 1.0,
        "citation_coverage": (sum(1 for r in need_citation if r["citations"] > 0)
                              / len(need_citation)) if need_citation else 1.0,
        "degraded_rate": (sum(1 for r in rows if r["degraded"]) / len(rows))
        if rows else 0.0,
        "p50_latency_ms": int(statistics.median(lat)) if lat else 0,
        "p95_latency_ms": lat[int(len(lat) * 0.95) - 1] if lat else 0,
        "avg_tokens": int(statistics.mean([r["tokens"] for r in rows])) if rows else 0,
        "failures": [r for r in rows if r["status"] != "done" or not r["intent_ok"]],
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Week 1 Agent 基线评估")
    ap.add_argument("--cases", default=str(ROOT / "data/eval/agent_cases.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/eval/agent_baseline.json"))
    ap.add_argument("--live", default="", help="服务地址，如 http://127.0.0.1:8010")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（调试用）")
    ap.add_argument("--include-report", action="store_true",
                    help="live 模式也跑报告类（会在目标库建草稿）")
    ap.add_argument("--no-tools", action="store_true", help="只评路由，不执行工具")
    args = ap.parse_args()

    cases = load_cases(Path(args.cases))
    if args.limit:
        cases = cases[:args.limit]
    meta.init_db()

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": "live" if args.live else "offline",
        "planner": "rule",
        "duckdb": settings.duckdb_path,
        "cases": len(cases),
        "layers": {k: sum(1 for c in cases if c["layer"] == k)
                   for k in sorted({c["layer"] for c in cases})},
    }
    result.update(offline(cases, run_tools=not args.no_tools))
    if args.live:
        result["live"] = live(cases, args.live, args.include_report)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    r, p, f, t = result["routing"], result["planning"], result["refusal"], result["tools"]
    print(f"cases={len(cases)}  mode={result['mode']}")
    print(f"route_accuracy   {pct(r['accuracy'])}")
    print(f"tool_plan_match  {pct(p['tool_match'])}")
    print(f"refusal          precision {pct(f['precision'])} / recall {pct(f['recall'])}")
    print(f"tool_success     {pct(t['success_rate'])} "
          f"(attempted {t['attempted']}, skipped {t['skipped']})")
    if r["failures"]:
        print("route failures:")
        for x in r["failures"]:
            print(f"  - {x['id']}: want={x['want']} got={x['got']}")
    if p["failures"]:
        print("plan failures:")
        for x in p["failures"]:
            print(f"  - {x['id']}: want={x['want']} got={x['planned']}")
    if args.live:
        lv = result["live"]
        print(f"live             completion {pct(lv['completion_rate'])} / "
              f"p95 {lv['p95_latency_ms']}ms / tokens {lv['avg_tokens']} / "
              f"citation {pct(lv['citation_coverage'])}")
        for x in lv["failures"][:5]:
            print(f"  - {x['id']}: {x['status']} {x['error']}")
    print(f"baseline -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
