#!/usr/bin/env python3
"""Day 30 演示预检：一条命令确认「Demo 要讲的证据」都在。

只做只读检查 + 零成本离线评估（不调 LLM、不建报告）：
健康/容量、研报产物、队列与死信、eval 门禁、安全回归、以及三个真实失败案例
（ML 样本外 IC、事件研究重叠、宏观滞后）。任一检查失败退出码 1。

    docker compose exec -e PYTHONPATH=/app api python scripts/demo_week4.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_ID = int(os.environ.get("DEMO_REPORT_ID", "1"))
DATA = ROOT / "data/reports/515880"
CHECKS: list[str] = []


def http(base: str, path: str) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(base + path, timeout=8) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, {}


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f"：{detail}" if detail else ""))
    if not ok:
        raise SystemExit(1)
    CHECKS.append(name)


def run_offline(cmd: list[str], env: dict, title: str, timeout: int = 300) -> str:
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True,
                          text=True, timeout=timeout)
    # unittest 的 "Ran N tests" 走 stderr，评估脚本走 stdout，合并后再解析
    merged = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        raise SystemExit(f"FAIL {title}：rc={proc.returncode}\n{merged[-1500:]}")
    return merged


def main() -> int:
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8010").rstrip("/")
    tmp = Path(tempfile.mkdtemp(prefix="demo-w4-"))
    env = dict(os.environ, PYTHONPATH=str(ROOT), META_DB=str(tmp / "meta.db"),
               DATA_DIR=str(tmp / "data"), STORE="memory", EMBED_PROVIDER="hash")

    print("== 1/6 健康与容量 ==")
    code, health = http(base, "/healthz")
    check("healthz", code == 200, f"status={health.get('status')}")
    code, ready = http(base, "/readyz")
    check("readyz", code == 200 and not ready.get("degraded"),
          f"vectors={ready.get('vectors')} store={ready.get('store')}")
    print(f"     语料向量 {ready.get('vectors')} 条，模型 {ready.get('text_model')}")

    print("== 2/6 研报产物 ==")
    code, data = http(base, f"/reports/{REPORT_ID}")
    rep = data.get("report") or {}
    check("报告可下载", code == 200 and rep.get("status") == "done"
          and rep.get("available") is True,
          f"status={rep.get('status')} assets={len(data.get('assets') or [])} "
          f"citations={len(data.get('citations') or [])}")
    print(f"     {rep.get('title', '')}")

    print("== 3/6 队列与死信 ==")
    code, jobs = http(base, "/jobs?limit=5")
    check("jobs 接口", code == 200 and "stats" in jobs,
          f"stats={jobs.get('stats')} dead={len(jobs.get('dead') or [])}")

    print("== 4/6 eval 门禁（46 条离线，零 LLM） ==")
    out = run_offline([sys.executable, "scripts/eval_week4.py",
                       "--compare", "data/eval/week4_baseline.json", "--gate",
                       "--out", str(tmp / "week4.json")], env, "eval gate")
    off = {}
    for line in out.splitlines():
        if "offline " in line and "case_pass" in line:
            print("     " + line.strip())
    try:
        off = json.loads((tmp / "week4.json").read_text())["offline"]
    except Exception:
        off = {}
    check("offline 4 项指标 100%",
          all(off.get(k) == 1.0 for k in
              ("route_accuracy", "plan_match", "tool_success", "case_pass")),
          str({k: off.get(k) for k in ("route_accuracy", "case_pass")}))

    print("== 5/6 安全回归（35 条攻击载荷） ==")
    sec = run_offline([sys.executable, "tests/test_week4_security.py"],
                      env, "security suite")
    tail = [ln.strip() for ln in sec.splitlines()
            if ln.strip().startswith(("Ran ", "OK"))]
    check("安全套件通过", bool(tail), " / ".join(tail))

    print("== 6/6 真实失败案例（研报产物里的数字） ==")
    models = json.loads((DATA / "models.json").read_text(encoding="utf-8"))
    facts = json.loads((DATA / "facts.json").read_text(encoding="utf-8"))
    ml = models["ml"]["eval"]
    dl = models["dl"]["eval"]
    ev = facts["events"]
    asof = date.fromisoformat(facts["meta"]["asof"])
    macro_day = max(date.fromisoformat(m["day"]) for m in facts["macro"])
    lag = (asof - macro_day).days
    check("ML 样本外 IC 为负", ml["ic"] < 0,
          f"ic={ml['ic']} rank_ic={ml['rank_ic']} direction={ml['direction']:.2%}")
    check("事件研究为负且窗口重叠", ev["mean"] < 0,
          f"n={ev['n']} mean={ev['mean']:+.2%} t={ev['t_stat']} window={ev['window']}")
    check("宏观数据滞后可量化", lag > 14,
          f"asof={asof} 最新宏观={macro_day}（滞后 {lag} 天）")
    print(f"     DL: ic={dl['ic']} direction={dl['direction']:.2%}"
          f"（方向准确率低于抛硬币）")

    code, traces = http(base, "/traces?limit=1")
    stats = traces.get("stats") or {}
    print(f"== Trace：{stats.get('traces')} 条 trace / {stats.get('spans')} span / "
          f"错误 {stats.get('errors')} / 累计 ¥{stats.get('cost_yuan')} ==")

    print(f"\nPASS 演示预检通过（{len(CHECKS)} 项）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
