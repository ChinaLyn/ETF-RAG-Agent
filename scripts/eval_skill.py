#!/usr/bin/env python3
"""Skill 评估：对 `etf-research-report` 的产物做「章节 / 数字 / 引用 / 合规」检查。

为什么评产物而不是评 prompt：

* 报告 skill 的价值在交付物，prompt 写得再漂亮，缺章节、数字对不上就是失败；
* 产物是结构化的（facts.json / models.json / evidence.json），可以精确断言，
  不需要 LLM-as-judge；
* 失败能定位到具体检查项（文件、章节、KPI、引用、合规），而不是一句「不好」。

默认真实产物目录（`data/reports/<code>`），不重新跑模型；
`--rebuild` 会调 `scripts/report/build_report.py` 生成到临时目录再评，
`--repeat N` 连跑 N 次并比对 facts/models，用于验证「重复运行产物稳定」。

用法（容器内）：
  python scripts/eval_skill.py
  python scripts/eval_skill.py --check-db
  python scripts/eval_skill.py --rebuild --repeat 2
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FORBIDDEN = re.compile(r"(稳赚|必涨|保证收益|包赚|(建议|维持|给予)\s*(买入|增持|强烈推荐))")
DISCLAIMER = ("不构成投资建议", "免责声明", "风险提示")
CITE = re.compile(r"\[(\d{1,2})\]")


def load(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def pct_variants(x: float) -> set[str]:
    v = x * 100
    return {f"{v:.1f}%", f"{v:.2f}%", f"{v:+.1f}%", f"{v:+.2f}%"}


def evaluate(out_dir: Path, case: dict, *, check_db: bool = False) -> dict:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str = "", fatal: bool = True) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail,
                       "fatal": fatal})

    files = {n: out_dir / n for n in
             ("report.html", "report.md", "facts.json", "models.json", "evidence.json")}
    missing = [n for n, p in files.items() if not p.exists()]
    add("files", not missing, f"缺 {missing}" if missing else "5 个产物齐全")
    if missing:
        return {"case": case["id"], "dir": str(out_dir), "checks": checks,
                "passed": False}

    md = files["report.md"].read_text(encoding="utf-8")
    html = files["report.html"].read_text(encoding="utf-8")
    facts = load(files["facts.json"], {})
    models = load(files["models.json"], {})
    evidence = load(files["evidence.json"], {})

    # 1. 章节
    heads = [ln.lstrip("#").strip() for ln in md.splitlines() if ln.startswith("#")]
    absent = [s for s in case.get("sections", []) if not any(s in h for h in heads)]
    add("sections", not absent, f"缺章节 {absent}" if absent else
        f"{len(case.get('sections', []))} 个章节齐全")

    # 2. KPI 与 facts.json 一致（1y/3y/all 的收益、回撤、波动）
    bad = []
    for path in case.get("kpis", []):
        cur = facts
        for part in path.split("."):
            cur = (cur or {}).get(part)
        if not isinstance(cur, (int, float)):
            bad.append(f"{path}=缺失")
            continue
        if not any(v in md for v in pct_variants(float(cur))):
            bad.append(f"{path}={cur} 未在正文出现")
    add("kpis", not bad, "；".join(bad) if bad else f"{len(case.get('kpis', []))} 个 KPI 一致")

    # 3. 图表：文件存在且在正文被引用
    charts = sorted((out_dir / "charts").glob("*.svg"))
    add("charts", len(charts) >= case.get("min_charts", 6),
        f"{len(charts)} 张 SVG，要求 ≥{case.get('min_charts', 6)}")
    dangling = [c.name for c in charts if f"charts/{c.name}" not in md]
    add("chart_refs", not dangling, f"未被正文引用：{dangling}" if dangling else "图表均被引用")

    # 4. 引用：编号连续、数量够、可回溯
    refs = {int(x) for x in CITE.findall(md)}
    items = evidence.get("items") or []
    add("citations", len(items) >= case.get("min_citations", 3),
        f"{len(items)} 条证据，要求 ≥{case.get('min_citations', 3)}")
    if refs:
        add("citation_numbering", refs == set(range(1, max(refs) + 1)),
            f"编号 {sorted(refs)} 不连续" if refs != set(range(1, max(refs) + 1)) else
            f"[1]..[{max(refs)}] 连续")
        add("citation_bounds", max(refs) <= len(items),
            f"正文引用 [{max(refs)}] 超出证据数 {len(items)}" if max(refs) > len(items)
            else f"最大引用 [{max(refs)}] ≤ {len(items)} 条证据")
    else:
        add("citation_numbering", False, "正文没有引用编号")

    if check_db:
        from app.ingest import meta
        ids = [it.get("chunk_id") for it in items if it.get("chunk_id")]
        found = meta.get_chunks(ids) if ids else {}
        lost = [i for i in ids if i not in found]
        add("citation_db", not lost, f"{len(lost)}/{len(ids)} 条引用回不到块"
            if lost else f"{len(ids)} 条引用均可回表")

    # 5. 合规：无荐股措辞，含免责声明
    hits = FORBIDDEN.findall(md) + FORBIDDEN.findall(html)
    add("compliance_words", not hits, f"命中禁用措辞 {hits[:3]}" if hits else "无荐股措辞")
    has_disc = (any(w in md for w in DISCLAIMER) and
                any(w in html for w in DISCLAIMER))
    add("disclaimer", has_disc, "正文/HTML 缺免责声明" if not has_disc else
        "正文与 HTML 均含免责声明")

    # 6. HTML 可导出
    exportable = "导出 PDF" in html and "@media print" in html
    add("export_pdf", exportable, "缺导出按钮或打印样式" if not exportable else
        "导出按钮 + 打印样式齐全")

    # 7. 模型与数据完整性
    perf = facts.get("perf") or {}
    perf_ok = all(k in perf for k in ("1y", "3y", "all"))
    add("perf_periods", perf_ok,
        f"缺区间 {[k for k in ('1y', '3y', 'all') if k not in perf]}" if not perf_ok
        else "1y/3y/all 区间齐全")
    models_ok = bool(models.get("ml")) and bool(models.get("dl"))
    add("models", models_ok, "缺 ML/DL 结果" if not models_ok else "ML/DL 结果齐全")
    add("evidence_backend", bool(evidence.get("backend")),
        f"backend={evidence.get('backend')}")

    fatal_bad = [c for c in checks if not c["ok"] and c["fatal"]]
    return {"case": case["id"], "dir": str(out_dir), "checks": checks,
            "passed": not fatal_bad, "failed": [c["check"] for c in fatal_bad]}


def rebuild(case: dict, out: Path, no_evidence: bool = False) -> None:
    cmd = [sys.executable, str(ROOT / "scripts/report/build_report.py"),
           "--code", case["code"], "--topic", case.get("topic", ""),
           "--out", str(out)]
    if no_evidence:
        cmd.append("--no-evidence")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def stable(a: dict, b: dict) -> tuple[bool, list[str]]:
    """比对两次产物的数值主体，忽略生成时间。"""
    diffs = []

    def walk(x, y, path=""):
        if type(x) is not type(y):
            diffs.append(f"{path}: 类型不同")
            return
        if isinstance(x, dict):
            for k in x.keys() | y.keys():
                if k in ("generated_at",):
                    continue
                walk(x.get(k), y.get(k), f"{path}.{k}")
        elif isinstance(x, list):
            if len(x) != len(y):
                diffs.append(f"{path}: 长度 {len(x)} != {len(y)}")
            else:
                for i, (p, q) in enumerate(zip(x, y)):
                    walk(p, q, f"{path}[{i}]")
        elif isinstance(x, float):
            if abs(x - y) > 1e-9:
                diffs.append(f"{path}: {x} != {y}")
        elif x != y:
            diffs.append(f"{path}: {x} != {y}")

    walk(a, b)
    return not diffs, diffs[:8]


def main() -> int:
    ap = argparse.ArgumentParser(description="ETF 研报 skill 产物评估")
    ap.add_argument("--cases", default=str(ROOT / "data/eval/skill_cases.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/eval/skill_baseline.json"))
    ap.add_argument("--check-db", action="store_true", help="校验引用 chunk_id 可回表")
    ap.add_argument("--rebuild", action="store_true", help="重新生成产物再评（分钟级）")
    ap.add_argument("--repeat", type=int, default=0, help="连跑 N 次比对稳定性")
    ap.add_argument("--no-evidence", action="store_true", help="重建时跳过 RAG")
    ap.add_argument("--keep", action="store_true", help="保留重建的临时目录")
    args = ap.parse_args()

    cases = [json.loads(x) for x in Path(args.cases).read_text(encoding="utf-8").splitlines() if x.strip()]
    results, tmp_root = [], None
    try:
        for case in cases:
            if args.rebuild:
                tmp_root = tmp_root or Path(tempfile.mkdtemp(prefix="skill-eval-"))
                out = tmp_root / case["code"]
                print(f"[rebuild] {case['code']} → {out}")
                rebuild(case, out, args.no_evidence)
                results.append(evaluate(out, case, check_db=args.check_db))
                if args.repeat > 1:
                    snapshots = []
                    for i in range(args.repeat):
                        d = tmp_root / f"{case['code']}-r{i}"
                        rebuild(case, d, args.no_evidence)
                        snapshots.append((load(d / "facts.json", {}),
                                          load(d / "models.json", {})))
                    same = all(stable(snapshots[0][0], s[0])[0] and
                               stable(snapshots[0][1], s[1])[0]
                               for s in snapshots[1:])
                    results[-1]["stable"] = same
                    if not same:
                        results[-1]["stable_diff"] = (
                            stable(snapshots[0][0], snapshots[1][0])[1]
                            if len(snapshots) > 1 else [])
            else:
                out = Path(case["dir"])
                out = out if out.is_absolute() else ROOT / out
                results.append(evaluate(out, case, check_db=args.check_db))
    finally:
        if tmp_root and not args.keep:
            shutil.rmtree(tmp_root, ignore_errors=True)

    report = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "cases": len(results),
              "passed": sum(1 for r in results if r["passed"]),
              "results": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                              encoding="utf-8")

    for r in results:
        print(f"{'PASS' if r['passed'] else 'FAIL'} {r['case']} {r['dir']}")
        for c in r["checks"]:
            print(f"  {'✓' if c['ok'] else '✗'} {c['check']:<20} {c['detail']}")
        if "stable" in r:
            print(f"  {'✓' if r['stable'] else '✗'} stable              重复运行比对")
    print(f"\n通过 {report['passed']}/{report['cases']}，写入 {args.out}")
    return 0 if report["passed"] == report["cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
