"""ETF 主题研究报告生成器（CLI 编排）。

用法（容器内）：
  python scripts/report/build_report.py --code 515880 \
      --topic "AI 算力光互联与 1.6T 放量" --out data/reports/515880

产物：
  report.html / report.md / facts.json / models.json / evidence.json / charts/*.svg
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import charts as charts_mod          # noqa: E402
import evidence as evidence_mod      # noqa: E402
import facts as facts_mod            # noqa: E402
import models as models_mod          # noqa: E402
import narrative                     # noqa: E402
import render                        # noqa: E402
from app.config import settings      # noqa: E402


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def persist(facts: dict, models: dict, evidence: dict, report: dict,
            out: Path, html_path: Path, md_path: Path,
            report_id: int = 0) -> int:
    """可选：写入 meta.db 的 reports / report_assets / report_citations。

    `report_id` 非 0 时改为原地 upsert（worker 队列路径）：先清旧资产/引用再插，
    kill 后重跑不会产生第二份报告或重复图表/引用行（Day 28 幂等契约）。
    """
    conn = sqlite3.connect(settings.meta_db)
    try:
        title = (f"{facts['snapshot'].get('name', '')}"
                 f"（{facts['meta']['code']}）：{facts['meta']['topic']}")
        params = json.dumps({"code": facts["meta"]["code"], "bench": facts["meta"]["bench"],
                             "topic": facts["meta"]["topic"]}, ensure_ascii=False)
        snapshot = json.dumps({"asof": facts["meta"]["asof"], "obs": facts["meta"]["obs"]},
                              ensure_ascii=False)
        narrative = md_path.read_text(encoding="utf-8")
        if report_id:
            rid = int(report_id)
            # 保留草稿 params 里的 out 等字段：worker 恢复执行要靠 out 定位产物目录（Day 28）
            old = conn.execute("select params from reports where id=?", (rid,)).fetchone()
            merged: dict = {}
            if old and old[0]:
                try:
                    merged = json.loads(old[0]) or {}
                except ValueError:
                    merged = {}
            merged.update({"code": facts["meta"]["code"], "bench": facts["meta"]["bench"],
                           "topic": facts["meta"]["topic"], "out": str(out)})
            params = json.dumps(merged, ensure_ascii=False)
            conn.execute("""
                update reports set template_id=?, template_version=?, title=?, params=?,
                    status='done', data_snapshot=?, narrative_md=?, output_path=?,
                    error='', finished_at=datetime('now')
                where id=?
            """, ("etf-research-report", 1, title, params, snapshot, narrative,
                  str(html_path), rid))
            conn.execute("delete from report_assets where report_id=?", (rid,))
            conn.execute("delete from report_citations where report_id=?", (rid,))
        else:
            cur = conn.execute("""
                insert into reports (template_id, template_version, title, params, status,
                                     data_snapshot, narrative_md, output_path, finished_at)
                values (?, ?, ?, ?, 'done', ?, ?, ?, datetime('now'))
            """, ("etf-research-report", 1, title, params, snapshot, narrative,
                  str(html_path)))
            rid = int(cur.lastrowid)

        seq = 0
        for name, svg in charts_mod.render_all(facts, models, facts["meta"]["bench_name"]).items():
            if not svg:
                continue
            seq += 1
            conn.execute("""
                insert into report_assets (report_id, kind, seq, title, path, data_range, source)
                values (?, 'chart', ?, ?, ?, ?, ?)
            """, (rid, seq, name, f"charts/{name}.svg", facts["meta"]["asof"], "Qoder 计算"))
        conn.execute("""
            insert into report_assets (report_id, kind, seq, title, path, source)
            values (?, 'data', 99, 'facts', 'facts.json', 'DuckDB')
        """, (rid,))
        conn.execute("""
            insert into report_assets (report_id, kind, seq, title, path, source)
            values (?, 'data', 100, 'models', 'models.json', 'Qoder 计算')
        """, (rid,))

        for it in evidence.get("items", []):
            conn.execute("""
                insert into report_citations (report_id, kind, chunk_id, doc_id, page, quote)
                values (?, 'text', ?, ?, ?, ?)
            """, (rid, str(it.get("chunk_id", "")), str(it.get("doc_id", "")),
                  int(it.get("page") or 0), (it.get("text") or "")[:300]))
        conn.commit()
        return rid
    finally:
        conn.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="ETF 主题研究报告生成器")
    ap.add_argument("--code", default="515880")
    ap.add_argument("--topic", default="AI 算力光互联与 1.6T 放量")
    ap.add_argument("--bench", default=facts_mod.BENCH_CODE)
    ap.add_argument("--peers", default="515050,159583,159994,159695,159507")
    ap.add_argument("--chain", default="", help="光模块链关键词，逗号分隔；默认用内置列表")
    ap.add_argument("--events", default="光模块,1.6T", help="事件研究关键词，逗号分隔")
    ap.add_argument("--out", default="")
    ap.add_argument("--org", default="Qoder 量化研究")
    ap.add_argument("--no-evidence", action="store_true")
    ap.add_argument("--persist", action="store_true", help="写入 meta.db 的 reports 三表")
    ap.add_argument("--report-id", type=int, default=0,
                    help="已存在的 reports.id：原地更新（worker 队列用）")
    args = ap.parse_args()

    chain_kw = [x.strip() for x in args.chain.split(",") if x.strip()] or facts_mod.CHAIN_KEYWORDS
    event_kw = [x.strip() for x in args.events.split(",") if x.strip()]
    peers = [x.strip() for x in args.peers.split(",") if x.strip()]
    out = Path(args.out or f"data/reports/{args.code}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "charts").mkdir(exist_ok=True)

    print(f"[1/5] 取数：{args.code} / 基准 {args.bench} / 同类 {len(peers)} 只")
    facts = facts_mod.collect(args.code, args.topic, peers, chain_kw, event_kw, args.bench)
    _dump(out / "facts.json", facts)
    print(f"     行情 {facts['meta']['obs']} 条，{facts['meta']['start']} → {facts['meta']['asof']}；"
          f"持仓 {facts['holdings'].get('report_date', '')}")

    print("[2/5] 模型：机器学习 + 深度学习 + 市场状态")
    models = models_mod.run(facts)
    _dump(out / "models.json", models)
    print(f"     ML IC={models['ml']['eval'].get('ic')}，DL IC={models['dl']['eval'].get('ic')}，"
          f"当前状态={models['regime']['current']['state']}")

    print("[3/5] 证据：RAG 检索")
    if args.no_evidence:
        evidence = {"backend": "skipped", "items": [], "queries": [], "errors": []}
    else:
        evidence = evidence_mod.collect(args.topic, facts["snapshot"].get("name", ""),
                                        args.code, chain_kw)
    _dump(out / "evidence.json", evidence)
    print(f"     后端 {evidence.get('backend')}，引用 {len(evidence.get('items', []))} 条")

    print("[4/5] 图表与正文")
    chart_map = charts_mod.render_all(facts, models, facts["meta"]["bench_name"])
    for name, svg in chart_map.items():
        if svg:
            (out / "charts" / f"{name}.svg").write_text(svg, encoding="utf-8")

    title = f"{facts['snapshot'].get('name', args.code)}（{args.code}）：{args.topic}"
    report = narrative.build(facts, models, evidence, chart_map,
                             {"org": args.org})
    html = render.render_html(report, title)
    md = render.render_markdown(report, title)
    html_path, md_path = out / "report.html", out / "report.md"
    html_path.write_text(html, encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")

    print("[5/5] 完成")
    print(f"     HTML : {html_path.resolve()}")
    print(f"     MD   : {md_path.resolve()}")
    print(f"     图表 : {len([v for v in chart_map.values() if v])} 张")

    if args.persist:
        rid = persist(facts, models, evidence, report, out, html_path, md_path,
                      report_id=args.report_id)
        print(f"     已写入 meta.db reports.id={rid}")


if __name__ == "__main__":
    main()
