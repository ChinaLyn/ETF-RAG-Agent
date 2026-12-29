#!/usr/bin/env python3
"""RAG 基础审计：入库元数据、引用可回溯、检索健康度、索引一致性。

产出 `data/eval/rag_audit.json` 与一段人读摘要。设计原则：

* **只读**：全部查询走 SELECT，不改库、不重建索引；
* **可回归**：同一份库重复跑结果稳定，适合放进周报或 CI 的 smoke；
* **报缺口而不是报分数**：page / published_at / extractor 覆盖率低于阈值就列出来，
  具体是哪类文档缺，而不是给一个笼统的「质量分」。

用法（容器内，能连 Milvus 时检索探针才有意义）：
  python scripts/audit_rag.py            # 摘要 + 写 json
  python scripts/audit_rag.py --no-probe # 只审计元数据，不调检索
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings          # noqa: E402
from app.ingest import meta              # noqa: E402

# 覆盖四类问法：事件、政策、研报、概念。探针只看「有没有召回、引用能否回表」，
# 不判断相关性 —— 相关性由 data/eval/retrieval_cases.jsonl 评估。
PROBES = [
    "光模块 1.6T 放量",
    "煤炭行业年度策略",
    "特别国债 注资 大行",
    "OpenAI 芯片 部署",
    "机器人 融资",
    "美债 收益率",
]


def _pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 1) if d else 0.0


def audit_meta() -> dict:
    """文档/块的数量、类型分布与元数据覆盖率。"""
    with meta.conn() as c:
        docs = c.execute(
            "select count(*) n from documents where deleted_at is null").fetchone()["n"]
        chunks = c.execute("select count(*) n from chunks").fetchone()["n"]
        by_type = {r["doc_type"]: r["n"] for r in c.execute(
            """select doc_type, count(*) n from documents
               where deleted_at is null group by doc_type order by n desc""")}
        by_status = {r["status"]: r["n"] for r in c.execute(
            """select status, count(*) n from documents
               where deleted_at is null group by status""")}
        by_modality = {r["modality"]: r["n"] for r in c.execute(
            "select modality, count(*) n from chunks group by modality")}
        by_extractor = {r["extractor"] or "(空)": r["n"] for r in c.execute(
            "select extractor, count(*) n from chunks group by extractor")}
        chunk_row = c.execute(
            """select count(*) n,
                      sum(case when page > 0 then 1 else 0 end) paged,
                      sum(case when heading != '' then 1 else 0 end) headed,
                      sum(case when token_count > 0 then 1 else 0 end) counted,
                      avg(char_len) avg_chars
               from chunks""").fetchone()
        doc_row = c.execute(
            """select count(*) n,
                      sum(case when published_at != '' then 1 else 0 end) dated,
                      sum(case when title != '' then 1 else 0 end) titled,
                      sum(case when url != '' then 1 else 0 end) with_url
               from documents where deleted_at is null""").fetchone()
        # 转载：同一 content_hash 出现多次（R5 只留一份向量，但台账会多行）
        dup_groups = c.execute(
            """select count(*) n from (
                 select content_hash from documents
                 where deleted_at is null and content_hash != ''
                 group by content_hash having count(*) > 1)""").fetchone()["n"]
        # 孤儿块：文档已软删但块还在（检索回表会过滤，但会浪费向量）
        orphans = c.execute(
            """select count(*) n from chunks c
               left join documents d on d.id = c.doc_id
               where d.id is null or d.deleted_at is not null""").fetchone()["n"]
        pending = c.execute(
            "select count(*) n from chunks where indexed_at is null").fetchone()["n"]
        fts_rows = None
        try:
            fts_rows = c.execute("select count(*) n from chunks_fts").fetchone()["n"]
        except Exception:
            pass          # 老库没有 FTS，回退 LIKE
        trigram = c.execute(
            "select sql from sqlite_master where type='table' and name='chunks_fts'").fetchone()

    return {
        "docs": docs, "chunks": chunks,
        "docs_by_type": by_type, "docs_by_status": by_status,
        "chunks_by_modality": by_modality, "chunks_by_extractor": by_extractor,
        "coverage": {
            "published_at_pct": _pct(doc_row["dated"] or 0, doc_row["n"] or 0),
            "title_pct": _pct(doc_row["titled"] or 0, doc_row["n"] or 0),
            "url_pct": _pct(doc_row["with_url"] or 0, doc_row["n"] or 0),
            "page_pct": _pct(chunk_row["paged"] or 0, chunk_row["n"] or 0),
            "heading_pct": _pct(chunk_row["headed"] or 0, chunk_row["n"] or 0),
            "token_count_pct": _pct(chunk_row["counted"] or 0, chunk_row["n"] or 0),
        },
        "avg_chunk_chars": round(float(chunk_row["avg_chars"] or 0), 1),
        "duplicate_hash_groups": dup_groups,
        "orphan_chunks": orphans,
        "pending_vectors": pending,
        "fts": {
            "rows": fts_rows,
            "trigram": bool(trigram and "trigram" in (trigram["sql"] or "")),
            "lag_rows": (chunks - fts_rows) if fts_rows is not None else None,
        },
    }


def audit_citations() -> dict:
    """引用能否回到文档/块：这是 Day 8 的硬验收项。"""
    with meta.conn() as c:
        msg = c.execute(
            """select count(*) n,
                      sum(case when kind='text' then 1 else 0 end) text_n,
                      sum(case when used=1 then 1 else 0 end) used_n
               from message_citations""").fetchone()
        msg_bad = c.execute(
            """select count(*) n from message_citations mc
               left join chunks c on c.id = mc.chunk_id
               where mc.kind='text' and (mc.chunk_id = '' or c.id is null)""").fetchone()["n"]
        rep = c.execute(
            """select count(*) n,
                      sum(case when kind='text' then 1 else 0 end) text_n,
                      sum(case when kind='sql' then 1 else 0 end) sql_n
               from report_citations""").fetchone()
        rep_bad = c.execute(
            """select count(*) n from report_citations rc
               left join chunks c on c.id = rc.chunk_id
               where rc.kind='text' and (rc.chunk_id = '' or c.id is null)""").fetchone()["n"]
        docs_with_report = c.execute(
            "select count(distinct report_id) n from report_citations").fetchone()["n"]

    return {
        "message_citations": {"total": msg["n"] or 0, "text": msg["text_n"] or 0,
                              "used": msg["used_n"] or 0, "unresolvable": msg_bad,
                              "resolvable_pct": _pct((msg["text_n"] or 0) - msg_bad,
                                                     msg["text_n"] or 0)},
        "report_citations": {"total": rep["n"] or 0, "text": rep["text_n"] or 0,
                             "sql": rep["sql_n"] or 0, "unresolvable": rep_bad,
                             "resolvable_pct": _pct((rep["text_n"] or 0) - rep_bad,
                                                    rep["text_n"] or 0),
                             "reports": docs_with_report},
    }


def audit_retrieval(probes: list[str]) -> dict:
    """探针只验证管道：能召回、命中能回表、页码/出处字段是否随行。"""
    from app.rag.retriever import retrieve

    rows, ok = [], 0
    for q in probes:
        t0 = time.time()
        try:
            hits = retrieve(q, top_k=5)
            ms = int((time.time() - t0) * 1000)
            top = hits[0] if hits else None
            hydrated = bool(top and top.text)
            ok += int(bool(hits) and hydrated)
            rows.append({
                "query": q, "hits": len(hits), "latency_ms": ms,
                "hydrated": hydrated,
                "top_title": (top.title if top else "")[:80],
                "top_page": int((top.meta or {}).get("page") or 0) if top else 0,
                "top_published_at": (top.meta or {}).get("published_at", "") if top else "",
            })
        except Exception as e:                     # 向量库不可用不应让审计崩掉
            rows.append({"query": q, "hits": 0, "error": f"{type(e).__name__}: {e}"})
    return {"probes": len(probes), "healthy": ok,
            "healthy_pct": _pct(ok, len(probes)), "rows": rows}


def summarize(a: dict) -> str:
    cov = a["meta"]["coverage"]
    mc, rc = a["citations"]["message_citations"], a["citations"]["report_citations"]
    lines = [
        f"文档 {a['meta']['docs']} / 块 {a['meta']['chunks']} / 待补向量 {a['meta']['pending_vectors']}",
        f"类型：{a['meta']['docs_by_type']}",
        f"覆盖：published_at {cov['published_at_pct']}% · 标题 {cov['title_pct']}% · "
        f"URL {cov['url_pct']}% · 页码 {cov['page_pct']}%",
        f"FTS：{a['meta']['fts']}",
        f"消息引用：{mc['total']} 条，可回溯 {mc['resolvable_pct']}%（坏 {mc['unresolvable']}）",
        f"报告引用：{rc['total']} 条，可回溯 {rc['resolvable_pct']}%（坏 {rc['unresolvable']}）",
    ]
    if "retrieval" in a:
        r = a["retrieval"]
        lines.append(f"检索探针：{r['healthy']}/{r['probes']} 健康（{r['healthy_pct']}%）")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="RAG 基础审计")
    ap.add_argument("--no-probe", action="store_true", help="跳过检索探针")
    ap.add_argument("--out", default=str(settings.data_dir / "eval" / "rag_audit.json"))
    ap.add_argument("--strict", action="store_true", help="引用不可回溯时返回非零退出码")
    args = ap.parse_args()

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "store": settings.store, "embed_provider": settings.embed_provider,
        "meta_db": str(settings.meta_db),
        "meta": audit_meta(),
        "citations": audit_citations(),
    }
    if not args.no_probe:
        report["retrieval"] = audit_retrieval(PROBES)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(summarize(report))
    print(f"\n已写入 {out}")

    bad = (report["citations"]["message_citations"]["unresolvable"]
           + report["citations"]["report_citations"]["unresolvable"])
    return 1 if (args.strict and bad) else 0


if __name__ == "__main__":
    raise SystemExit(main())
