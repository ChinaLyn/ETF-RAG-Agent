#!/usr/bin/env python3
"""检索评估：向量 / 关键词 / 混合 / 混合+重排 四路对比。

指标定义（每个 case 只算一次，不做平均精度的近似）：

* **recall@10** —— top10 里至少有一条命中 `expect_any` 关键词的用例占比；
* **MRR@10** —— 第一条命中的名次倒数，未命中记 0；
* **p50/p95** —— 单次检索耗时（含 embedding，不含首次建连）。

匹配是「关键词出现在 title 或正文」：这不是语义相关性的完美代理，
但能稳定回答「换一版召回后，原来能搜到的还搜得到吗」。语义相关性
留给 Week 4 的 LLM-as-judge。

用法（容器内，连生产 Milvus 与 meta.db）：
  python scripts/eval_retrieval.py
  python scripts/eval_retrieval.py --limit 10 --modes vector,hybrid

产物：`data/eval/retrieval_baseline.json`
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings                       # noqa: E402
from app.rag.embedder import embed_texts               # noqa: E402
from app.rag.retriever import _hydrate, get_store, retrieve  # noqa: E402

MODES = ("vector", "keyword", "hybrid", "hybrid_rerank")
K = 10


def load_cases(path: Path, limit: int = 0) -> list[dict]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases[:limit] if limit else cases


def relevant(hit, expect: list[str]) -> bool:
    body = f"{getattr(hit, 'title', '')}\n{getattr(hit, 'text', '')}".lower()
    return any(e.lower() in body for e in expect)


def first_rank(hits: list, expect: list[str], k: int = K) -> int:
    for i, h in enumerate(hits[:k], 1):
        if relevant(h, expect):
            return i
    return 0


def search(mode: str, query: str) -> list:
    """四路召回。hybrid 两路直接调生产 `retrieve()`，保证评估的是同一份代码。"""
    if mode == "vector":
        vec = embed_texts([query])[0]
        return _hydrate(get_store().search(vec, top_k=K))[:K]
    if mode == "keyword":
        # keyword_search 已经带回正文；为空说明 FTS 不可用，如实记 0
        return get_store().keyword_search(query, top_k=K)[:K]
    if mode == "hybrid":
        return retrieve(query, top_k=K, use_rerank=False)
    if mode == "hybrid_rerank":
        return retrieve(query, top_k=K, use_rerank=True)
    raise ValueError(f"未知模式：{mode}")


def summarize(rows: list[dict], mode: str) -> dict:
    ranks = [r[mode]["rank"] for r in rows]
    lats = [r[mode]["latency_ms"] for r in rows]
    hit = [1 if x > 0 else 0 for x in ranks]
    return {
        "cases": len(rows),
        "recall@10": round(100.0 * sum(hit) / len(rows), 1) if rows else 0.0,
        "mrr@10": round(sum(1.0 / x for x in ranks if x) / len(rows), 4) if rows else 0.0,
        "p50_ms": int(statistics.median(lats)) if lats else 0,
        "p95_ms": int(sorted(lats)[max(int(len(lats) * 0.95) - 1, 0)]) if lats else 0,
        "miss": [r["id"] for r in rows if r[mode]["rank"] == 0],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="检索评估")
    ap.add_argument("--cases", default=str(settings.data_dir / "eval" / "retrieval_cases.jsonl"))
    ap.add_argument("--out", default=str(settings.data_dir / "eval" / "retrieval_baseline.json"))
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条，调参时用")
    ap.add_argument("--modes", default=",".join(MODES))
    args = ap.parse_args()

    cases = load_cases(Path(args.cases), args.limit)
    modes = [m.strip() for m in args.modes.split(",") if m.strip() in MODES]
    if not cases or not modes:
        print("没有用例或模式")
        return 2

    rows = []
    for i, case in enumerate(cases, 1):
        row = {"id": case["id"], "query": case["query"], "kind": case.get("kind", "")}
        for mode in modes:
            t0 = time.time()
            try:
                hits = search(mode, case["query"])
                err = ""
            except Exception as e:                 # 单条失败不应中断整轮
                hits, err = [], f"{type(e).__name__}: {e}"
            ms = int((time.time() - t0) * 1000)
            rank = first_rank(hits, case["expect_any"], K) if hits else 0
            row[mode] = {"rank": rank, "latency_ms": ms, "hits": len(hits),
                         "top": (hits[0].title[:60] if hits else ""), "error": err}
        rows.append(row)
        mark = " ".join(f"{m}={row[m]['rank'] or 'x'}" for m in modes)
        print(f"[{i:2d}/{len(cases)}] {case['id']} {case['query'][:28]:<30} {mark}")

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "store": settings.store, "embed_provider": settings.embed_provider,
        "k": K, "cases": len(cases),
        "metrics": {m: summarize(rows, m) for m in modes},
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n模式            recall@10  MRR@10  p50    p95")
    for m in modes:
        s = report["metrics"][m]
        print(f"{m:<15} {s['recall@10']:>8}%  {s['mrr@10']:>6}  "
              f"{s['p50_ms']:>4}ms {s['p95_ms']:>4}ms  miss={s['miss']}")
    print(f"\n已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
