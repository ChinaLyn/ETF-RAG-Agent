"""Week 3 Day 20：Multi-Agent vs 单 Agent 收益对比（真实 LLM + 检索）。

同一主题跑两条链路：
1. multi：app.agent.multi 的三角色 handoff（检索员 → 分析师 → 写手）；
2. 单 agent：POST /agent/run（默认 graph 引擎），同一模型同一检索。

指标：字数、小节数、唯一引用数、耗时、token。
验收口径：multi 的「结构 + 引用覆盖」要有明确提升，否则回退（写进 docs）。

在容器内跑（需要 /app 包与运行中的 API）：

    docker compose exec -e PYTHONPATH=/app api python scripts/week3_multi_compare.py
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.request

from app.agent import multi

API = "http://localhost:8010"
TOPIC = " ".join(sys.argv[1:]) or "1.6T 光模块最近的产业进展"


def _metrics(answer: str) -> dict:
    return {
        "chars": len(answer or ""),
        "sections": len(re.findall(r"^\*\*.+\*\*\s*$|^#{2,3} ", answer or "", re.M)),
        "citations": len({int(n) for n in multi.CITE_RE.findall(answer or "")}),
    }


def run_single(question: str) -> dict:
    """走服务端 /agent/run（默认引擎），返回与 multi 同构的指标。"""
    body = json.dumps({"question": question}).encode()
    req = urllib.request.Request(
        f"{API}/agent/run", data=body,
        headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read())
    ms = int((time.monotonic() - t0) * 1000)
    answer = data.get("answer") or ""
    usage = data.get("usage") or {}   # loop/graph 的响应结构：usage.{in,out,turns}
    return {"answer": answer, "ms": ms,
            "usage": {"calls": usage.get("turns") or 0,
                      "tokens_in": usage.get("in") or 0,
                      "tokens_out": usage.get("out") or 0},
            **{f"m_{k}": v for k, v in _metrics(answer).items()}}


def main() -> None:
    print(f"=== 主题：{TOPIC}\n")

    m = multi.run(TOPIC)
    m_metrics = _metrics(m["answer"])
    print(f"[multi] {m['ms']} ms，{m['hits']} 条材料，usage {m['usage']}")
    print(f"        queries={m['queries']}")
    print(f"        大纲 {len(m['outline'].get('sections') or [])} 节，"
          f"引用 {len(m['citations'])} 条")
    print(f"        {m_metrics}")

    s = run_single(TOPIC)
    print(f"\n[single] {s['ms']} ms，turns={s['usage']['calls']}，"
          f"tokens={s['usage']['tokens_in']}+{s['usage']['tokens_out']}")
    print(f"        {s['m_chars']} 字，{s['m_sections']} 节，{s['m_citations']} 引用")

    print("\n=== 对比")
    print(f"{'指标':<8}{'multi':>8}{'single':>8}")
    print(f"{'字数':<8}{m_metrics['chars']:>8}{s['m_chars']:>8}")
    print(f"{'小节':<8}{m_metrics['sections']:>8}{s['m_sections']:>8}")
    print(f"{'引用':<8}{m_metrics['citations']:>8}{s['m_citations']:>8}")
    print(f"{'ms':<8}{m['ms']:>8}{s['ms']:>8}")
    print(f"{'tokens':<8}{m['usage']['tokens_in'] + m['usage']['tokens_out']:>8}"
          f"{s['usage']['tokens_in'] + s['usage']['tokens_out']:>8}")

    print(f"\n--- multi 简报\n{m['answer']}\n")
    print(f"--- single 回答\n{s['answer']}")


if __name__ == "__main__":
    main()
