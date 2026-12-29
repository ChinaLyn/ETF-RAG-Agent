"""Week 3 总结 demo：双引擎对齐 + Multi-Agent handoff 一图看。

依次跑三件事（全部只读，不写业务数据）：
1. loop 引擎：POST /agent/run {"engine":"loop"}；
2. graph 引擎：同题 {"engine":"graph"}，对比 status / 引用数 / answer 是否一致；
3. multi：进程内跑三角色 handoff（检索员 → 分析师 → 写手），打印成本与结构。

HITL（中断/放行/拒绝）与 checkpoint 恢复由回归测试覆盖，不在 demo 里重放：
    docker compose exec -e PYTHONPATH=/app api python tests/test_week3_graph.py

运行（容器内，API 在 localhost:8010）：

    docker compose exec -e PYTHONPATH=/app api python scripts/week3_demo.py
"""
from __future__ import annotations

import json
import time
import urllib.request

from app.agent import multi

API = "http://localhost:8010"
QUESTION = "最近 1.6T 光模块有哪些产业进展？"


def _ask(engine: str, question: str) -> dict:
    body = json.dumps({"question": question, "engine": engine}).encode()
    req = urllib.request.Request(
        f"{API}/agent/run", data=body,
        headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read())
    data["_ms"] = int((time.monotonic() - t0) * 1000)
    return data


def _summarize(tag: str, r: dict) -> None:
    usage = r.get("usage") or {}
    cites = len(r.get("citations") or [])
    refs = len({int(n) for n in multi.CITE_RE.findall(r.get("answer") or "")})
    print(f"[{tag}] status={r.get('status')} {r['_ms']}ms "
          f"turns={usage.get('turns')} tokens={usage.get('in')}+{usage.get('out')} "
          f"citations={cites} 编号引用={refs} message_id={r.get('message_id')}")


def main() -> None:
    print(f"=== Week 3 demo | 问题：{QUESTION}\n")

    loop_r = _ask("loop", QUESTION)
    _summarize("loop ", loop_r)

    graph_r = _ask("graph", QUESTION)
    _summarize("graph", graph_r)

    same = (loop_r.get("status") == graph_r.get("status")
            and len(loop_r.get("citations") or []) == len(graph_r.get("citations") or []))
    print(f"\n双引擎对齐：status/引用数 {'一致' if same else '不一致（需排查）'}")
    print(f"loop  前 80 字：{(loop_r.get('answer') or '')[:80]}")
    print(f"graph 前 80 字：{(graph_r.get('answer') or '')[:80]}")

    print("\n=== multi handoff（检索员 → 分析师 → 写手）")
    m = multi.run(QUESTION)
    print(f"材料 {m['hits']} 条，大纲 {len(m['outline'].get('sections') or [])} 节，"
          f"引用 {len(m['citations'])} 条，{m['ms']}ms，usage {m['usage']}")
    print(f"queries：{m['queries']}")
    print(f"简报前 120 字：{(m['answer'] or '')[:120].replace(chr(10), ' ')}")

    print("\n=== 汇总")
    print(f"loop/graph/multi 三条链路均完成；HITL 与恢复语义见 tests/test_week3_graph.py")


if __name__ == "__main__":
    main()
