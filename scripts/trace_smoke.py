"""Day 26 冒烟：跑一条 /chat + 一条 /agent/run，验证 trace 可回放、可定位慢点。

容器内用法（host 8010 被占时尤其适用）：

    docker compose exec -e PYTHONPATH=/app api python scripts/trace_smoke.py

预期：/chat 的 trace 有 retrieval + llm.chat；/agent/run 的 trace 有
agent.run/tool/llm.chat；详情里给出 slowest 与 /agent/runs/{id} 回放入口。
report 类型的 span 由 generate_report 工具触发（入队），单测已覆盖映射，
这里不制造真实报告任务，避免冒烟产生建模副作用。
"""
from __future__ import annotations

import json
import sys
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8010"


def req(method: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=180) as resp:
        return json.loads(resp.read())


def show_trace(trace_id: str, label: str) -> dict:
    d = req("GET", f"/traces/{trace_id}")
    print(f"\n[{label}] trace {trace_id} · {d['duration_ms']}ms · "
          f"tok {d['tokens_in']}+{d['tokens_out']} · ¥{d['cost_yuan']} · "
          f"errors {d['errors']}")
    print("  slowest:", ", ".join(f"{s['name']} {s['duration_ms']}ms"
                                 for s in d["slowest"]) or "-")
    print("  replay :", d["replay"])
    for s in d["spans"]:
        pad = "  " * s["depth"]
        tok = f" tok={s['tokens_in']}+{s['tokens_out']}" if s["tokens_in"] + s["tokens_out"] else ""
        print(f"  {pad}{s['name']} [{s['kind']}] {s['duration_ms']}ms "
              f"{s['status']}{tok}")
    return d


def main() -> int:
    print("== POST /chat ==")
    chat = req("POST", "/chat", {"question": "515880 最近有什么新闻？", "top_k": 3})
    print(f"answer: {chat['answer'][:80].replace(chr(10), ' ')}... "
          f"latency={chat['latency_ms']}ms tokens={chat['tokens']}")

    print("\n== POST /agent/run ==")
    run = req("POST", "/agent/run",
              {"question": "515880 最新收盘价和近一年收益？", "max_turns": 3})
    print(f"run={run['run_id']} status={run['status']} turns={run.get('turns')}")

    print("\n== GET /traces ==")
    lst = req("GET", "/traces?limit=10")
    print("stats:", lst["stats"])
    print("config:", lst["config"])
    for it in lst["items"]:
        print(f"- {it['root_name']} {it['duration_ms']}ms spans={it['spans']} "
              f"tok={it['tokens_in']}+{it['tokens_out']} ¥{it['cost_yuan']} "
              f"errors={it['errors']} forced={it['forced']}")

    chat_tid = next((it["trace_id"] for it in lst["items"]
                     if it["root_name"].endswith("/chat")), "")
    agent_tid = next((it["trace_id"] for it in lst["items"]
                      if " /agent/run" in it["root_name"]), "")
    checks = []
    if chat_tid:
        d = show_trace(chat_tid, "chat")
        kinds = {s["kind"] for s in d["spans"]}
        checks.append(("chat 有 retrieval span", "retrieval" in kinds))
        checks.append(("chat 有 llm span", "llm" in kinds))
        checks.append(("chat 可回放会话", bool(d["replay"]["session_id"])))
    else:
        checks.append(("找到 /chat trace", False))
    if agent_tid:
        d = show_trace(agent_tid, "agent")
        kinds = {s["kind"] for s in d["spans"]}
        checks.append(("agent 有 tool span", "tool" in kinds))
        checks.append(("agent 可回放 run", bool(d["replay"]["agent_url"])))
        checks.append(("有慢点定位", bool(d["slowest"])))
    else:
        checks.append(("找到 /agent/run trace", False))

    print("\n== 验收 ==")
    for name, ok in checks:
        print(f"  [{'OK' if ok else 'FAIL'}] {name}")
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
