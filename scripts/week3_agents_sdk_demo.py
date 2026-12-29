"""Week 3 Day 15：OpenAI Agents SDK 只读对比 demo。

和自研 loop（app/agent/loop.py）跑同一类只读场景：检索 → 引用回答。
额外演示 handoff（triage → research）与 Session；trace 用 new_items 观察，
不上报 OpenAI（set_tracing_disabled）。

依赖运行中的 API（只读）：http://localhost:8010/search

运行（独立 venv，不进生产镜像——0.26 要求 pydantic>=2.12 / starlette>=1.3，
与 FastAPI 0.115 冲突）：

    python3.12 -m venv /tmp/w3-agents-venv
    /tmp/w3-agents-venv/bin/pip install openai-agents
    /tmp/w3-agents-venv/bin/python scripts/week3_agents_sdk_demo.py
    # 指定问题：... demo.py "最近 1.6T 光模块有哪些进展？"
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from agents import (Agent, OpenAIChatCompletionsModel, Runner, SQLiteSession,
                    function_tool, handoff, set_tracing_disabled)
from openai import AsyncOpenAI

set_tracing_disabled(True)  # 对比 demo 不上报；轨迹看 RunResult.new_items

ROOT = Path(__file__).resolve().parents[1]
API = os.environ.get("RAG_API", "http://localhost:8010")


def _env(name: str) -> str:
    """优先环境变量，其次项目 .env（demo 不依赖 python-dotenv）。"""
    if os.environ.get(name):
        return os.environ[name]
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


BASE = _env("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
MODEL = _env("DEEPSEEK_MODEL") or "deepseek-chat"
KEY = _env("DEEPSEEK_API_KEY")
if not KEY:
    sys.exit("缺少 DEEPSEEK_API_KEY：在项目 .env 或环境变量里配置")

# DeepSeek 走 OpenAI 兼容 /chat/completions，用自定义 client 接入 Agents SDK
model = OpenAIChatCompletionsModel(
    model=MODEL, openai_client=AsyncOpenAI(base_url=BASE, api_key=KEY))


@function_tool
def search_docs(query: str, top_k: int = 5) -> str:
    """检索 ETF 投研知识库（新闻/研报/公告），返回带标题、页码和分数的片段。"""
    params = urllib.parse.urlencode({"q": query, "top_k": top_k})
    with urllib.request.urlopen(f"{API}/search?{params}", timeout=30) as r:
        data = json.loads(r.read())
    hits = data.get("hits") or []
    if not hits:
        return "（没有检索到相关材料）"
    lines = []
    for i, h in enumerate(hits, 1):
        lines.append(
            f"[{i}] 《{h.get('title') or '无标题'}》 doc={h.get('doc_id')} "
            f"p{h.get('page') or 0} score={float(h.get('score') or 0):.4f}\n"
            f"{(h.get('text') or '')[:260]}")
    return "\n\n".join(lines)


research = Agent(
    name="research_agent",
    instructions=("你只依据 search_docs 返回的材料回答；每个结论后用 [n] 标注来源编号；"
                  "材料里没有的明确说“材料里没有”。回答控制在 200 字内。"),
    model=model,
    tools=[search_docs],
)

triage = Agent(
    name="triage_agent",
    instructions=("你是入口分诊。问候、自我介绍等闲聊直接简短回答；"
                  "需要查资料、问行情或投研时，直接调用转交工具交给 research_agent，"
                  "不要先说“我转给…”之类的过渡语，也不要自己检索。"),
    model=model,
    # 嵌套历史（nest_handoff_history）会把对话压成摘要块，DeepSeek 容易误读为“已转交”；
    # 关闭后 research_agent 拿到原始用户问题，能正常进入检索
    handoffs=[handoff(research, nest_handoff_history=False)],
)


def _brief(item) -> str:
    """把 SDK 的 item 压成一行，模拟自研 agent_steps 的观察粒度。"""
    name = type(item).__name__
    raw = getattr(item, "raw_item", None)
    if name == "ToolCallItem" and raw is not None:
        return f"{name}: {getattr(raw, 'name', '?')}({getattr(raw, 'arguments', '')[:80]})"
    if name == "ToolCallOutputItem":
        return f"{name}: {str(getattr(item, 'output', ''))[:100]}"
    if name == "HandoffCallItem" and raw is not None:
        return f"{name}: → {getattr(raw, 'name', '?')}"
    if name == "HandoffOutputItem":
        src = getattr(item, "source_agent", None)
        tgt = getattr(item, "target_agent", None)
        return f"{name}: {getattr(src, 'name', src)} → {getattr(tgt, 'name', tgt)}"
    if name == "MessageOutputItem" and raw is not None:
        parts = getattr(raw, "content", None) or []
        text = getattr(parts[0], "text", "") if parts else ""
        return f"{name}: {text[:100]}"
    return name


async def ask(agent: Agent, question: str, session: SQLiteSession) -> None:
    t0 = time.time()
    result = await Runner.run(agent, question, session=session)
    ms = int((time.time() - t0) * 1000)
    print(f"\n=== 问题：{question}")
    print(f"=== 回答（{ms} ms，last_agent={result.last_agent.name}）\n{result.final_output}")
    print("--- trace（RunResult.new_items，按发生顺序）")
    for i, item in enumerate(result.new_items, 1):
        print(f"{i:2d}. {_brief(item)}")


async def main() -> None:
    session = SQLiteSession("week3-demo", "/tmp/week3_agents_demo.db")
    if len(sys.argv) > 1:
        await ask(triage, " ".join(sys.argv[1:]), session)
        return
    # 默认两问：第一问触发 handoff + 检索；第二问验证 Session 记忆
    await ask(triage, "最近 1.6T 光模块有哪些进展？涉及哪些公司？", session)
    await ask(triage, "刚才说的是哪个行业？", session)


if __name__ == "__main__":
    asyncio.run(main())
