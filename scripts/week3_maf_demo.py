"""Week 3 Day 19：Microsoft Agent Framework 1.26 最小 demo（survey）。

验证三件事：
1. Agent 形态：Agent + 普通函数工具（OpenAI 兼容客户端接 DeepSeek）；
2. Workflow 形态：executor 图（fetch → draft），ctx.send_message 传状态、
   ctx.yield_output 出结果；
3. Harness 观感：_harness 目录的 tool approval / middleware 抽象（本 demo 不启用）。

依赖运行中的 API（只读）：http://localhost:8010/search

运行（独立 venv，不进生产镜像——pydantic 2.14 与生产 2.10 冲突）:
    python3.12 -m venv /tmp/w3-maf-venv
    /tmp/w3-maf-venv/bin/pip install agent-framework agent-framework-openai
    /tmp/w3-maf-venv/bin/python scripts/week3_maf_demo.py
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

from agent_framework import Agent, WorkflowBuilder, WorkflowContext, executor
from agent_framework.openai import OpenAIChatCompletionClient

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

client = OpenAIChatCompletionClient(model=MODEL, api_key=KEY, base_url=BASE)


def _search(query: str, top_k: int = 5) -> list[dict]:
    params = urllib.parse.urlencode({"q": query, "top_k": top_k})
    with urllib.request.urlopen(f"{API}/search?{params}", timeout=30) as r:
        data = json.loads(r.read())
    return [
        {"title": h.get("title") or "", "doc_id": h.get("doc_id") or "",
         "text": (h.get("text") or "")[:300]}
        for h in (data.get("hits") or [])
    ]


def search_docs(query: str, top_k: int = 5) -> str:
    """检索 ETF 投研知识库（新闻/研报/公告），返回带标题与编号的材料。

    Args:
        query: 检索词，例如「1.6T 光模块 进展」。
        top_k: 返回条数，默认 5。
    """
    hits = _search(query, top_k)
    if not hits:
        return "（没有检索到相关材料）"
    return "\n\n".join(
        f"[{i}] 《{h['title']}》\n{h['text']}" for i, h in enumerate(hits, 1))


agent = Agent(
    client=client,
    name="research_agent",
    instructions=("你只依据 search_docs 返回的材料回答，每个结论后用 [n] 标注来源编号；"
                  "材料里没有的明确说“材料里没有”，回答控制在 150 字内。"),
    tools=[search_docs],
)


async def run_agent(question: str) -> None:
    t0 = time.time()
    print(f"\n=== [agent 形态] 问题：{question}")
    result = await agent.run(question)
    print(f"--- 回答（{int((time.time() - t0) * 1000)} ms）\n{(result.text or '')[:600]}")


# ── Workflow 形态：fetch → draft ─────────────────────────────────────────
@executor
async def fetch(question: str, ctx: WorkflowContext[dict]) -> None:
    """executor 入参是上游消息，用 ctx.send_message 传给下游。"""
    hits = _search(question, top_k=5)
    await ctx.send_message({"question": question, "hits": hits})


@executor
async def draft(payload: dict, ctx: WorkflowContext[str]) -> None:
    """draft 内直接用 openai SDK 调 DeepSeek，yield_output 出最终结果。"""
    from openai import OpenAI

    material = "\n\n".join(
        f"[{i}] {h['title']}\n{h['text'][:200]}"
        for i, h in enumerate(payload["hits"], 1))
    resp = OpenAI(base_url=BASE, api_key=KEY, timeout=120).chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content":
                   f"根据材料写 150 字以内的摘要，每个结论标注 [n]；材料没有的不写。\n"
                   f"问题：{payload['question']}\n材料：\n{material}"}],
    )
    await ctx.yield_output(resp.choices[0].message.content or "")


workflow = WorkflowBuilder(start_executor=fetch).add_edge(fetch, draft).build()


async def run_workflow(question: str) -> None:
    t0 = time.time()
    print(f"\n=== [workflow 形态] 问题：{question}")
    result = await workflow.run(question)
    outputs = result.get_outputs()
    print(f"--- 回答（{int((time.time() - t0) * 1000)} ms，事件 {len(result)} 条）\n"
          f"{(outputs[0] if outputs else '')[:600]}")


async def main() -> None:
    question = " ".join(sys.argv[1:]) or "最近 1.6T 光模块有哪些产业进展？"
    await run_agent(question)
    await run_workflow(question)


if __name__ == "__main__":
    asyncio.run(main())
