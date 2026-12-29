"""Week 3 Day 18：Google ADK 2.16 最小 demo（survey）。

只做只读场景，验证 2.x 的两种形态：
1. LlmAgent（agent 形态）：工具调用 + InMemoryRunner 事件流；
2. Workflow（graph workflow 形态）：START → fetch → draft 两节点图，
   state 在节点间传递，draft 节点内直接调 litellm 生成摘要。

模型：DeepSeek 经 LiteLlm（litellm 的 deepseek provider）。
依赖运行中的 API（只读）：http://localhost:8010/search

运行（独立 venv，不进生产镜像——pydantic 2.14 与生产 2.10 冲突）:
    python3.12 -m venv /tmp/w3-adk-venv
    /tmp/w3-adk-venv/bin/pip install google-adk litellm
    /tmp/w3-adk-venv/bin/python scripts/week3_adk_demo.py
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

from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.adk.workflow import START, Edge, Workflow, node
from google.genai import types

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

# ADK 的模型对象：LiteLlm 透传 litellm，deepseek provider 读 api_key/api_base
llm = LiteLlm(model=f"deepseek/{MODEL}", api_key=KEY, api_base=BASE)


def _search(query: str, top_k: int = 5) -> list[dict]:
    params = urllib.parse.urlencode({"q": query, "top_k": top_k})
    with urllib.request.urlopen(f"{API}/search?{params}", timeout=30) as r:
        data = json.loads(r.read())
    return [
        {"title": h.get("title") or "", "doc_id": h.get("doc_id") or "",
         "text": (h.get("text") or "")[:300]}
        for h in (data.get("hits") or [])
    ]


def search_docs(query: str, top_k: int = 5) -> dict:
    """检索 ETF 投研知识库（新闻/研报/公告），返回带标题与片段的材料。

    Args:
        query: 检索词，例如「1.6T 光模块 进展」。
        top_k: 返回条数，默认 5。

    Returns:
        {"hits": [{"title", "doc_id", "text"}, ...]}
    """
    return {"hits": _search(query, top_k)}


# ── 形态 1：LlmAgent ──────────────────────────────────────────────────────
agent = Agent(
    name="research_agent",
    model=llm,
    description="ETF 投研检索助手",
    instruction=("你只依据 search_docs 返回的材料回答，每个结论后用 [n] 标注来源编号；"
                 "材料里没有的明确说“材料里没有”，回答控制在 150 字内。"),
    tools=[search_docs],
)


def _brief(event) -> str:
    """把 ADK Event 压成一行，模拟自研 agent_steps 的观察粒度。"""
    parts = []
    content = getattr(event, "content", None)
    for p in (getattr(content, "parts", None) or []):
        if getattr(p, "text", None):
            parts.append(f"text: {p.text[:100]}")
        fc = getattr(p, "function_call", None)
        if fc is not None:
            parts.append(f"call {fc.name}({json.dumps(fc.args or {}, ensure_ascii=False)[:80]})")
        fr = getattr(p, "function_response", None)
        if fr is not None:
            parts.append(f"result {fr.name}: {json.dumps(fr.response or {}, ensure_ascii=False)[:100]}")
    return " | ".join(parts) or "(no content)"


async def run_agent(question: str) -> None:
    runner = InMemoryRunner(agent=agent, app_name="week3-adk")
    session = await runner.session_service.create_session(
        app_name="week3-adk", user_id="demo")
    t0 = time.time()
    final = ""
    print(f"\n=== [agent 形态] 问题：{question}")
    async for event in runner.run_async(
        user_id="demo", session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part(text=question)]),
    ):
        if event.content:
            print(f"  {event.author or '?':<16} {_brief(event)}")
            for p in event.content.parts or []:
                if getattr(p, "text", None):
                    final = p.text
    print(f"--- 回答（{int((time.time() - t0) * 1000)} ms）\n{final[:600]}")


# ── 形态 2：Workflow（graph workflow）──────────────────────────────────────
@node(name="fetch")
def fetch(ctx, question: str) -> dict:
    """从 state 取 question，检索后把 hits 写回 state（节点返回值是 output 事件，
    不会自动合并进 state，跨节点共享数据要显式写 ctx.state）。"""
    hits = _search(question, top_k=5)
    ctx.state["hits"] = hits
    return {"hits": hits}


@node(name="draft")
def draft(ctx, question: str, hits: list) -> dict:
    """把 state 里的材料交给 LiteLlm 生成带引用的摘要。"""
    import litellm

    material = "\n\n".join(
        f"[{i}] {h['title']}\n{h['text'][:200]}" for i, h in enumerate(hits, 1))
    resp = litellm.completion(
        model=f"deepseek/{MODEL}", api_key=KEY, api_base=BASE,
        messages=[{"role": "user", "content":
                   f"根据材料写 150 字以内的摘要，每个结论标注 [n]；材料没有的不写。\n"
                   f"问题：{question}\n材料：\n{material}"}],
        timeout=120,
    )
    answer = resp.choices[0].message.content or ""
    ctx.state["answer"] = answer
    return {"answer": answer}


workflow = Workflow(
    name="digest_workflow",
    edges=[Edge(from_node=START, to_node=fetch),
           Edge(from_node=fetch, to_node=draft)],
)


async def run_workflow(question: str) -> None:
    runner = InMemoryRunner(node=workflow, app_name="week3-adk")
    session = await runner.session_service.create_session(
        app_name="week3-adk", user_id="demo")
    t0 = time.time()
    print(f"\n=== [workflow 形态] 问题：{question}")
    async for event in runner.run_async(
        user_id="demo", session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part(text=question)]),
        state_delta={"question": question},
    ):
        out = getattr(event, "output", None)
        if event.content:
            print(f"  {event.author or '?':<16} {_brief(event)}")
        elif out is not None:   # FunctionNode 的 output 事件没有 content
            print(f"  {event.author or '?':<16} output: {json.dumps(out, ensure_ascii=False)[:120]}")
    # workflow 结束后 state 在 session 里
    session = await runner.session_service.get_session(
        app_name="week3-adk", user_id="demo", session_id=session.id)
    answer = (session.state or {}).get("answer") or ""
    print(f"--- 回答（{int((time.time() - t0) * 1000)} ms）\n{answer[:600]}")


async def main() -> None:
    question = " ".join(sys.argv[1:]) or "最近 1.6T 光模块有哪些产业进展？"
    await run_agent(question)
    await run_workflow(question)


if __name__ == "__main__":
    asyncio.run(main())
