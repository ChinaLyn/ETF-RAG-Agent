"""Week 3 Day 17：Deep Agents 小实验（调研 + 一次最小验证）。

回答一个问题：Deep Agents 的 planning / filesystem / subagent 抽象，
对「检索 → 长报告分步写入」这类任务是否有实际价值？

实验任务：检索 1.6T 光模块进展 → 写 300 字带引用摘要 → 存到虚拟文件系统。
观察点：
1. 主 agent 是否用 write_todos 拆解任务；
2. 是否用 write_file / read_file 维护中间产物（而不是把所有材料塞进上下文）；
3. subagent（retriever）是否被 task 工具委派；
4. 文件落在 state["files"]（StateBackend，thread 内有效，不落磁盘）。

依赖运行中的 API（只读）：http://localhost:8010/search

运行（独立 venv，不进生产镜像——pydantic 2.14 与生产 2.10 冲突）:
    python3.12 -m venv /tmp/w3-deepagents-venv
    /tmp/w3-deepagents-venv/bin/pip install deepagents langchain-openai
    /tmp/w3-deepagents-venv/bin/python scripts/week3_deepagents_demo.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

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

model = ChatOpenAI(model=MODEL, base_url=BASE, api_key=KEY, temperature=0, timeout=120)


@tool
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
            f"p{h.get('page') or 0}\n{(h.get('text') or '')[:240]}")
    return "\n\n".join(lines)


retriever = {
    "name": "retriever",
    "description": "只做检索：给一个查询词，返回带来源编号的材料片段；不写结论、不写文件",
    "tools": [search_docs],
    "system_prompt": "你只负责按查询词调用 search_docs，把材料要点用 bullet 列出，每条标注 [n]。",
}

agent = create_deep_agent(
    model=model,
    tools=[search_docs],
    # 0.7.44 默认不装配 write_todos（源码注释：SDK no longer provides it by
    # default），planning 需显式加 TodoListMiddleware，否则提示词里的规划要求落空
    middleware=[TodoListMiddleware()],
    system_prompt=(
        "你是 ETF 投研助手。要求：\n"
        "1) 开始前先用 write_todos 把任务拆成 3-5 步；\n"
        "2) 检索走 search_docs 或委派 retriever，只依据材料下结论；\n"
        "3) 引用用 [n] 标注；\n"
        "4) 最终把摘要写到 reports/1.6t.md（用 write_file），写完用 read_file 复核。"),
    subagents=[retriever],
)

TASK = ("调研 1.6T 光模块最近的产业进展，写一份 300 字以内的带引用摘要，"
        "保存到 reports/1.6t.md")


def _brief(msg) -> str:
    """把 LangChain 消息压成一行，模拟自研 agent_steps 的观察粒度。"""
    if isinstance(msg, HumanMessage):
        return f"human: {str(msg.content)[:80]}"
    if isinstance(msg, AIMessage):
        parts = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                args = json.dumps(tc.get("args") or {}, ensure_ascii=False)
                parts.append(f"call {tc.get('name')}({args[:90]})")
        if msg.content:
            parts.append(f"ai: {str(msg.content)[:100]}")
        return " | ".join(parts) or "ai: (empty)"
    if isinstance(msg, ToolMessage):
        return f"result {msg.name}: {str(msg.content)[:120]}"
    return type(msg).__name__


def main() -> None:
    question = " ".join(sys.argv[1:]) or TASK
    t0 = time.time()
    result = agent.invoke({"messages": [HumanMessage(content=question)]},
                          config={"recursion_limit": 60})
    ms = int((time.time() - t0) * 1000)
    messages = result.get("messages") or []
    final = next((m for m in reversed(messages)
                  if isinstance(m, AIMessage) and m.content), None)
    print(f"=== 耗时 {ms} ms，消息数 {len(messages)}")
    print("=== 最终回答\n" + (str(final.content)[:800] if final else "（无）"))
    print("\n--- trace（LangChain 消息，按发生顺序）")
    for i, m in enumerate(messages, 1):
        print(f"{i:2d}. {_brief(m)}")

    files = result.get("files") or {}
    print(f"\n--- 虚拟文件系统（state['files']，{len(files)} 个）")
    for path, data in files.items():
        body = data.get("content") if isinstance(data, dict) else data
        print(f"\n[{path}]\n{str(body)[:600]}")


if __name__ == "__main__":
    main()
