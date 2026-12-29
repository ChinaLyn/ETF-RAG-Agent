"""Week 3 Day 20：Multi-Agent handoff 图（检索员 → 分析师 → 报告写手）。

独立入口，不改 /agent/run 的主循环：

    python -m app.agent.multi "1.6T 光模块最近的产业进展"

图（LangGraph，显式 handoff）：

    START → retrieve → analyze → write → END

* retrieve：检索员，把主题拆成 3 个 query，逐个走 search_docs（tools.call），
  合并去重后统一编号（hits[i] ↔ 引用 [i+1]，最多 12 条）；
* analyze：分析师，把材料压成 JSON 大纲（3-4 节，每节 2-3 点），解析失败时
  降级为「按材料前 3 条生成默认大纲」，不让一个坏 JSON 拖垮整条链路；
* write：报告写手，按大纲写 350-500 字简报，每个事实后标 [n]，输出 markdown。

与单 agent（loop/graph）的差别：
- 三个角色各自 system prompt，中间产物（queries/outline）可观测、可回放；
- 引用按「最终答案里真实出现的编号」回收，不引用没用到的材料；
- 成本更高（3 次 LLM + 3 次检索），收益看结构完整度与引用覆盖（见
  scripts/week3_multi_compare.py 的对比）。

LLM 与检索函数可注入（build_graph(llm_fn=..., search_fn=...)），便于测试。
"""
from __future__ import annotations

import json
import re
import sys
import time
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agent import llm
from app.agent import tools

MAX_HITS = 12
MAX_QUERIES = 3

# 引用形态：半角/全角方括号，允许括号内留白（[ 1 ]、【1】、［1］）
CITE_RE = re.compile(r"[\[［【]\s*(\d+)\s*[\]］】]")
# 检索词行首编号（"1. "、"2、"、"3)"、仅有编号的 "4."）；
# 小数点后必须跟空白或行尾，避免误伤 "1.6T"
_QUERY_NOISE_RE = re.compile(r"^\d+(?:[、)]|\.(?:\s+|$))\s*")

QUERY_SYS = (
    "你是投研检索员。把用户给的主题拆成 3 个互补的检索词，覆盖：现状/进展、"
    "关键公司或产品、风险或瓶颈。每行一个检索词，不要编号、不要解释。")
OUTLINE_SYS = (
    "你是 ETF 分析师。只依据给定材料，输出 JSON（不要 markdown 代码块）："
    '{"sections":[{"title":"小节标题","points":["要点1","要点2"]}]}。'
    "3-4 节，每节 2-3 个要点；要点里不要写引用编号，不要编造材料外的信息。")
WRITER_SYS = (
    "你是报告写手。按给定大纲写 400-700 字的中文简报，用 markdown，"
    "每节一个加粗小标题；每个事实后标注材料编号 [n]；只写材料里有的事实，"
    "材料里没有的关键数据明确说“材料里没有”，不要外推。"
    "结尾附一行来源清单：`来源：[1] 标题1；[2] 标题2`。")


class MultiState(TypedDict, total=False):
    topic: str
    queries: list[str]
    hits: list[dict]
    outline: dict
    answer: str
    citations: list[dict]
    usage: dict
    error: str


def _hit_text(h: dict) -> str:
    """材料正文：search_docs 返回 `snippet`；注入的 fake 可能用 `text`，两种都认。"""
    return str(h.get("text") or h.get("snippet") or "")


def _default_search(query: str, top_k: int = 5) -> list[dict]:
    res = tools.call("search_docs", {"query": query, "top_k": top_k})
    if not res.ok:
        return []
    return list((res.data or {}).get("hits") or [])


def _default_llm(messages: list[dict], response_format: dict | None = None
                 ) -> tuple[str, dict]:
    return llm.chat_full(messages, temperature=0.2, max_tokens=1200,
                         response_format=response_format, task="multi")


def _add_usage(total: dict, usage: dict) -> dict:
    return {
        "calls": int(total.get("calls") or 0) + 1,
        "tokens_in": int(total.get("tokens_in") or 0) + int(usage.get("prompt_tokens") or 0),
        "tokens_out": int(total.get("tokens_out") or 0) + int(usage.get("completion_tokens") or 0),
    }


def _parse_outline(text: str, hits: list[dict]) -> dict:
    """解析分析师输出；失败时按材料前 3 条降级成默认大纲。"""
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            outline = json.loads(m.group(0))
            sections = outline.get("sections") or []
            # 显式校验 list：`{"sections": 3}` 这类结构直接走降级，不让 TypeError 逃逸
            if isinstance(sections, list) and sections and all(
                    isinstance(s, dict) and s.get("title") for s in sections):
                return {"sections": sections[:4]}
        except (json.JSONDecodeError, AttributeError, TypeError):
            pass
    # 降级：每条材料一节（标题用材料标题），保证 writer 仍有结构可写
    return {"sections": [
        {"title": (h.get("title") or "未命名材料")[:30],
         "points": [_hit_text(h)[:80]]}
        for h in hits[:3]
    ] or [{"title": "材料不足", "points": ["知识库中未检索到相关材料"]}]}


def _recover_citations(answer: str, hits: list[dict]) -> list[dict]:
    """只回收最终答案里真实出现过的编号，rank 按出现顺序重排。"""
    used = [int(n) for n in CITE_RE.findall(answer or "")]
    items: list[dict] = []
    seen: set[int] = set()
    for n in used:
        if n in seen or not (1 <= n <= len(hits)):
            continue
        seen.add(n)
        h = hits[n - 1]
        doc_id = str(h.get("doc_id") or "")
        items.append({"kind": "text", "chunk_id": h.get("chunk_id") or "",
                      "doc_id": int(doc_id) if doc_id.isdigit() else None,
                      "rank": len(items) + 1, "score": float(h.get("score") or 0),
                      "source": "vector", "title": h.get("title") or "",
                      "quote": _hit_text(h)[:300], "used": True})
    return items


def build_graph(llm_fn: Callable[..., tuple[str, dict]] | None = None,
                search_fn: Callable[[str, int], list[dict]] | None = None):
    """构建三角色 handoff 图；llm_fn / search_fn 可注入（测试用 fake）。"""
    llm_fn = llm_fn or _default_llm
    search_fn = search_fn or _default_search

    def retrieve(state: MultiState) -> dict:
        topic = state["topic"]
        text, usage = llm_fn([
            {"role": "system", "content": QUERY_SYS},
            {"role": "user", "content": topic},
        ])
        queries = [ln.strip(" -•\t*").strip() for ln in (text or "").splitlines()]
        # 先清洗（剥项目符号/行首编号）再过滤空串，避免空 query 占掉 MAX_QUERIES 名额
        queries = [q for q in (_QUERY_NOISE_RE.sub("", q).strip() for q in queries) if q]
        queries = queries[:MAX_QUERIES] or [topic]
        hits: list[dict] = []
        seen: set[str] = set()
        for q in queries:
            for h in search_fn(q, 5):
                cid = str(h.get("chunk_id") or "")
                if cid and cid not in seen:
                    seen.add(cid)
                    hits.append(h)
        return {"queries": queries, "hits": hits[:MAX_HITS],
                "usage": _add_usage(state.get("usage") or {}, usage)}

    def analyze(state: MultiState) -> dict:
        hits = state.get("hits") or []
        material = "\n\n".join(
            f"[{i}] {h.get('title') or ''}\n{_hit_text(h)[:240]}"
            for i, h in enumerate(hits, 1)) or "（无材料）"
        text, usage = llm_fn([
            {"role": "system", "content": OUTLINE_SYS},
            {"role": "user", "content": f"主题：{state['topic']}\n材料：\n{material}"},
        ], response_format={"type": "json_object"})
        return {"outline": _parse_outline(text, hits),
                "usage": _add_usage(state.get("usage") or {}, usage)}

    def write(state: MultiState) -> dict:
        hits = state.get("hits") or []
        outline_text = json.dumps(state.get("outline") or {}, ensure_ascii=False)
        material = "\n\n".join(
            f"[{i}] {h.get('title') or ''}\n{_hit_text(h)[:240]}"
            for i, h in enumerate(hits, 1)) or "（无材料）"
        text, usage = llm_fn([
            {"role": "system", "content": WRITER_SYS},
            {"role": "user", "content":
                f"主题：{state['topic']}\n大纲：{outline_text}\n材料：\n{material}"},
        ], response_format=None)
        answer = (text or "").strip()
        return {"answer": answer, "citations": _recover_citations(answer, hits),
                "usage": _add_usage(state.get("usage") or {}, usage)}

    g = StateGraph(MultiState)
    g.add_node("retrieve", retrieve)
    g.add_node("analyze", analyze)
    g.add_node("write", write)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "analyze")
    g.add_edge("analyze", "write")
    g.add_edge("write", END)
    return g.compile()


def run(topic: str, llm_fn: Callable[..., tuple[str, dict]] | None = None,
        search_fn: Callable[[str, int], list[dict]] | None = None) -> dict:
    """跑一次三角色 handoff，返回结构化结果（含成本与中间产物）。"""
    started = time.monotonic()
    out = build_graph(llm_fn, search_fn).invoke({"topic": topic})
    return {
        "topic": topic,
        "queries": out.get("queries") or [],
        "hits": len(out.get("hits") or []),
        "outline": out.get("outline") or {},
        "answer": out.get("answer") or "",
        "citations": out.get("citations") or [],
        "usage": out.get("usage") or {},
        "ms": int((time.monotonic() - started) * 1000),
    }


def main() -> None:
    topic = " ".join(sys.argv[1:]) or "1.6T 光模块最近的产业进展"
    r = run(topic)
    print(f"=== 主题：{r['topic']}")
    print(f"=== queries：{r['queries']}")
    print(f"=== 材料 {r['hits']} 条，引用 {len(r['citations'])} 条，"
          f"耗时 {r['ms']} ms，usage {r['usage']}")
    print("\n=== 大纲")
    for s in (r["outline"].get("sections") or []):
        print(f"- {s.get('title')}: {s.get('points')}")
    print(f"\n=== 简报（{len(r['answer'])} 字）\n{r['answer']}")


if __name__ == "__main__":
    main()
