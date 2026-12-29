"""Agentic RAG：查询改写 → 多跳检索 → 证据充分性判定。

为什么要单独一层，而不是把 `retrieve()` 调大 top_k：

* 复合问题（「A 和 B 分别怎样」）里，A 的证据会把 B 的挤出 top-k；
  拆成子问题分别检索，再按 RRF 合并，才能两边的证据都进上下文。
* 「搜不到」和「搜到了但不够」是两种失败。前者要换关键词，后者要在回答里
  明确说缺什么 —— 让模型自己判断，它往往会编。
* 改写、多跳、判定都要能被测试，所以 `retrieve_fn` 可注入：单测不碰向量库。

这一层不生成 SQL、不回答，只负责「把材料找齐，并如实报告够不够」。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.rag.rerank import query_terms
from app.rag.retriever import _rrf, retrieve
from app.schema import Hit

# 连接词拆句：只处理显式的并列/递进，避免把「收益和回撤」这类指标组合拆坏
_SPLIT = re.compile(r"[；;。\n]|以及|还有|另外|同时|分别")
# 并列名词：两侧都够长才拆，至少能避免把「1.6T 和 800G」拆成两个单字
_AND = re.compile(r"\s*(?:和|与|、)\s*")
# 客套话与问句壳：检索时是噪声，改写成关键词后召回更稳
_NOISE = ("帮我", "请帮我", "请问", "麻烦", "我想知道", "想知道", "看一下", "看看",
          "一下", "怎么样", "如何看", "怎么看", "有什么", "有哪些", "是什么",
          "最近", "目前", "现在", "情况", "动态", "进展", "消息", "新闻", "相关")
_PUNCT = re.compile(r"[\s，。！？、,.!?;；:：\"'“”‘’（）()\[\]【】]+")


@dataclass
class AgenticResult:
    query: str
    hits: list[Hit]
    queries: list[str]
    sub_questions: list[str]
    hops: int
    coverage: float
    sufficient: bool
    reason: str = ""
    stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """给 agent_steps / 工具结果用的可 JSON 化视图（不含正文）。"""
        return {
            "query": self.query, "queries": self.queries,
            "sub_questions": self.sub_questions, "hops": self.hops,
            "coverage": round(self.coverage, 3), "sufficient": self.sufficient,
            "reason": self.reason, "hits": len(self.hits), "stats": self.stats,
        }


def split_sub_questions(question: str) -> list[str]:
    """把复合问题拆成子问题；拆不出就返回单条。"""
    q = (question or "").strip()
    if not q:
        return []
    parts: list[str] = []
    for chunk in _SPLIT.split(q):
        chunk = (chunk or "").strip(" ，,、")
        if not chunk:
            continue
        pieces = [p.strip(" ，,、") for p in _AND.split(chunk) if p.strip(" ，,、")]
        if len(pieces) > 1 and all(len(p) >= 3 for p in pieces):
            parts.extend(pieces)
        else:
            parts.append(chunk)
    # 去重保序，太短的碎片丢掉（「以及」后面常跟单字）
    out, seen = [], set()
    for p in parts:
        if len(p) < 2 or p in seen:
            continue
        seen.add(p)
        out.append(p)
    return out or [q]


def rewrite_queries(question: str) -> list[str]:
    """返回 1-3 条检索式：原句、去壳句、关键词串。"""
    raw = (question or "").strip()
    if not raw:
        return []
    cleaned = raw
    for w in _NOISE:
        cleaned = cleaned.replace(w, " ")
    cleaned = _PUNCT.sub(" ", cleaned).strip()
    variants = [raw]
    if cleaned and cleaned != raw:
        variants.append(cleaned)
    toks = [t for t in cleaned.split() if len(t) >= 2]
    if len(toks) >= 2:
        kw = " ".join(dict.fromkeys(toks))
        if kw not in variants:
            variants.append(kw)
    out, seen = [], set()
    for v in variants:
        v = v.strip()
        if len(v) >= 2 and v not in seen:
            seen.add(v)
            out.append(v)
    return out[:3]


def needs_multihop(question: str) -> bool:
    """有多个子问题（并列/分号/对比）才值得多跳；单句检索一次就够。"""
    subs = split_sub_questions(question)
    if len(subs) >= 2:
        return True
    return bool(re.search(r"对比|比较|分别|各自", question or ""))


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "").lower()


def hit_text(hit: Hit) -> str:
    return _norm(f"{hit.title}\n{hit.text}")


def coverage(terms: set[str], hits: list[Hit]) -> float:
    """查询词项在召回材料里的覆盖率（0..1）。"""
    if not terms:
        return 0.0
    body = "\n".join(hit_text(h) for h in hits)
    return sum(1 for t in terms if t in body) / len(terms)


def agentic_retrieve(question: str, *, top_k: int = 8, max_hops: int = 3,
                     min_coverage: float = 0.45, retrieve_fn=None) -> AgenticResult:
    """改写 + 多跳检索。`retrieve_fn(query, top_k=...) -> list[Hit]` 可注入。"""
    fn = retrieve_fn or retrieve
    subs = split_sub_questions(question)
    base_queries = rewrite_queries(question)

    lists: list[list[Hit]] = []
    queries: list[str] = []
    per_query: list[dict] = []

    def _run(q: str) -> list[Hit]:
        hits = fn(q, top_k=top_k) or []
        queries.append(q)
        lists.append(hits)
        per_query.append({"query": q, "hits": len(hits)})
        return hits

    primary = _run(base_queries[0]) if base_queries else []
    merged = _rrf(lists)[:top_k] if lists else []

    # 第二轮：用去壳句补一次（原句常带客套话，召回被稀释）
    if len(base_queries) > 1:
        extra = _run(base_queries[1])
        if extra:
            merged = _rrf(lists)[:top_k]

    # 多跳：逐个检查子问题覆盖，未覆盖的单独检索，直到检索轮次用完
    pending = [s for s in subs if s != base_queries[0]]
    while pending and len(queries) < max_hops:
        sub = pending.pop(0)
        if coverage(query_terms(sub), merged) >= min_coverage:
            continue
        _run(sub)
        merged = _rrf(lists)[:top_k]

    # 充分性：所有子问题的词项覆盖取平均；没有任何命中直接判不足
    hops = len(queries)
    if not merged:
        return AgenticResult(question, [], queries, subs, hops, 0.0, False,
                             "no_hits", {"per_query": per_query})
    per_sub = [coverage(query_terms(s), merged) for s in subs] or [0.0]
    cov = sum(per_sub) / len(per_sub)
    all_terms = set().union(*(query_terms(s) for s in subs)) if subs else set()
    sufficient = cov >= min_coverage
    reason = "" if sufficient else f"coverage {cov:.2f} < {min_coverage}"
    return AgenticResult(
        question, merged, queries, subs, hops, round(cov, 3), sufficient, reason,
        {"per_sub": [round(x, 3) for x in per_sub], "terms": len(all_terms),
         "per_query": per_query, "primary_hits": len(primary)},
    )
