"""轻量重排：不引入 cross-encoder，用「词项覆盖 + 标题命中」修正 RRF 名次。

为什么先做启发式而不是模型重排：

* 生产查询 80% 是「主题 + 指标」这类短查询，字符级覆盖已经能区分相关度；
* 模型重排要么多一次 LLM 调用（成本/延迟），要么需要 GPU（部署重）；
* 这一层是可开关的：`USE_RERANK=true` 才启用，出错就原样返回，不阻塞检索。

打分为四项加权，全部归一化到 0..1：

* prior   —— 融合后的名次先验（保留向量/关键词两路的共识）
* cover   —— 查询 bigram 在正文中的覆盖率（中文按字 bigram，英文按词）
* phrase  —— 去停用词后的查询串是否原样出现在正文/标题
* title   —— 查询词与标题/小标题的重叠率
"""
from __future__ import annotations

import re

from app.schema import Hit

_CN = re.compile(r"[\u4e00-\u9fff]")
_WORD = re.compile(r"[a-z0-9][a-z0-9_.\-]*")
_STOP = ("最近", "有什么", "有哪些", "怎么样", "怎么", "如何", "为什么", "请问",
         "帮我", "一下", "相关", "情况", "消息", "新闻", "动态", "进展", "是什么")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text or "").lower()


def _terms(query: str) -> set[str]:
    """查询词项：中文取 bigram，英文/数字取词。两字词本身就是一个 bigram。"""
    q = (query or "").lower()
    for w in _STOP:
        q = q.replace(w, " ")
    out: set[str] = set()
    for word in _WORD.findall(q):
        if len(word) >= 2:
            out.add(word)
    cn_runs = re.findall(r"[\u4e00-\u9fff]{2,}", q)
    for run in cn_runs:
        if len(run) == 2:
            out.add(run)
        else:
            out.update(run[i:i + 2] for i in range(len(run) - 1))
    return out


def _coverage(terms: set[str], text: str) -> float:
    if not terms or not text:
        return 0.0
    hit = sum(1 for t in terms if t in text)
    return hit / len(terms)


def query_terms(query: str) -> set[str]:
    """对外暴露词项提取：agentic 的证据覆盖率判定复用同一套分词。"""
    return _terms(query)


def rerank(query: str, hits: list[Hit], top_k: int | None = None) -> list[Hit]:
    if not hits:
        return hits
    terms = _terms(query)
    q_norm = _normalize(query)
    for w in _STOP:
        q_norm = q_norm.replace(w, "")
    n = len(hits)
    scored: list[tuple[float, Hit]] = []
    for i, h in enumerate(hits):
        text = _normalize(h.text)
        title = _normalize(f"{h.title} {h.meta.get('heading', '')}")
        prior = 1.0 - i / max(n, 1)
        cover = _coverage(terms, text)
        phrase = 1.0 if (q_norm and (q_norm in text or q_norm in title)) else 0.0
        title_cov = _coverage(terms, title) if terms else 0.0
        score = 0.50 * prior + 0.27 * cover + 0.13 * phrase + 0.10 * title_cov
        scored.append((score, h))
    scored.sort(key=lambda x: x[0], reverse=True)
    out = [h for _, h in scored]
    return out[:top_k] if top_k else out
