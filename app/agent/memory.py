"""Agent Memory 引擎：自动抽取、冲突巩固、语义混合召回与长会话压缩。

补齐 Week 2 基础 KV 记忆的闭环：
1. Write Path：`extract_memories`（规则零成本兜底 + LLM 结构化抽取）→ `consolidate_turn`
   复用 `meta.add_memory` 的去重提置信度 / 异值落 `conflicted` 语义；
2. Read Path：`recall` 基于当前问题做「向量余弦 + 词项覆盖 + 置信度」混合排序，
   避免把全部记忆无脑塞进 system prompt；
3. Working/Episodic Memory：`compact_session` 激活 `session_context` 表，
   超过阈值时将旧对话增量压缩为会话摘要，供上下文组装与规划器使用。
"""
from __future__ import annotations

import json
import re
from typing import Any

import numpy as np

from app.agent import llm
from app.agent.router import extract_codes
from app.config import settings
from app.ingest import meta
from app.rag.embedder import embed_texts
from app.rag.rerank import query_terms

# ── 规则抽取模式（离线、零成本、可单测、LLM 失败兜底）────────────────────
_RISK_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(保守型|偏保守|低风险|稳健为主|不能接受大回撤|怕亏)"), "保守型（注重回撤控制）"),
    (re.compile(r"(稳健型|均衡型|中等风险|攻守兼备)"), "稳健均衡型"),
    (re.compile(r"(进取型|激进型|高风险|能承受大波动|追求高弹性)"), "进取型（可承受较高波动）"),
]

_HORIZON_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(长期定投|长线|长期持有|拿3年|拿三年|底仓)"), "长期持有/定投"),
    (re.compile(r"(波段|中线|中短期|几个月)"), "中短期波段"),
    (re.compile(r"(短线|日内|做T|超短)"), "短线交易"),
]

_STYLE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(尽量简洁|简短点|别太长|直接给结论|少废话)"), "先给结论、保持简洁"),
    (re.compile(r"(用表格|列个表|表格对比|结构化输出)"), "偏好表格与结构化呈现"),
    (re.compile(r"(多列风险|重点看风险|风险提示详细)"), "重点突出风险点与回撤"),
]

_CALIBER_RX = re.compile(
    r"(?:我(?:习惯|喜欢|偏好|更关注|主要看)|口径(?:按|用))[^，。！？\n]{0,20}"
    r"(复权收益|最大回撤|年化波动|夏普|成交额|折溢价|前十大持仓)"
)

_WATCH_PREFIX = re.compile(
    r"(?:我?(?:一直|长期|重点|最近在|主要)?(?:关注|持有|买了|跟踪|盯着|重仓)|自选(?:有|里有))"
)

_SECTOR_RX = re.compile(
    r"(?:我?(?:一直|长期|重点|主要)?(?:关注|看好|跟踪|研究))[^，。！？\n]{0,8}"
    r"(光模块|算力|半导体|芯片|红利|高股息|医药|消费|新能源|黄金|纳指|恒生科技|AI|人工智能|机器人)"
)

_EXTRACT_PROMPT = """你是投研助手的记忆抽取器。从用户本轮发言中提取**值得长期记住的用户偏好或稳定事实**。
只输出一个 JSON 对象，不要 Markdown：
{"items": [{"key": "简短中文键名(<=16字)", "value": "具体偏好或事实(<=80字)", "kind": "preference|fact|project", "confidence": 0.8}]}

规则：
1. 只提取明确表达的长期偏好、关注标的/行业、风险承受度、分析口径或输出风格。
2. 临时性查询问题（例如“515880 今天涨了多少”）不要提取，直接返回 {"items": []}。
3. confidence 范围 0.0~1.0，不确定的不要输出；最多 3 条。
"""


def _extract_by_rule(question: str) -> list[dict[str, Any]]:
    q = (question or "").strip()
    if not q:
        return []
    out: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _add(key: str, value: str, kind: str = "preference", confidence: float = 0.78) -> None:
        if key in seen_keys or not value:
            return
        seen_keys.add(key)
        out.append({"key": key, "value": value, "kind": kind, "confidence": confidence})

    for rx, val in _RISK_PATTERNS:
        if rx.search(q):
            _add("风险偏好", val, "preference", 0.85)
            break

    for rx, val in _HORIZON_PATTERNS:
        if rx.search(q):
            _add("投资期限", val, "preference", 0.80)
            break

    for rx, val in _STYLE_PATTERNS:
        if rx.search(q):
            _add("回答风格", val, "preference", 0.80)
            break

    m_cal = _CALIBER_RX.search(q)
    if m_cal:
        _add("常用分析口径", m_cal.group(1), "preference", 0.80)

    if _WATCH_PREFIX.search(q):
        codes = extract_codes(q, limit=3)
        if codes:
            _add("关注标的", "、".join(codes), "fact", 0.82)

    m_sec = _SECTOR_RX.search(q)
    if m_sec:
        _add("关注主题", m_sec.group(1), "fact", 0.78)

    return out


def _loads_json(raw: str) -> dict:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text)
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        return {}
    return json.loads(text[i:j + 1])


def _extract_by_llm(question: str, answer: str = "") -> list[dict[str, Any]]:
    user_msg = f"用户发言：{question.strip()}"
    if answer:
        user_msg += f"\n助手回复摘要：{answer.strip()[:300]}"
    raw, _ = llm.chat_full(
        [{"role": "system", "content": _EXTRACT_PROMPT},
         {"role": "user", "content": user_msg}],
        temperature=0.0, max_tokens=400,
        response_format={"type": "json_object"}, task="json")
    data = _loads_json(raw)
    items = data.get("items") if isinstance(data, dict) else []
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    for it in items[:3]:
        if not isinstance(it, dict):
            continue
        key = str(it.get("key") or "").strip()[:64]
        val = str(it.get("value") or "").strip()[:300]
        kind = str(it.get("kind") or "preference").strip()
        if kind not in ("preference", "fact", "project"):
            kind = "preference"
        try:
            conf = float(it.get("confidence", 0.7))
        except (TypeError, ValueError):
            conf = 0.7
        if key and val and conf >= 0.6:
            out.append({"key": key, "value": val, "kind": kind,
                        "confidence": min(max(conf, 0.0), 1.0)})
    return out


def extract_memories(question: str, answer: str = "", *,
                     mode: str | None = None) -> list[dict[str, Any]]:
    """从单轮交互提取长期记忆。mode: rule | llm | auto（默认读配置）。"""
    m = (mode or settings.memory_extract_mode or "auto").strip().lower()
    rule_items = _extract_by_rule(question)
    if m == "rule":
        return rule_items
    can_llm = bool(settings.text_key) or (settings.llm_mode == "local")
    if m == "auto" and not can_llm:
        return rule_items
    if m in ("llm", "auto"):
        try:
            llm_items = _extract_by_llm(question, answer)
            # 合并：LLM 优先，规则补漏
            seen = {it["key"] for it in llm_items}
            return llm_items + [it for it in rule_items if it["key"] not in seen]
        except Exception:
            return rule_items
    return rule_items


def consolidate_turn(session_id: str, question: str, answer: str = "", *,
                     mode: str | None = None, scope: str = "session") -> list[dict[str, Any]]:
    """抽取并持久化记忆，自动触发去重提置信度或冲突标记（conflicted）。"""
    if not session_id or not (question or "").strip():
        return []
    items = extract_memories(question, answer, mode=mode)
    saved: list[dict[str, Any]] = []
    for it in items:
        try:
            res = meta.add_memory(
                scope, session_id if scope != "project" else "",
                it["key"], it["value"],
                kind=it.get("kind", "preference"),
                source="auto",
                confidence=float(it.get("confidence", 0.75)),
            )
            saved.append({**res, "value": it["value"], "kind": it.get("kind", "preference")})
        except Exception:
            continue
    return saved


# ── Read Path：按当前 query 做语义 + 词项 + 置信度混合召回 ────────────────
def _lexical_score(query: str, text: str) -> float:
    q_terms = query_terms(query)
    if not q_terms or not text:
        return 0.0
    norm_text = re.sub(r"\s+", "", text).lower()
    hit = sum(1 for t in q_terms if t in norm_text)
    return hit / len(q_terms)


def recall(session_id: str, query: str = "", *, limit: int = 8) -> list[dict[str, Any]]:
    """召回与当前问题最相关的 session + project active 记忆。

    * query 为空：按更新时间倒序返回（向后兼容旧 _memory_block 行为）；
    * query 非空：用 embedder 余弦相似度 + 词项覆盖率 + 置信度先验混合重排。
    """
    try:
        sess_rows = meta.list_memories("session", session_id, limit=30) if session_id else []
        proj_rows = meta.list_memories("project", "", limit=20)
    except Exception:
        return []

    # 同 key 以 session 优先于 project
    merged: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for r in (*sess_rows, *proj_rows):
        k = (r.get("key") or "").strip()
        if not k or k in seen_keys:
            continue
        seen_keys.add(k)
        merged.append(dict(r))

    if not merged:
        return []
    q = (query or "").strip()
    if not q:
        return merged[:limit]

    texts = [f"{r['key']}：{r['value']}" for r in merged]
    vec_scores = np.zeros(len(merged), dtype=np.float32)
    try:
        vecs = embed_texts([q, *texts])
        if vecs.shape[0] == len(merged) + 1:
            q_vec = vecs[0]
            m_vecs = vecs[1:]
            # L2 已归一化，点积即余弦相似度，裁剪到 [0, 1]
            vec_scores = np.clip(m_vecs @ q_vec, 0.0, 1.0)
    except Exception:
        pass

    scored: list[tuple[float, dict[str, Any]]] = []
    for idx, (r, txt) in enumerate(zip(merged, texts)):
        lex = _lexical_score(q, txt)
        sem = float(vec_scores[idx])
        conf = float(r.get("confidence") or 0.7)
        # session 级记忆略微加权，贴合当前会话语境
        scope_boost = 0.05 if r.get("scope") == "session" else 0.0
        score = round(0.50 * sem + 0.30 * lex + 0.15 * conf + scope_boost, 4)
        item = dict(r)
        item["relevance"] = score
        scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:limit]]


def format_block(session_id: str, query: str = "", *, limit: int = 8) -> str:
    """格式化召回的记忆，供 Planner 和 Context Assembler 注入。"""
    rows = recall(session_id, query, limit=limit)
    return "\n".join(f"- {r['key']}：{r['value']}" for r in rows)


# ── Working/Episodic Memory：长会话滚动摘要压缩 ──────────────────────────
def _rule_summarize(prev_summary: str, messages: list[dict[str, Any]],
                    max_chars: int = 800) -> str:
    """确定性摘要兜底：保留历史摘要 + 提取新轮次的用户核心问题与关键代码。"""
    lines: list[str] = []
    if prev_summary.strip():
        lines.append(prev_summary.strip())
    for m in messages:
        role = m.get("role")
        content = re.sub(r"\s+", " ", (m.get("content") or "")).strip()
        if not content:
            continue
        if role == "user":
            lines.append(f"用户曾问：{content[:120]}")
        elif role == "assistant":
            first_line = content.split("。")[0][:120]
            if first_line:
                lines.append(f"要点：{first_line}")
    joined = "\n".join(lines)
    return joined[-max_chars:] if len(joined) > max_chars else joined


def compact_session(session_id: str, *, keep_recent: int = 6,
                    threshold: int | None = None,
                    use_llm: bool = False) -> dict[str, Any] | None:
    """超过阈值时把旧消息增量压缩到 `session_context.summary`，保留最近 keep_recent 条原文。"""
    if not session_id:
        return None
    limit_n = int(threshold or settings.memory_compact_threshold)
    try:
        ctx = meta.get_session_context(session_id)
        last_id = int(ctx["last_compacted_message_id"]) if ctx else 0
        prev_summary = (ctx.get("summary") or "") if ctx else ""
        msgs = meta.list_messages_after(session_id, after_id=last_id, limit=200)
    except Exception:
        return None

    if len(msgs) <= limit_n or len(msgs) <= keep_recent:
        return None

    to_compact = msgs[:-keep_recent]
    new_last_id = int(to_compact[-1]["id"])
    summary = ""
    if use_llm and (settings.text_key or settings.llm_mode == "local"):
        try:
            transcript = "\n".join(
                f"{m['role']}: {(m.get('content') or '')[:240]}" for m in to_compact)
            prompt = (
                "请将以下投研对话增量压缩为不超过 300 字的中文摘要，保留已讨论的 ETF 代码、"
                "关键结论和用户意图，不要编造信息。\n\n"
                f"已有摘要：{prev_summary or '（无）'}\n\n新增对话：\n{transcript}"
            )
            summary, _ = llm.chat_full(
                [{"role": "system", "content": "你是对话摘要助手，只输出精炼摘要正文。"},
                 {"role": "user", "content": prompt}],
                temperature=0.1, max_tokens=450, task="answer")
            summary = summary.strip()[:800]
        except Exception:
            summary = ""
    if not summary:
        summary = _rule_summarize(prev_summary, to_compact)

    meta.upsert_session_context(session_id, summary, new_last_id, turns_kept=keep_recent)
    return {"session_id": session_id, "compacted": len(to_compact),
            "last_compacted_message_id": new_last_id, "summary": summary}


def session_summary(session_id: str) -> str:
    if not session_id:
        return ""
    try:
        ctx = meta.get_session_context(session_id)
        return (ctx.get("summary") or "").strip() if ctx else ""
    except Exception:
        return ""
