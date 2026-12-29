"""规划器：把问题变成「调哪些工具、带什么参数」，并支持基于观察结果的反思重规划。

两种实现：

* `RulePlanner`：复用 router 的规则，离线、可单测、零成本，是默认与兜底；
  支持从多轮 `history` 与 `memory_block` 做 6 位 ETF 代码指代消解，
  以及在观察到「重仓股列表」或「证据不足」时生成受控的补查调用；
* `LLMPlanner`：让 DeepSeek 输出 JSON 计划，结合多轮历史与长期记忆处理开放问题
  （多口径、跨表 SQL）；同时支持 ReAct `replan()` —— 工具失败（如 SQL 报错）自修复、
  多跳观察追查。模型不可用、JSON 非法、参数越界时**自动回落到规则**，
  错误不向上抛 —— 规划失败不应该让整个请求失败。

`planner=auto` 时有 key 用 LLM，没 key 用规则。
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.agent import llm
from app.agent.router import Route, ToolCall, extract_code, route
from app.agent.tools import TOOLS, describe_tools
from app.config import settings

ALLOWED_INTENTS = ("direct", "clarify", "search", "numeric", "report", "mixed", "refusal")
_NEWS_HINT = re.compile(r"新闻|消息|公告|基本面|逻辑|原因|影响|催化|动态|近期|最近|怎么看|如何看")


class _PlanCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    args: dict = Field(default_factory=dict)


class _PlanJSON(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: str = "search"
    calls: list[_PlanCall] = Field(default_factory=list)
    answer: str = ""
    reason: str = ""


class _ReplanJSON(BaseModel):
    model_config = ConfigDict(extra="forbid")
    need_more: bool = False
    calls: list[_PlanCall] = Field(default_factory=list)
    reason: str = ""


@dataclass
class Plan:
    intent: str
    calls: list[ToolCall] = field(default_factory=list)
    answer: str = ""
    reason: str = ""
    signals: list[str] = field(default_factory=list)
    planner: str = "rule"
    usage: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"intent": self.intent, "reason": self.reason, "planner": self.planner,
                "answer": self.answer, "signals": self.signals,
                "calls": [{"name": c.name, "args": c.args} for c in self.calls]}


def _call_key(name: str, args: dict) -> str:
    raw = json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(f"tool|{name}|{raw}".encode()).hexdigest()


def _resolve_code_from_context(history: list[dict] | None = None,
                               memory_block: str = "") -> str:
    """多轮指代消解：按最近对话倒序查找 6 位基金代码，再回退到长期记忆。"""
    for m in reversed(history or []):
        code = extract_code(m.get("content") or "")
        if code:
            return code
    if memory_block:
        code = extract_code(memory_block)
        if code:
            return code
    return ""


def _top_holding_names(observations: list[dict], limit: int = 2) -> list[str]:
    """从 etf_holding 查询结果里提取前 N 大重仓股名称，供多跳观察追查。"""
    names: list[str] = []
    for ob in observations:
        if not ob.get("ok") or ob.get("tool") != "query_duckdb":
            continue
        data = ob.get("data") or {}
        cols = [str(c).lower() for c in (data.get("columns") or [])]
        if "stock_name" not in cols:
            continue
        idx = cols.index("stock_name")
        for row in (data.get("rows") or []):
            if idx < len(row) and row[idx]:
                name = str(row[idx]).strip()
                if name and name not in names:
                    names.append(name)
                    if len(names) >= limit:
                        return names
    return names


def _compact_observations(observations: list[dict]) -> str:
    lines: list[str] = []
    for i, ob in enumerate(observations, 1):
        tool = ob.get("tool", "tool")
        args = ob.get("args") or {}
        if not ob.get("ok", True):
            lines.append(
                f"[{i}] {tool} 失败 | args={json.dumps(args, ensure_ascii=False)[:300]} "
                f"| error={str(ob.get('error') or '')[:300]}"
            )
            continue
        data = ob.get("data")
        summary = json.dumps(data, ensure_ascii=False, default=str)[:500]
        lines.append(f"[{i}] {tool} 成功 | summary={summary}")
    return "\n".join(lines)


class RulePlanner:
    name = "rule"

    def plan(self, question: str, history: list[dict] | None = None,
             memory_block: str = "") -> Plan:
        r: Route = route(question)
        # 多轮指代消解：缺代码但历史对话或长期记忆里有明确 ETF 代码时自动补全
        if r.intent == "clarify" and r.reason in ("数值问题缺代码", "报告缺基金代码"):
            code = _resolve_code_from_context(history, memory_block)
            if code:
                r2 = route(f"{code} {question}")
                if r2.intent != "clarify":
                    sigs = list(r2.signals) + [f"coref:{code}"]
                    return Plan(r2.intent, r2.calls, r2.answer,
                                f"{r2.reason}（多轮指代补全 {code}）", sigs, self.name)
        return Plan(r.intent, r.calls, r.answer, r.reason, r.signals, self.name)

    def replan(self, question: str, observations: list[dict], *,
               history: list[dict] | None = None, memory_block: str = "",
               executed_keys: set[str] | None = None,
               remaining_turns: int = 1) -> tuple[list[ToolCall], str, dict]:
        """确定性反思重规划：处理多跳重仓追查与低覆盖补检索，绝不重复调用。"""
        if remaining_turns <= 0 or not observations:
            return [], "", {}
        seen = set(executed_keys or ())
        extra: list[ToolCall] = []
        reason = ""

        # 1. 多跳观察：刚查出 ETF 重仓股，且用户问题涉及新闻/逻辑/原因 → 追查前两大重仓股动态
        if _NEWS_HINT.search(question or ""):
            top_stocks = _top_holding_names(observations, limit=2)
            if top_stocks:
                q_follow = f"{' '.join(top_stocks)} 最新动态 财报 公告"
                call = ToolCall("search_docs", {"query": q_follow, "top_k": 6})
                if _call_key(call.name, call.args) not in seen:
                    extra.append(call)
                    reason = f"基于持仓观察追查重仓股（{'、'.join(top_stocks)}）相关新闻"

        # 2. 检索不足且未查过数值：若问题含代码，补一条行情快照兜底
        if not extra:
            weak_search = any(
                ob.get("tool") == "search_docs" and ob.get("ok")
                and (ob.get("data") or {}).get("sufficient") is False
                for ob in observations
            )
            has_sql = any(ob.get("tool") == "query_duckdb" for ob in observations)
            if weak_search and not has_sql:
                code = extract_code(question) or _resolve_code_from_context(history, memory_block)
                if code:
                    from app.agent.router import _sql_snapshot
                    call = ToolCall("query_duckdb", {
                        "sql": _sql_snapshot(code), "limit": 5,
                        "purpose": f"{code} 最新快照（检索不足补查）",
                    })
                    if _call_key(call.name, call.args) not in seen:
                        extra.append(call)
                        reason = f"文本证据不足，补充查询 {code} 最新行情快照"

        return extra[:remaining_turns], reason, {}


_PLANNER_PROMPT = """你是 ETF 投研 Agent 的规划器。根据用户问题（以及对话历史、长期记忆），决定调用哪些工具。

可用工具（JSON Schema）：
{tools}

只输出一个 JSON 对象，不要 Markdown：
{{"intent": "direct|clarify|search|numeric|report|mixed|refusal",
  "calls": [{{"name": "工具名", "args": {{...}}}}],
  "answer": "仅 direct/clarify/refusal 时填给用户的回复",
  "reason": "一句话说明"}}

规则：
1. 只有需要本地语料证据时才用 search_docs；闲聊/能力询问用 direct。
2. 数值问题必须带 6 位基金代码；若当前问题省略代码但历史或记忆中有明确标的，可自动补全；仍缺代码用 clarify 追问，不能猜。
3. query_duckdb 只能写单条 SELECT，只用表 etf_daily/etf_holding/etf_snapshot/
   etf_adjust_event/macro_point，必须带明确的时间区间或 LIMIT。
4. 写研报用 generate_report，不要用 query_duckdb 拼报告。
5. 代下单、保证收益、预测短期涨跌、内幕信息、隐私查询用 refusal。
6. 最多 3 个工具调用；不需要工具时 calls 为空。
"""

_REPLAN_PROMPT = """你是 ETF 投研 Agent 的反思重规划器（ReAct Reflector）。
根据用户问题和已完成工具的观察结果，判断是否需要**补充 1~2 个只读工具调用**来修复失败或完成多跳推理。

可用只读工具（JSON Schema）：
{tools}

只输出一个 JSON 对象，不要 Markdown：
{{"need_more": true|false,
  "calls": [{{"name": "工具名", "args": {{...}}}}],
  "reason": "一句话说明为什么补查或为何停止"}}

规则：
1. 已有足够证据回答时必须返回 {{"need_more": false, "calls": [], "reason": "证据已充足"}}。
2. 若 query_duckdb 报错，可修正 SQL 语法/列名后重试一次（仍只能单条 SELECT 且仅限白名单表）。
3. 若刚查到重仓股/关键实体且问题需要原因/新闻佐证，可针对实体追加 search_docs。
4. 禁止重复调用相同参数的工具，禁止调用写操作工具（如 generate_report）。
5. 最多输出 {remaining} 个工具调用。
"""


class LLMPlanner:
    name = "llm"

    def __init__(self, fallback: RulePlanner | None = None) -> None:
        self.fallback = fallback or RulePlanner()

    def plan(self, question: str, history: list[dict] | None = None,
             memory_block: str = "") -> Plan:
        try:
            sys_prompt = _PLANNER_PROMPT.format(
                tools=json.dumps(describe_tools(), ensure_ascii=False))
            if memory_block:
                sys_prompt += f"\n\n<已确认的记忆>\n{memory_block}\n</已确认的记忆>"
            msgs = [{"role": "system", "content": sys_prompt}]
            for m in (history or [])[-4:]:
                role = m.get("role")
                content = (m.get("content") or "").strip()[:300]
                if role in ("user", "assistant") and content:
                    msgs.append({"role": role, "content": content})
            msgs.append({"role": "user", "content": question})

            raw, usage = llm.chat_full(
                msgs, temperature=0.0, max_tokens=700,
                response_format={"type": "json_object"}, task="planner")
            parsed = _PlanJSON.model_validate(_loads(raw))
            plan = self._validate(parsed)
            plan.usage = usage
            plan.planner = self.name
            return plan
        except (llm.LLMError, ValidationError, ValueError, KeyError, json.JSONDecodeError):
            return self.fallback.plan(question, history=history, memory_block=memory_block)

    def replan(self, question: str, observations: list[dict], *,
               history: list[dict] | None = None, memory_block: str = "",
               executed_keys: set[str] | None = None,
               remaining_turns: int = 1) -> tuple[list[ToolCall], str, dict]:
        """仅在工具失败、证据不足或持仓多跳场景触发 LLM 反思，避免正常查询多花一次 LLM 调用。"""
        if remaining_turns <= 0 or not observations:
            return [], "", {}
        has_failure = any(not ob.get("ok", True) for ob in observations)
        weak_search = any(
            ob.get("tool") == "search_docs" and ob.get("ok")
            and (ob.get("data") or {}).get("sufficient") is False
            for ob in observations
        )
        has_holdings_news = bool(_NEWS_HINT.search(question or "") and _top_holding_names(observations, 1))
        if not (has_failure or weak_search or has_holdings_news):
            return [], "", {}

        readonly_tools = [t for t in describe_tools()
                          if not TOOLS[t["name"]].mutating]
        seen = set(executed_keys or ())
        try:
            sys_prompt = _REPLAN_PROMPT.format(
                tools=json.dumps(readonly_tools, ensure_ascii=False),
                remaining=min(remaining_turns, 2),
            )
            if memory_block:
                sys_prompt += f"\n\n<已确认的记忆>\n{memory_block}\n</已确认的记忆>"
            user_prompt = (
                f"用户问题：{question}\n\n"
                f"已完成工具观察：\n{_compact_observations(observations)}"
            )
            raw, usage = llm.chat_full(
                [{"role": "system", "content": sys_prompt},
                 {"role": "user", "content": user_prompt}],
                temperature=0.0, max_tokens=500,
                response_format={"type": "json_object"}, task="planner")
            parsed = _ReplanJSON.model_validate(_loads(raw))
            if not parsed.need_more or not parsed.calls:
                return [], parsed.reason.strip(), usage
            calls: list[ToolCall] = []
            for c in parsed.calls[:min(remaining_turns, 2)]:
                spec = TOOLS.get(c.name)
                if not spec or spec.mutating:
                    continue
                spec.args_model.model_validate(c.args)
                if _call_key(c.name, c.args) in seen:
                    continue
                calls.append(ToolCall(c.name, c.args))
            return calls, parsed.reason.strip(), usage
        except (llm.LLMError, ValidationError, ValueError, KeyError, json.JSONDecodeError):
            return self.fallback.replan(
                question, observations, history=history, memory_block=memory_block,
                executed_keys=executed_keys, remaining_turns=remaining_turns)

    def _validate(self, p: _PlanJSON) -> Plan:
        if p.intent not in ALLOWED_INTENTS:
            raise ValueError(f"非法 intent：{p.intent}")
        calls: list[ToolCall] = []
        for c in p.calls[:3]:
            spec = TOOLS.get(c.name)
            if not spec:                          # 模型编了不存在的工具
                raise ValueError(f"未知工具：{c.name}")
            spec.args_model.model_validate(c.args)   # 类型/范围/多余字段校验
            calls.append(ToolCall(c.name, c.args))
        if p.intent in ("numeric", "mixed", "report") and not calls:
            raise ValueError(f"{p.intent} 必须带工具调用")
        if p.intent in ("direct", "clarify", "refusal") and not p.answer.strip():
            raise ValueError(f"{p.intent} 必须给出固定回复")
        return Plan(p.intent, calls, p.answer.strip(), p.reason, planner=self.name)


def _loads(raw: str) -> dict:
    """模型偶尔会包 ```json ``` 或前后带解释，取第一个 { 到最后一个 }。"""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text)
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        raise ValueError("响应里没有 JSON 对象")
    return json.loads(text[i:j + 1])


@lru_cache(maxsize=4)
def get_planner(name: str = "") -> RulePlanner | LLMPlanner:
    mode = (name or settings.agent_planner or "rule").strip().lower()
    if mode == "llm":
        return LLMPlanner()
    if mode == "auto":
        return LLMPlanner() if settings.text_key else RulePlanner()
    return RulePlanner()
