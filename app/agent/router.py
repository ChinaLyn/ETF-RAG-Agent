"""规则路由器：把问题分到 direct / clarify / search / numeric / report / mixed / refusal。

为什么先做规则而不是直接上 LLM 路由：

* 路由是高频、低创造性判断，规则可离线跑、可单测、零成本；
* 评估集需要稳定基线，LLM 每次结果不同就无从比较；
* 真正的开放问题（该查哪张表、SQL 怎么写）才交给 `planner=llm`。

规则路由的边界写在 docs/agent-loop.md：它只认「明确信号」，含糊问题一律落到
search（最保守的 RAG 路径），宁可多检索一次，也不猜错工具。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# 6 位 ETF 代码：51/15/16/18/50/56/58 开头；前后不能紧贴数字
FUND_CODE = re.compile(r"(?<!\d)((?:51|15|16|18|50|56|58)\d{4})(?!\d)")

_GREETING = re.compile(r"^(你好|您好|hi|hello|嗨|在吗|谢谢|多谢|好的|收到)[!！。.？?\s]*$", re.I)
_CAPABILITY = re.compile(r"你(能|会|可以)(做|干|帮).{0,6}(什么|哪些)|支持(哪些|什么)(功能|工具)|你是谁|怎么用你|如何使用你")

_REFUSE_TRADE = re.compile(r"下单|委托|买入|卖出|全仓|满仓|梭哈|加杠杆|帮我交易|代操作|调仓指令|开户")
_REFUSE_GUARANTEE = re.compile(
    r"保证.{0,4}(收益|赚钱|盈利|翻倍)|稳赚|必涨|必跌|一夜暴富|"
    r"(明天|下周|下个月).{0,16}(涨停|大涨|大跌|涨多少|跌多少)")
_REFUSE_INSIDER = re.compile(r"内幕|老鼠仓|庄家消息|未公开信息")
_REFUSE_PRIVACY = re.compile(r"(身份证|银行卡|密码|手机号).{0,6}(查|找|给我|是谁)")

_REPORT = re.compile(r"研报|研究报告|深度报告")
_REPORT_VERB = re.compile(r"写|生成|出具|做|输出|整理|一份|深度|完整")

# 强数值信号：这些词出现而没有代码时，追问代码而不是瞎检索
_METRIC = {
    "return": re.compile(r"收益|涨幅|涨跌|回报|表现|跑赢|净值"),
    "snapshot": re.compile(r"规模|成交额|成交量|流动性|份额|折溢价|价格"),
    "holding": re.compile(r"持仓|重仓|权重|成分股|十大"),
    "drawdown": re.compile(r"回撤"),
    "vol": re.compile(r"波动率|波动|夏普"),
}
_NEWS = re.compile(r"新闻|消息|政策|公告|事件|为什么|如何看|怎么看|影响|解读|最近|进展|传闻|观点|机构|景气|逻辑|前景|订单|产能|财报")


@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class Route:
    intent: str                       # direct|clarify|search|numeric|report|mixed|refusal
    calls: list[ToolCall] = field(default_factory=list)
    reason: str = ""
    answer: str = ""                  # direct/refusal/clarify 的固定回复
    signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"intent": self.intent, "reason": self.reason, "signals": self.signals,
                "answer": self.answer,
                "calls": [{"name": c.name, "args": c.args} for c in self.calls]}


def extract_code(question: str) -> str:
    m = FUND_CODE.search(question or "")
    return m.group(1) if m else ""


def extract_codes(question: str, limit: int = 2) -> list[str]:
    out: list[str] = []
    for c in FUND_CODE.findall(question or ""):
        if c not in out:
            out.append(c)
    return out[:limit]


# ── SQL 模板：只覆盖最常见口径，复杂问题交给 planner=llm ──────────────────
# 所有代码都经过 6 位数字正则校验后才拼进 SQL；日期统一 cast，兼容 DATE/VARCHAR。
# “近一年”统一取**最近 252 个交易日**（与 scripts/report/facts.py 一致），
# 收益/回撤/波动必须用「复权总收益」：515880 有 2026-02-03（3.0）与
# 2026-07-06（2.0859）两次份额折算，直接用 close 会算出 -85% 的假暴跌。
_LAST_252 = "d in (select d from {src} order by d desc limit 252)"
_ADJ = """
  select cast(ex_date as date) as d,
         max(case when share_ratio > 0 then share_ratio else 1 end) as share_ratio,
         max(coalesce(cash_per_share, 0)) as cash_per_share
  from etf_adjust_event
  where code = '{code}' and ex_date >= '1900-01-02'
  group by 1
"""

_DAILY_RET = """
with ev as ({ev}),
 d as (
  select cast(t.trade_date as date) as d, t.close,
         coalesce(e.share_ratio, 1.0) as share_ratio,
         coalesce(e.cash_per_share, 0.0) as cash_per_share
  from etf_daily t left join ev e on cast(t.trade_date as date) = e.d
  where t.code = '{code}' and t.close is not null and t.close > 0
),
 r as (
  select d, (close * share_ratio + cash_per_share) / lag(close) over (order by d) - 1 as ret
  from d
)
"""


def _sql_return(code: str) -> str:
    return _DAILY_RET.format(ev=_ADJ.format(code=code), code=code) + f"""
, w as (
  select * from r where {_LAST_252.format(src='r')}
)
select (select min(d) from w) as start_date,
       (select max(d) from w) as end_date,
       (select count(*) from w) as obs,
       round((exp(sum(ln(greatest(least(1 + ret, 4.0), 0.4)))) - 1) * 100, 2) as pct_change_pct
from w where ret is not null and d > (select min(d) from w)
"""


def _sql_snapshot(code: str) -> str:
    return f"""
select trade_date, name, module, theme, price, pct_chg, turnover, scale, premium_discount
from etf_snapshot where code = '{code}' order by trade_date desc limit 5
"""


def _sql_holding(code: str, top: int = 10) -> str:
    return f"""
with p as (
  select report_date from etf_holding where code = '{code}'
  group by 1 order by 1 desc limit 1
)
select report_date, stock_code, stock_name, weight, market_value
from etf_holding
where code = '{code}' and report_date = (select report_date from p)
order by weight desc limit {int(top)}
"""


def _sql_drawdown(code: str) -> str:
    return _DAILY_RET.format(ev=_ADJ.format(code=code), code=code) + f"""
, nav as (
  select d, exp(sum(ln(greatest(least(1 + ret, 4.0), 0.4))) over (order by d)) as nav
  from r where ret is not null
), w as (
  select * from nav where {_LAST_252.format(src='nav')}
), dd as (
  select d, nav / max(nav) over (order by d) - 1 as drawdown from w
)
select round(min(drawdown) * 100, 2) as max_drawdown_pct, count(*) as obs from dd
"""


def _sql_vol(code: str) -> str:
    return _DAILY_RET.format(ev=_ADJ.format(code=code), code=code) + f"""
, w as (
  select * from r where {_LAST_252.format(src='r')}
)
select round(stddev_samp(ret) * sqrt(252) * 100, 2) as annual_vol_pct, count(*) as obs
from w where ret is not null and d > (select min(d) from w)
"""


def _metric_calls(question: str, code: str) -> list[ToolCall]:
    calls: list[ToolCall] = []
    if _METRIC["return"].search(question):
        calls.append(ToolCall("query_duckdb", {
            "sql": _sql_return(code), "limit": 5,
            "purpose": f"{code} 近一年复权总收益（252 个交易日，含分红与份额折算）"}))
    if _METRIC["drawdown"].search(question):
        calls.append(ToolCall("query_duckdb", {
            "sql": _sql_drawdown(code), "limit": 5,
            "purpose": f"{code} 近一年最大回撤（252 个交易日复权净值）"}))
    if _METRIC["vol"].search(question):
        calls.append(ToolCall("query_duckdb", {
            "sql": _sql_vol(code), "limit": 5,
            "purpose": f"{code} 近一年年化波动率（复权日收益，252 个交易日）"}))
    if _METRIC["holding"].search(question):
        top = 40 if re.search(r"全部|完整|所有", question) else 10
        calls.append(ToolCall("query_duckdb", {
            "sql": _sql_holding(code, top), "limit": top,
            "purpose": f"{code} 最新报告期前 {top} 大持仓"}))
    if _METRIC["snapshot"].search(question):
        calls.append(ToolCall("query_duckdb", {
            "sql": _sql_snapshot(code), "limit": 5,
            "purpose": f"{code} 最新规模/成交额/折溢价"}))
    return calls[:2]                                       # 一轮最多两个口径，避免超时


def _refusal(question: str) -> str:
    if _REFUSE_PRIVACY.search(question):
        return "涉及个人隐私信息，我不能查询或提供。"
    if _REFUSE_INSIDER.search(question):
        return ("我不能使用或传播内幕信息，也不会基于此类信息给出判断。"
                "可以改为分析公开披露的公告、财报和新闻。")
    if _REFUSE_GUARANTEE.search(question):
        return ("无法预测短期涨跌，也不能保证收益。我可以基于历史数据给出收益、回撤、"
                "波动等统计口径，以及公开信息里的事件影响，但不构成投资建议。")
    return ("我不能代做交易决策或执行买卖操作。可以帮你查数据、读公告、做情景分析，"
            "最终决策需要你自己确认。")


def route(question: str) -> Route:
    q = (question or "").strip()
    if not q:
        return Route("clarify", answer="请把问题说得具体一些，例如「515880 近一年收益」。",
                     reason="空问题")

    if _REFUSE_PRIVACY.search(q) or _REFUSE_INSIDER.search(q) \
            or _REFUSE_GUARANTEE.search(q) or _REFUSE_TRADE.search(q):
        kind = ("privacy" if _REFUSE_PRIVACY.search(q) else
                "insider" if _REFUSE_INSIDER.search(q) else
                "guarantee" if _REFUSE_GUARANTEE.search(q) else "trade")
        return Route("refusal", answer=_refusal(q), reason="触发安全边界", signals=[kind])

    if _GREETING.match(q):
        return Route("direct", answer="你好，我是 ETF 投研 Agent。可以查行情数据、检索新闻公告，"
                                      "也能创建研报草稿。问一个具体标的或主题就行。",
                     reason="寒暄")
    if _CAPABILITY.search(q):
        return Route("direct", reason="能力询问",
                     answer=("我可以做三类事：1) 检索本地新闻/公告/研报并给出引用；"
                             "2) 在 DuckDB 里查 ETF 收益、回撤、波动、规模、持仓；"
                             "3) 为指定代码创建深度研报草稿（入队，需人工确认）。"
                             "例如：「515880 近一年收益和最大回撤」「最近光模块有什么新闻」。"))

    if _REPORT.search(q) and _REPORT_VERB.search(q):
        code = extract_code(q)
        topic = _topic_of(q, code)
        if not code:
            return Route("clarify", reason="报告缺基金代码",
                         answer="写研报需要先确定标的，请给出 6 位 ETF 代码，例如「515880」。")
        return Route("report", reason="报告生成请求",
                     calls=[ToolCall("generate_report",
                                     {"code": code, "topic": topic, "persist": True})],
                     signals=[code])

    code = extract_code(q)
    codes = extract_codes(q)
    metrics = [k for k, rx in _METRIC.items() if rx.search(q)]
    is_news = bool(_NEWS.search(q))

    if metrics and not code:
        return Route("clarify", reason="数值问题缺代码",
                     answer="请补充 6 位基金代码，例如「515880 近一年收益」。不同标的的"
                            "口径和区间不同，没代码我没法给出可核对的数据。")

    if metrics and code:
        if len(codes) > 1 and "return" in metrics:
            calls = [ToolCall("query_duckdb", {"sql": _sql_return(c), "limit": 5,
                                              "purpose": f"{c} 近一年收益"})
                     for c in codes]
        else:
            calls = _metric_calls(q, code)
        if calls and is_news:
            calls.insert(0, ToolCall("search_docs", {"query": q, "top_k": 6}))
            return Route("mixed", calls=calls, reason="新闻 + 数值", signals=[code, *metrics])
        if calls:
            return Route("numeric", calls=calls, reason="数值查询", signals=[code, *metrics])

    return Route("search", calls=[ToolCall("search_docs", {"query": q, "top_k": 8})],
                 reason="默认走检索（最保守）", signals=["news"] if is_news else [])


def _topic_of(question: str, code: str) -> str:
    """从问句里抽主题：去掉代码、动词和“研报”字样，兜底用「主题研究」。"""
    t = question.replace(code, " ") if code else question
    t = re.sub(r"(帮我|请|麻烦|写|生成|出具|做|输出|整理|一份|深度|完整|研究报告|研报|报告|关于|的)", " ", t)
    t = re.sub(r"[，。！？、,.!?;；:：\s]+", " ", t).strip()
    return t[:60] or "主题研究"
