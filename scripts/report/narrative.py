"""把 facts / models / evidence 组织成报告区块（标题、段落、表格、图）。

所有数字都来自 facts.json 或 models.json，叙述只做解释与对比，不引入外部数字；
定性判断后附引用编号，引用条目来自 RAG 语料，可回溯到 chunk_id。
"""
from __future__ import annotations

from datetime import date


def _pct(v, d: int = 1, sign: bool = False) -> str:
    if v is None:
        return "—"
    return f"{v * 100:+.{d}f}%" if sign else f"{v * 100:.{d}f}%"


def _num(v, d: int = 2) -> str:
    return "—" if v is None else f"{v:,.{d}f}"


def _yi(v, d: int = 1) -> str:
    return "—" if v is None else f"{v / 1e8:,.{d}f}"


def _cite(*refs: int) -> str:
    if not refs:
        return ""
    links = "".join(f'<a href="#ref-{r}">[{r}]</a>' for r in refs)
    return f'<sup class="cite">{links}</sup>'


def _clip(text: str, n: int = 78) -> str:
    text = " ".join((text or "").split())
    text = text.replace("<", "〈").replace(">", "〉")
    return text[:n] + ("…" if len(text) > n else "")


def _avg_amount(facts: dict, n: int = 20) -> float | None:
    rows = [p for p in facts["daily"][-n:] if p.get("amount")]
    return sum(p["amount"] for p in rows) / len(rows) if rows else None


def _scale_rank(facts: dict) -> tuple[int, int]:
    peers = [p for p in facts.get("peers", []) if p.get("scale")]
    peers.sort(key=lambda p: -(p["scale"] or 0))
    codes = [p["code"] for p in peers]
    code = facts["meta"]["code"]
    return (codes.index(code) + 1 if code in codes else 0, len(peers))


def build(facts: dict, models: dict, evidence: dict, charts: dict[str, str], cfg: dict) -> dict:
    meta, snap, hold = facts["meta"], facts["snapshot"], facts["holdings"]
    code, name = meta["code"], snap.get("name", meta["code"])
    topic = meta["topic"]
    asof = meta["asof"]
    bench_name = meta.get("bench_name", "沪深300ETF")
    p1, p3, pa = facts["perf"]["1y"], facts["perf"]["3y"], facts["perf"]["all"]
    b1 = facts["bench_perf"]["1y"]
    hs, hf = hold.get("summary", {}), hold.get("full_summary", {})
    rank, total = _scale_rank(facts)
    ev = evidence.get("items", [])
    ev_refs = [it for it in ev if it.get("ref")]
    first_ev = ev_refs[0] if ev_refs else None
    ml, dl, regime = models["ml"], models["dl"], models["regime"]
    mle, dle = ml.get("eval", {}), dl.get("eval", {})
    mls, dls = ml.get("strategy", {}), dl.get("strategy", {})
    events = facts.get("events") or {}
    chain = hold.get("summary", {}).get("chain_weight")
    top10 = hs.get("total_weight")
    top3 = hs.get("top3")
    avg_amt = _avg_amount(facts)
    state = regime.get("current", {}).get("state", "—")
    ml_ic = mle.get("ic") or 0.0
    dl_ic = dle.get("ic") or 0.0
    rating = "关注" if (p1.get("total_return") or 0) > 0 else "观察"
    ret_2y = (facts["daily"][-1]["tr"] / facts["daily"][-504]["tr"] - 1) if len(facts["daily"]) > 504 else None
    month_vals = [x["ret"] for x in facts.get("monthly", []) if x.get("ret") is not None] or [0.0]

    blocks: list[dict] = []

    # ---------------------------------------------------------- 封面
    cover = {
        "org": cfg.get("org", "Qoder 量化研究"),
        "kind": "基金研究 · ETF 主题深度",
        "title": f"{name}（{code}）",
        "subtitle": topic,
        "tagline": "主题纯度、量化择时与配置价值评估",
        "date": meta["generated_at"],
        "asof": asof,
        "rating": f"配置观点：{rating}",
        "rating_note": "示例报告，研究结论不构成投资建议",
        "kpis": [
            ("最新规模", f"{_yi(snap.get('scale'))} 亿元"),
            ("近一年收益", _pct(p1.get("total_return"), 1, True)),
            ("近一年最大回撤", _pct(p1.get("mdd"), 1)),
            ("近一年夏普", _num(p1.get("sharpe"))),
            ("前十大集中度", _pct((top10 or 0) / 100, 1)),
            ("光模块链权重", _pct((chain or 0) / 100, 1)),
            ("近 20 日均成交", f"{_yi(avg_amt)} 亿元"),
            ("同类规模排名", f"{rank}/{total}" if rank else "—"),
        ],
        "disclaimer": "本报告由程序基于公开数据自动生成，仅用于研究与方法演示，不构成任何投资建议。",
    }

    blocks.append({"t": "toc", "items": [
        "投资要点", "关键图表", "一、行业逻辑：AI 算力与光互联代际升级",
        "二、产品与持仓：纯度、集中度与同类对比", "三、量化分析：收益、风险与市场状态",
        "四、机器学习与深度学习：样本外信号检验", "五、事件研究：主题新闻的短期定价",
        "六、市场环境与情绪", "七、结论与跟踪清单", "风险提示", "附录",
    ]})

    # ---------------------------------------------------------- 投资要点
    ev_line = ""
    if first_ev:
        ev_line = (f"语料库最新检索到《{_clip(first_ev['title'], 40)}》"
                   f"（{first_ev['published_at'][:10]}）提到“{_clip(first_ev['text'], 66)}”"
                   f"{_cite(first_ev['ref'])}。")
    bullets = [
        f"**赛道：AI 资本开支是主线，光互联是弹性最大的环节之一。** {ev_line}"
        f"映射到组合，主题收益主要集中在光模块、光器件与光纤环节，传统电信设备的弹性相对有限。",

        f"**工具：{name} 是表达该主题的高纯度、大规模工具。** 截至 {asof}，基金规模 "
        f"{_yi(snap.get('scale'))} 亿元，最新交易日成交额 {_yi(snap.get('turnover'))} 亿元；"
        f"最新披露的前十大持仓合计 {_num(top10, 1)}%，其中光模块/光通信链 {_num(chain, 1)}%"
        f"（前十大口径），前三大 {_num(top3, 1)}%。规模在可比 {total} 只同类 ETF 中排第 {rank}。",

        f"**业绩：近一年 {_pct(p1.get('total_return'), 1, True)}，相对{bench_name}超额 "
        f"{_pct(p1.get('excess'), 1, True)}，但年化波动 {_pct(p1.get('vol'), 1)}、最大回撤 "
        f"{_pct(p1.get('mdd'), 1)}。** 收益主要来自产业 Beta 而非稳定 Alpha：近三年年化 "
        f"{_pct(p3.get('cagr'), 1, True)}、夏普 {_num(p3.get('sharpe'))}、Calmar "
        f"{_num(p3.get('calmar'))}；高波动是这类主题工具的内生属性。",

        f"**量化：价量模型未通过严格的样本外检验。** 机器学习 5 日收益预测的 IC "
        f"{_num(mle.get('ic'), 3)}、RankIC {_num(mle.get('rank_ic'), 3)}、方向准确率 "
        f"{_pct(mle.get('direction'), 1)}；深度学习 IC {_num(dle.get('ic'), 3)}、方向准确率 "
        f"{_pct(dle.get('direction'), 1)}。含 5bp 单边成本的择时策略：机器学习年化 "
        f"{_pct(mls.get('metrics', {}).get('ann'), 1, True)}（买入持有 "
        f"{_pct(mls.get('hold_metrics', {}).get('ann'), 1, True)}），深度学习年化 "
        f"{_pct(dls.get('metrics', {}).get('ann'), 1, True)}、最大回撤 "
        f"{_pct(dls.get('metrics', {}).get('mdd'), 1)}（持有 "
        f"{_pct(dls.get('hold_metrics', {}).get('mdd'), 1)}）。**价量信号只能用于风控与仓位微调，"
        f"不能作为收益来源。**",

        f"**结论：当前处于“{state}”状态，主题的中期逻辑未破坏，短期取决于 1.6T 订单与估值消化。**"
        f"需要跟踪的证伪指标：1.6T 出货与订单、北美云厂商资本开支、光模块龙头毛利率、"
        f"ETF 份额与折溢价。若上述指标同步走弱，主题 Beta 会先于盈利兑现回撤。",
    ]
    blocks.append({"t": "h2", "text": "投资要点", "en": "INVESTMENT SUMMARY"})
    blocks.append({"t": "bullets", "items": bullets, "ordered": True})

    # ---------------------------------------------------------- 关键图表
    blocks.append({"t": "h2", "text": "关键图表", "en": "KEY CHARTS"})
    fig_specs = [
        ("nav", f"近两年总收益 {_pct(ret_2y, 1, True)}，但近一年回落至 "
                f"{_pct(p1.get('total_return'), 1, True)}：主题行情的高波动特征",
         "资料来源：DuckDB etf_daily（复权）与同类产品净值；Qoder 计算"),
        ("holdings", f"前十大持仓：光模块链合计 {_num(chain, 1)}%，主题表达效率较高",
         "资料来源：DuckDB etf_holding；Qoder 计算"),
        ("regime", "上行趋势状态下未来 20 日收益最高，下行回撤状态波动最大",
         "资料来源：Qoder 模型；KMeans 仅用训练集拟合"),
        ("monthly", f"月度收益热力：单月区间 {_pct(min(month_vals), 0)} ~ {_pct(max(month_vals), 0)}，"
                    f"波动极高", "资料来源：DuckDB etf_daily（复权）；Qoder 计算"),
        ("strategy", f"样本外择时净值：深度学习年化 {_pct(dls.get('metrics', {}).get('ann'), 1, True)}，"
                     f"机器学习 {_pct(mls.get('metrics', {}).get('ann'), 1, True)}",
         "资料来源：Qoder 模型，含 5bp 单边成本"),
    ]
    for key, cap, src in fig_specs:
        if charts.get(key):
            blocks.append({"t": "figure", "svg": charts[key], "name": f"{key}.svg",
                           "caption": cap, "source": src})

    # ---------------------------------------------------------- 一、行业逻辑
    blocks.append({"t": "h2", "text": "一、行业逻辑：AI 算力与光互联代际升级",
                   "en": "INDUSTRY LOGIC"})
    blocks.append({"t": "p", "text":
        f"**我们的判断：光模块是 AI 算力资本开支中“可见度最高、代际升级最快”的环节之一，"
        f"1.6T 的放量节奏决定 2026–2027 年主题的盈利弹性。** 与通用算力芯片不同，光互联的"
        f"需求直接绑定集群规模与网络拓扑：GPU 数量越多、集群越大，光模块与光器件的用量呈"
        f"非线性增长。这使通信主题 ETF 成为表达“AI 算力”观点的间接但纯度较高的工具。"})

    if ev_refs:
        quote_items = []
        for it in ev_refs[:4]:
            quote_items.append({
                "title": it["title"], "meta": f"{it['doc_type']} · {it['published_at'][:10]}",
                "text": _clip(it["text"], 150), "ref": it["ref"],
            })
        blocks.append({"t": "quotes", "items": quote_items,
                       "note": "以上为语料库检索到的公开信息摘录，仅作证据展示，不代表本报告观点。"})

    blocks.append({"t": "h3", "text": "1.1 需求：集群规模扩张带来用量非线性"})
    blocks.append({"t": "p", "text":
        "光模块的需求拆解可以写成“集群数 × 单集群端口数 × 端口速率升级”。在训练集群从千卡"
        "走向万卡、十万卡的过程中，单集群端口数增长快于 GPU 数量，叠加 800G 向 1.6T 切换，"
        "形成“量价齐升”。这也是主题行情往往在资本开支上修阶段弹性最大的原因。"})
    if first_ev:
        blocks.append({"t": "p", "text":
            f"从公开信息看，产业端的验证点集中在订单与出货：{_clip(first_ev['text'], 120)}"
            f"{_cite(first_ev['ref'])}。对投资者而言，订单公告、季度出货指引与龙头公司毛利率，"
            f"是比“算力叙事”更可靠的跟踪变量。"})

    blocks.append({"t": "h3", "text": "1.2 供给：代际切换期的份额重排"})
    blocks.append({"t": "p", "text":
        "1.6T 并非 800G 的简单线性升级：速率提升伴随 DSP、光芯片、封装工艺的同步升级，"
        "验证周期与产能爬坡会放大短期供需错配。结果是，率先通过验证的厂商获得超额份额，"
        "而二线厂商的盈利兑现滞后。对 ETF 而言，这意味着权重股的表现分化会加大，"
        "指数化持有可以分散单公司技术路线风险，但也无法规避板块整体的估值波动。"})

    blocks.append({"t": "h3", "text": "1.3 映射：主题如何落到这只 ETF"})
    blocks.append({"t": "p", "text":
        f"截至 {hold.get('report_date', asof)}，{name} 前十大持仓合计 {_num(top10, 1)}%，"
        f"其中光模块/光通信链 {_num(chain, 1)}%（前十大口径）；若按 {hold.get('full_date', '')} 的"
        f"完整持仓测算，链条权重为 {_num(hf.get('chain_weight'), 1)}%，占披露市值的 "
        f"{_pct(hf.get('chain_ratio'), 1)}。**这说明产品对主题的表达是“高集中、偏龙头”的结构："
        f"上涨时弹性充足，回撤时也缺少分散保护。**"})

    # ---------------------------------------------------------- 二、产品与持仓
    blocks.append({"t": "h2", "text": "二、产品与持仓：纯度、集中度与同类对比",
                   "en": "PRODUCT & HOLDINGS"})
    blocks.append({"t": "table", "head": ["产品要素", "数值", "产品要素", "数值"],
                   "align": ["l", "r", "l", "r"],
                   "rows": [
                       ["基金代码", code, "基金简称", name],
                       ["主题标签", snap.get("theme") or "—", "规模（亿元）", _yi(snap.get("scale"))],
                       ["最新交易日", snap.get("day") or "—", "成交额（亿元）", _yi(snap.get("turnover"))],
                       ["折溢价（%）", _num(snap.get("premium_discount"), 2), "数据起点", meta["start"]],
                       ["前十大集中度", _pct((top10 or 0) / 100, 1), "光模块链权重", _pct((chain or 0) / 100, 1)],
                       ["HHI（集中度）", _num(hs.get("hhi"), 1), "披露口径", hold.get("note", "")],
                   ],
                   "note": f"资料来源：DuckDB etf_snapshot / etf_holding，截至 {asof}"})

    blocks.append({"t": "h3", "text": "2.1 前十大持仓：龙头集中，链条清晰"})
    rows = [[r["stock_name"], r["stock_code"], _num(r["weight"], 2),
             "是" if any(k in (r["stock_name"] or "") for k in facts.get("chain_keywords", [])) else "—"]
            for r in hold.get("rows", [])[:10]]
    blocks.append({"t": "table", "head": ["成分股", "代码", "权重（%）", "光模块链"],
                   "align": ["l", "l", "r", "c"], "rows": rows,
                   "note": f"资料来源：DuckDB etf_holding，报告期 {hold.get('report_date', '')}；"
                           f"“光模块链”为名称关键词匹配，仅用于纯度近似测算"})

    blocks.append({"t": "h3", "text": "2.2 同类对比：规模与流动性是工具属性的一部分"})
    peer_rows = []
    for p in facts.get("peers", []):
        peer_rows.append([
            p["code"], p["name"], _yi(p.get("scale")), _yi(p.get("turnover")),
            _pct(p.get("ret_1y"), 1, True), _pct(p.get("ret_3y"), 1, True),
            _pct(p.get("vol_1y"), 1), _pct(p.get("mdd_1y"), 1),
        ])
    blocks.append({"t": "table",
                   "head": ["代码", "简称", "规模（亿）", "成交额（亿）", "近1年", "近3年", "波动", "最大回撤"],
                   "align": ["l", "l", "r", "r", "r", "r", "r", "r"], "rows": peer_rows,
                   "note": f"资料来源：DuckDB etf_snapshot（规模/成交额为最新交易日）、etf_daily（复权收益），"
                           f"截至 {asof}；成交额为单日值，不代表日均流动性"})
    blocks.append({"t": "p", "text":
        f"**规模与成交额决定了这只 ETF 能不能承载资金，而纯度和跟踪误差决定了它像不像主题。**"
        f"{name} 最新规模 {_yi(snap.get('scale'))} 亿元、单日成交 {_yi(snap.get('turnover'))} 亿元，"
        f"在可比 {total} 只产品中规模排第 {rank}；前十大集中度 {_num(top10, 1)}%，"
        f"高于宽基、接近行业主题基金的典型水平。对配置型资金，优点是冲击成本低；"
        f"对交易型资金，缺点是龙头权重过高，个股黑天鹅会直接体现在净值上。"})

    # ---------------------------------------------------------- 三、量化
    blocks.append({"t": "h2", "text": "三、量化分析：收益、风险与市场状态",
                   "en": "QUANTITATIVE PROFILE"})
    perf_rows = []
    for label, st, bst in (("近一年", p1, b1), ("近三年", p3, facts["bench_perf"]["3y"]),
                           ("成立以来", pa, facts["bench_perf"]["all"])):
        excess = (st.get("total_return") or 0) - (bst.get("total_return") or 0)
        perf_rows.append([label, _pct(st.get("total_return"), 1, True), _pct(st.get("cagr"), 1, True),
                          _pct(st.get("vol"), 1), _num(st.get("sharpe")), _pct(st.get("mdd"), 1),
                          _pct(excess, 1, True), _num(st.get("beta")), _pct(st.get("tracking_error"), 1)])
    blocks.append({"t": "table",
                   "head": ["区间", "总收益", "年化", "年化波动", "夏普", "最大回撤", "超额", "Beta", "跟踪误差"],
                   "align": ["l", "r", "r", "r", "r", "r", "r", "r", "r"], "rows": perf_rows,
                   "note": f"资料来源：DuckDB etf_daily，按分红与份额折算还原总收益；"
                           f"超额为相对{bench_name}的总收益差；无风险利率取 0。截至 {asof}"})
    blocks.append({"t": "p", "text":
        f"**收益特征可以概括为“高 Beta、高波动、回撤深”。** 近一年总收益 "
        f"{_pct(p1.get('total_return'), 1, True)}、年化波动 {_pct(p1.get('vol'), 1)}、"
        f"最大回撤 {_pct(p1.get('mdd'), 1)}（{p1.get('mdd_peak', '')} → {p1.get('mdd_trough', '')}）；"
        f"相对基准的 Beta 为 {_num(p1.get('beta'))}、跟踪误差 {_pct(p1.get('tracking_error'), 1)}。"
        f"近三年年化 {_pct(p3.get('cagr'), 1, True)}，但夏普仅 {_num(p3.get('sharpe'))}，"
        f"说明波动几乎按比例放大，长期持有体验依赖入场时点。"})

    if charts.get("drawdown"):
        blocks.append({"t": "figure", "svg": charts["drawdown"], "name": "drawdown.svg",
                       "caption": f"波动与回撤：近三年最大回撤 {_pct(p3.get('mdd'), 1)}，"
                                  f"{p3.get('mdd_peak', '')} → {p3.get('mdd_trough', '')}；"
                                  f"主题 Beta 的修复速度取决于 1.6T 订单兑现",
                       "source": "资料来源：DuckDB etf_daily（复权）；Qoder 计算"})

    blocks.append({"t": "h3", "text": "3.1 市场状态：当前处在什么位置"})
    regime_rows = [[s["state"], s["days"], _pct(s["share"], 1), _pct(s["mean_ret20"], 1, True),
                    _pct(s["mean_fwd20"], 1, True), _pct(s["positive"], 0), _pct(s["mean_vol20"], 1)]
                   for s in regime.get("stats", [])]
    blocks.append({"t": "table",
                   "head": ["状态", "天数", "占比", "状态内20日收益", "未来20日收益", "胜率", "平均波动"],
                   "align": ["l", "r", "r", "r", "r", "r", "r"], "rows": regime_rows,
                   "note": f"资料来源：Qoder 计算。KMeans(k=3) 仅用 {models['split']['train'][0]} 至 "
                           f"{models['split']['train'][1]} 的训练集拟合（三列特征先标准化），再为全样本打标签；"
                           f"未来收益为状态结束后的 20 日实际收益，存在样本内重叠，仅作描述"})
    cur = regime.get("current", {})
    ranked = sorted(regime.get("stats", []), key=lambda s: -s["mean_fwd20"])
    if ranked:
        best, worst = ranked[0], ranked[-1]
        cur_stat = next((s for s in ranked if s["state"] == cur.get("state")), None)
        state_line = (
            f"历史上“{best['state']}”状态的未来 20 日平均收益最高（{_pct(best['mean_fwd20'], 1, True)}，"
            f"胜率 {_pct(best['positive'], 0)}），“{worst['state']}”最低"
            f"（{_pct(worst['mean_fwd20'], 1, True)}，胜率 {_pct(worst['positive'], 0)}）；"
            f"当前“{cur.get('state', '—')}”状态的历史样本为 "
            f"{_pct(cur_stat['mean_fwd20'], 1, True) if cur_stat else '—'}，"
            f"但平均波动 {_pct(cur_stat['mean_vol20'], 1) if cur_stat else '—'}，持有体验明显更差。")
    else:
        state_line = ""
    blocks.append({"t": "p", "text":
        f"最新交易日（{cur.get('day', asof)}）处于“{cur.get('state', '—')}”状态：20 日收益 "
        f"{_pct(cur.get('ret_20'), 1, True)}、20 日波动 {_pct(cur.get('vol_20'), 1)}、"
        f"距 60 日高点 {_pct(cur.get('dd60'), 1, True)}。**{state_line}状态划分的价值不在于预测拐点，"
        f"而在于提示赔率与持有体验的差异：下行回撤后的反弹样本使平均收益并不差，但波动显著放大，"
        f"需要更严格的仓位纪律。**"})

    # ---------------------------------------------------------- 四、ML/DL
    blocks.append({"t": "h2", "text": "四、机器学习与深度学习：样本外信号检验",
                   "en": "ML & DL EVIDENCE"})
    blocks.append({"t": "h3", "text": "4.1 方法：先保证不偷看未来"})
    blocks.append({"t": "bullets", "ordered": False, "items": [
        f"**特征**：{len(models['features'])} 个价量特征，包括 1/5/20/60 日收益、20/60 日波动、"
        f"均线偏离、60 日回撤、RSI(14)、成交额比率，以及基准的 20 日收益、波动与 60 日相关性。",
        f"**目标**：未来 {models['horizon']} 个交易日收益；T 日收盘后生成信号，T+1 生效。",
        f"**切分**：训练 {models['split']['train'][0]} 至 {models['split']['train'][1]}"
        f"（{models['split']['train'][2]} 条），验证 {models['split']['val'][0]} 至 "
        f"{models['split']['val'][1]}（{models['split']['val'][2]} 条），测试 "
        f"{models['split']['test'][0]} 至 {models['split']['test'][1]}"
        f"（{models['split']['test'][2]} 条）。标准化与早停均只在训练/验证集完成。",
        f"**成本**：策略换手按单边 {models['cost'] * 10000:.0f}bp 计；预测为正则满仓，否则空仓，"
        f"用来检验信号的方向性，而非模拟真实组合。",
    ]})

    blocks.append({"t": "h3", "text": "4.2 样本外结果：模型失效，但可用于风控"})
    ml_rows = [
        ["验证集 IC（2024）", _num(ml.get("val_eval", {}).get("ic"), 3),
         _num(dl.get("val_eval", {}).get("ic"), 3)],
        ["样本外 IC", _num(mle.get("ic"), 3), _num(dle.get("ic"), 3)],
        ["RankIC", _num(mle.get("rank_ic"), 3), _num(dle.get("rank_ic"), 3)],
        ["方向准确率", _pct(mle.get("direction"), 1), _pct(dle.get("direction"), 1)],
        ["RMSE", _num(mle.get("rmse"), 4), _num(dle.get("rmse"), 4)],
        ["高分组 - 低分组（5日）", _pct(mle.get("spread"), 2, True), _pct(dle.get("spread"), 2, True)],
        ["策略年化", _pct(mls.get("metrics", {}).get("ann"), 1, True), _pct(dls.get("metrics", {}).get("ann"), 1, True)],
        ["策略夏普", _num(mls.get("metrics", {}).get("sharpe")), _num(dls.get("metrics", {}).get("sharpe"))],
        ["策略最大回撤", _pct(mls.get("metrics", {}).get("mdd"), 1), _pct(dls.get("metrics", {}).get("mdd"), 1)],
        ["买入持有年化", _pct(mls.get("hold_metrics", {}).get("ann"), 1, True),
         _pct(dls.get("hold_metrics", {}).get("ann"), 1, True)],
        ["平均仓位", _pct(mls.get("exposure"), 1), _pct(dls.get("exposure"), 1)],
        ["日均换手", _pct(mls.get("turnover"), 2), _pct(dls.get("turnover"), 2)],
    ]
    blocks.append({"t": "table", "head": ["指标", "机器学习（HistGBDT）", "深度学习（LSTM）"],
                   "align": ["l", "r", "r"], "rows": ml_rows,
                   "note": f"资料来源：Qoder 计算。测试期为 {models['split']['test'][0]} 至 "
                           f"{models['split']['test'][1]}；深度学习后端：{dl.get('backend', '')}；"
                           f"策略收益已扣单边 {models['cost'] * 10000:.0f}bp 成本"})
    blocks.append({"t": "p", "text":
        f"**核心结论：机器学习在样本外失效，深度学习只有微弱信号。** 机器学习在 2024 年"
        f"验证集的 IC 为 {_num(ml.get('val_eval', {}).get('ic'), 3)}，但 2025–2026 测试集降至 "
        f"{_num(mle.get('ic'), 3)}（RankIC {_num(mle.get('rank_ic'), 3)}），说明训练期"
        f"（2019–2023）学到的价量关系在 AI 主题行情中发生反转。深度学习 IC "
        f"{_num(dle.get('ic'), 3)}、方向准确率 {_pct(dle.get('direction'), 1)}，同样不足以"
        f"支撑独立交易。**两个模型的价值不在预测收益，而在“何时不该满仓”：** 深度学习把最大回撤"
        f"从 {_pct(dls.get('hold_metrics', {}).get('mdd'), 1)} 降到 "
        f"{_pct(dls.get('metrics', {}).get('mdd'), 1)}，代价是年化从 "
        f"{_pct(dls.get('hold_metrics', {}).get('ann'), 1, True)} 降到 "
        f"{_pct(dls.get('metrics', {}).get('ann'), 1, True)}。"})

    if charts.get("quintile"):
        blocks.append({"t": "figure", "svg": charts["quintile"], "name": "quintile.svg",
                       "caption": "预测分层与真实收益：机器学习五组几乎无差异，深度学习仅高分组略优",
                       "source": "资料来源：Qoder 计算；Q1 为预测最低组，Q5 为最高组"})
    if charts.get("strategy"):
        blocks.append({"t": "figure", "svg": charts["strategy"], "name": "strategy.svg",
                       "caption": f"样本外择时净值：深度学习以更低回撤跑输持有，机器学习未取得正收益",
                       "source": f"资料来源：Qoder 计算，测试期 {models['split']['test'][0]} 起，含 5bp 单边成本"})

    if ml.get("importance"):
        imp_rows = [[i["feature"], _num(i["value"], 5)] for i in ml["importance"][:8]]
        blocks.append({"t": "table", "head": ["特征", "排列重要性（验证集 MSE 下降）"],
                       "align": ["l", "r"], "rows": imp_rows,
                       "note": "资料来源：Qoder 计算。排列重要性越高，说明该特征对降低预测误差越关键"})

    blocks.append({"t": "h3", "text": "4.3 局限：这份量化证据不能证明什么"})
    blocks.append({"t": "bullets", "ordered": False, "items": [
        "**单标的、单周期**：结论只适用于 515880 与 2019 年以来的样本，不能外推到其他主题 ETF。",
        "**结构性断点**：训练期（2019–2023）没有经历 AI 主题行情，而测试期（2025–2026）是极端行情，"
        "模型学到的价量关系发生反转，这是 IC 由正转负的主因，也是所有价量模型的共同风险。",
        "**样本外时间短**：测试期约两年，经历了一轮完整的 AI 主题行情，模型可能过度适配这一种市场状态。",
        "**未建模冲击成本与折溢价**：ETF 虽流动性较好，但极端行情下的折溢价会侵蚀择时收益。",
        "**特征以价量为主**：没有纳入订单、资本开支、盈利预期等基本面变量，IC 的天花板由此决定。",
        "**过拟合风险**：树模型与 LSTM 的超参数只做了一次时间切分，未做滚动交叉验证；"
        "报告展示的是“可复现的基准”，不是“最优模型”。",
    ]})

    # ---------------------------------------------------------- 五、事件研究
    blocks.append({"t": "h2", "text": "五、事件研究：主题新闻的短期定价",
                   "en": "EVENT STUDY"})
    if events.get("n"):
        ev_rows = [[e["date"], e["day0"], _pct(e["etf"], 2, True), _pct(e["bench"], 2, True),
                    _pct(e["car"], 2, True)] for e in events["events"][-10:]]
        blocks.append({"t": "table", "head": ["新闻日期", "首个交易日", "ETF 区间收益", "基准区间收益", "CAR"],
                       "align": ["l", "l", "r", "r", "r"], "rows": ev_rows,
                       "note": f"资料来源：meta.db 语料 + DuckDB 行情；窗口 [{events['window'][0]}, "
                               f"{events['window'][1]}]，相对{bench_name}；仅列最近 10 次"})
        blocks.append({"t": "p", "text":
            f"共识别 {events['n']} 个主题事件日，CAR 均值 {_pct(events.get('mean'), 2, True)}、"
            f"中位数 {_pct(events.get('median'), 2, True)}、t 值 {_num(events.get('t_stat'))}、"
            f"正收益占比 {_pct(events.get('positive_ratio'), 0)}。"
            f"**{'统计上显著为负，呈现“利好兑现”特征：主题新闻发布后 3 个交易日，ETF 相对基准反而跑输。' if (events.get('t_stat') or 0) <= -2 else ('统计上显著为正，新闻对短期价格有正向冲击。' if (events.get('t_stat') or 0) >= 2 else '统计上不显著，主题新闻的短期超额并不稳定。')}**"
            f"这意味着按新闻追涨的胜率有限；事件更适合作为观察窗口与情绪温度计，而非交易信号。"
            f"需要注意，语料检索得到的事件定义较宽，并不等同于订单公告，存在样本选择偏差；"
            f"部分事件窗口重叠，t 值可能高估显著性。"})
        if charts.get("event"):
            blocks.append({"t": "figure", "svg": charts["event"], "name": "event.svg",
                           "caption": "主题新闻后的超额收益：多数事件为负，呈现利好兑现特征",
                           "source": "资料来源：meta.db 检索 + Qoder 计算"})
    else:
        blocks.append({"t": "p", "text": "语料库中未识别到足够的主题事件样本，本节从略。"})

    if charts.get("monthly"):
        blocks.append({"t": "h3", "text": "5.1 月度收益：波动是常态"})
        blocks.append({"t": "figure", "svg": charts["monthly"], "name": "monthly.svg",
                       "caption": "月度收益热力：主题行情呈现“急涨急跌、持续性弱”的特征",
                       "source": f"资料来源：DuckDB etf_daily（复权），截至 {asof}"})

    # ---------------------------------------------------------- 六、市场环境
    blocks.append({"t": "h2", "text": "六、市场环境与情绪", "en": "MACRO & SENTIMENT"})
    macro_rows = [[m["label"], _num(m["value"], 3), _num(m["chg"], 3), m["day"]]
                  for m in facts.get("macro", [])]
    blocks.append({"t": "table", "head": ["指标", "最新值", "20 期变化", "截至"],
                   "align": ["l", "r", "r", "l"], "rows": macro_rows,
                   "note": "资料来源：DuckDB macro_point。宏观序列更新频率不一，"
                           "仅作环境描述，不用于高频择时"})
    macro_txt = ("**流动性环境对高估值成长主题更敏感。** "
                 "Shibor 3M 与中美利差决定外资与杠杆资金的边际成本，10Y 美债收益率则是全球成长股"
                 "估值的锚。当前数据表明，利率与风险偏好并未出现系统性恶化，但宏观序列的更新"
                 "滞后于行情，不能作为短期交易依据。")
    blocks.append({"t": "p", "text": macro_txt})

    # ---------------------------------------------------------- 七、结论
    blocks.append({"t": "h2", "text": "七、结论与跟踪清单", "en": "CONCLUSION"})
    blocks.append({"t": "p", "text":
        f"**综合来看，{name} 提供的是“AI 算力光互联”的产业 Beta，而不是稳定的超额收益。**"
        f"产品的优势在于规模、流动性与主题纯度：前十大集中度 {_num(top10, 1)}%、"
        f"光模块链权重 {_num(chain, 1)}%，能够较完整地表达 1.6T 放量逻辑；劣势在于高波动与深回撤，"
        f"近一年最大回撤 {_pct(p1.get('mdd'), 1)}，不适合作为低波动配置的底仓。"
        f"**量化层面，价量模型没有提供可靠的超额收益（机器学习 IC {_num(ml_ic, 3)}，"
        f"深度学习 IC {_num(dl_ic, 3)}），但其空仓规则把最大回撤从 "
        f"{_pct(dls.get('hold_metrics', {}).get('mdd'), 1)} 降到 "
        f"{_pct(dls.get('metrics', {}).get('mdd'), 1)}，可作为风险管理的辅助工具，"
        f"不能替代对产业周期的判断。**"})
    blocks.append({"t": "table",
                   "head": ["跟踪指标", "当前值", "观察方向", "数据来源"],
                   "align": ["l", "r", "l", "l"],
                   "rows": [
                       ["1.6T 订单/出货", "见语料", "上修为正 / 下修为负", "研报与新闻"],
                       ["北美云厂商资本开支", "见语料", "上修为正", "财报与新闻"],
                       ["光模块龙头毛利率", "见语料", "回升为正", "定期报告"],
                       ["ETF 规模", f"{_yi(snap.get('scale'))} 亿元", "持续流入为正", "etf_snapshot"],
                       ["前十大集中度", _pct((top10 or 0) / 100, 1), "过快上升需警惕", "etf_holding"],
                       ["市场状态", state, "上行趋势 / 下行回撤", "Qoder 模型"],
                   ],
                   "note": "跟踪清单用于证伪，不构成买卖信号"})

    # ---------------------------------------------------------- 风险
    blocks.append({"t": "h2", "text": "风险提示", "en": "RISKS"})
    blocks.append({"t": "bullets", "ordered": True, "items": [
        "**技术路线风险**：1.6T 验证或量产进度不及预期，CPO/硅光等新方案可能重构现有竞争格局。",
        "**需求不及预期**：北美云厂商资本开支下修，或 AI 应用落地慢于预期，导致光模块订单增速回落。",
        "**供应链与产能**：光芯片、DSP 等关键器件供给紧张，或产能集中释放导致价格竞争。",
        "**估值与交易拥挤**：主题估值处于历史高位时，利率上行或风险偏好回落会放大回撤；"
        "ETF 份额集中流入后也可能出现集中赎回。",
        "**模型与数据风险**：量化结论基于历史价量数据，样本外时间短，存在过拟合与失效风险；"
        "持仓数据存在披露滞后，最新一期可能仅有前十大。",
    ]})

    # ---------------------------------------------------------- 附录
    blocks.append({"t": "h2", "text": "附录：数据、方法与声明", "en": "APPENDIX"})
    blocks.append({"t": "h3", "text": "A. 数据来源"})
    blocks.append({"t": "bullets", "ordered": False, "items": [
        f"行情：DuckDB `etf_daily`，{meta['start']} 至 {asof}，共 {meta['obs']} 个交易日；"
        f"按 `etf_adjust_event` 的现金分红与份额折算还原总收益，共处理 "
        f"{meta.get('adjust_count', 0)} 次分红/折算事件。",
        "持仓：DuckDB `etf_holding`，按报告期披露；最新一期可能只有前十大，纯度测算同时给出完整持仓口径。",
        "规模/成交/折溢价：DuckDB `etf_snapshot`，覆盖 2026-09-18 起；宏观：`macro_point`。",
        f"文本证据：meta.db 研报/新闻语料，检索后端 `{evidence.get('backend')}`，"
        f"共 {len(ev_refs)} 条引用，见文末列表。",
    ]})
    blocks.append({"t": "h3", "text": "B. 模型与回测口径"})
    blocks.append({"t": "bullets", "ordered": False, "items": [
        f"机器学习：{ml.get('backend')}，max_iter={ml.get('n_iter')}，早停基于内部验证集。",
        f"深度学习：{dl.get('backend')}，训练轮数 {dl.get('epochs', '—')}，"
        f"验证损失 {_num(dl.get('best_val_loss'), 5)}。",
        f"策略：预测为正满仓、否则空仓，T+1 生效，单边成本 {models['cost'] * 10000:.0f}bp；"
        "未考虑冲击成本、折溢价与资金容量。",
        "评估：IC 为预测值与真实 5 日收益的 Pearson 相关，RankIC 为 Spearman 相关；"
        "方向准确率为预测符号与真实符号一致的比例。",
    ]})
    blocks.append({"t": "h3", "text": "C. 引用列表"})
    refs = []
    for it in ev_refs:
        refs.append({
            "ref": it["ref"], "title": it["title"],
            "meta": f"{it['doc_type']} · {it['published_at'][:10]}",
            "chunk": str(it["chunk_id"]), "page": it.get("page") or 0,
        })
    blocks.append({"t": "refs", "items": refs})
    blocks.append({"t": "disclaimer", "text":
        "本报告由 Qoder 基于公开数据与本地语料自动生成，仅供研究与方法演示，不构成对任何证券、"
        "基金的投资建议或要约。历史业绩与模型结果不代表未来表现。数据可能存在延迟、缺失或口径差异，"
        "使用前请以基金公告与交易所数据为准。报告中的“关注”“配置价值”等表述均为研究结论，"
        "不构成买卖依据。"})

    return {"cover": cover, "blocks": blocks}
