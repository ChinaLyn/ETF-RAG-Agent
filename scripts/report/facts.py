"""数值平面取数：行情、份额折算复权、持仓、同类产品、宏观与事件研究。

只读 data/market.duckdb 与 data/meta.db，不发网络请求。所有收益都基于
「总收益指数」：按 etf_adjust_event 里的现金分红与份额折算逐日还原。515880 在
2026-02-03（3.0 倍）与 2026-07-06（2.0859 倍）各有一次份额折算，直接用 close
计算会得到 -65% 的假暴跌，因此复权是这份报告的前置条件。
"""
from __future__ import annotations

import math
import sqlite3
from datetime import date

import duckdb

from app.config import settings

# 光模块/光通信链条的默认匹配词。换主题时用 --chain 覆盖，或直接改这里。
CHAIN_KEYWORDS = [
    "光模块", "光通信", "光器件", "光芯片", "光纤", "光迅", "新易盛", "中际旭创",
    "天孚", "太辰光", "仕佳", "源杰", "博创", "剑桥科技", "长芯", "长飞",
]
BENCH_CODE = "510300"


def _q(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> list[dict]:
    cur = con.execute(sql, params or [])
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def _r(x, n: int = 4):
    """JSON 友好的四舍五入；None 原样返回。"""
    if x is None:
        return None
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return round(float(x), n)


def connect() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(settings.duckdb_path, read_only=True)


# ---------------------------------------------------------------- 行情与复权

def adjust_events(con, code: str) -> dict[str, tuple[float, float]]:
    rows = _q(con, """
        select ex_date, cash_per_share, share_ratio from etf_adjust_event
        where code = ? and ex_date >= '1900-01-02' order by ex_date
    """, [code])
    return {r["ex_date"]: (r["cash_per_share"] or 0.0, r["share_ratio"] or 1.0)
            for r in rows}


def total_return_series(con, code: str, start: str = "2005-01-01") -> list[dict]:
    """按分红/折算还原的总收益指数（起点 100）。"""
    rows = _q(con, """
        select trade_date, close, amount from etf_daily
        where code = ? and trade_date >= ? and close is not null and close > 0
        order by trade_date
    """, [code, start])
    events = adjust_events(con, code)
    out: list[dict] = []
    tr = 100.0
    prev_close = None
    for r in rows:
        if prev_close:
            cash, ratio = events.get(r["trade_date"], (0.0, 1.0))
            ret = (r["close"] * ratio + cash) / prev_close - 1.0
            # 折算口径错配时会有极端值，夹住避免污染整条净值曲线
            ret = max(-0.60, min(3.0, ret))
            tr *= 1.0 + ret
        out.append({"day": r["trade_date"], "tr": _r(tr, 6), "close": _r(r["close"]),
                    "amount": _r(r["amount"], 2)})
        prev_close = r["close"]
    return out


def _window(series: list[dict], n: int | None) -> list[dict]:
    return series if not n else series[-n:]


def max_drawdown(series: list[dict]) -> dict:
    peak = -1e18
    mdd = 0.0
    trough_day = series[0]["day"] if series else ""
    peak_day = trough_day
    for p in series:
        if p["tr"] > peak:
            peak = p["tr"]
            peak_day = p["day"]
        dd = p["tr"] / peak - 1.0
        if dd < mdd:
            mdd, trough_day = dd, p["day"]
    return {"mdd": _r(mdd), "peak_day": peak_day, "trough_day": trough_day}


def annualized(series: list[dict]) -> float | None:
    if len(series) < 30 or series[0]["tr"] <= 0:
        return None
    years = (len(series) - 1) / 252.0
    return (series[-1]["tr"] / series[0]["tr"]) ** (1.0 / years) - 1.0 if years > 0 else None


def perf_stats(series: list[dict], bench: list[dict] | None = None, n: int | None = None) -> dict:
    s = _window(series, n)
    if len(s) < 3:
        return {}
    rets = [s[i]["tr"] / s[i - 1]["tr"] - 1.0 for i in range(1, len(s))]
    mean = sum(rets) / len(rets)
    vol = (sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)) ** 0.5
    dd = max_drawdown(s)
    stats = {
        "start": s[0]["day"], "end": s[-1]["day"], "days": len(s),
        "total_return": _r(s[-1]["tr"] / s[0]["tr"] - 1.0),
        "cagr": _r(annualized(s)),
        "vol": _r(vol * math.sqrt(252)),
        "sharpe": _r(mean / vol * math.sqrt(252) if vol else None),
        "mdd": dd["mdd"], "mdd_peak": dd["peak_day"], "mdd_trough": dd["trough_day"],
        "calmar": _r(annualized(s) / abs(dd["mdd"]) if dd["mdd"] else None),
        "win_rate": _r(sum(1 for r in rets if r > 0) / len(rets)),
    }
    if bench and len(bench) >= 3:
        b = _window(bench, n)
        b_start = {p["day"]: p["tr"] for p in b}
        a_start = {p["day"]: p["tr"] for p in s}
        common = sorted(set(a_start) & set(b_start))
        if len(common) > 30:
            ar = [a_start[common[i]] / a_start[common[i - 1]] - 1 for i in range(1, len(common))]
            br = [b_start[common[i]] / b_start[common[i - 1]] - 1 for i in range(1, len(common))]
            am, bm = sum(ar) / len(ar), sum(br) / len(br)
            cov = sum((x - am) * (y - bm) for x, y in zip(ar, br)) / (len(ar) - 1)
            var = sum((y - bm) ** 2 for y in br) / (len(br) - 1)
            diff = [x - y for x, y in zip(ar, br)]
            te = (sum((d - sum(diff) / len(diff)) ** 2 for d in diff) / (len(diff) - 1)) ** 0.5
            stats.update({
                "excess": _r((a_start[common[-1]] / a_start[common[0]] - 1)
                             - (b_start[common[-1]] / b_start[common[0]] - 1)),
                "beta": _r(cov / var if var else None),
                "tracking_error": _r(te * math.sqrt(252)),
            })
    return stats


def monthly_returns(series: list[dict], months: int = 24) -> list[dict]:
    buckets: dict[str, list[dict]] = {}
    for p in series:
        buckets.setdefault(p["day"][:7], []).append(p)
    keys = sorted(buckets)[-months:]
    out = []
    for i, k in enumerate(keys):
        pts = buckets[k]
        prev = buckets[keys[i - 1]][-1]["tr"] if i else pts[0]["tr"]
        out.append({"month": k, "ret": _r(pts[-1]["tr"] / prev - 1.0)})
    return out


def daily_tail(series: list[dict], n: int = 260) -> list[dict]:
    return series[-n:]


def weekly(series: list[dict], n: int = 756) -> list[dict]:
    """按周五采样，压缩图表与 JSON 体积。"""
    tail = series[-n:]
    out, last_week = [], None
    for p in tail:
        d = date.fromisoformat(p["day"])
        week = d.isocalendar()[:2]
        if week != last_week:
            out.append(p)
            last_week = week
    if tail and (not out or out[-1]["day"] != tail[-1]["day"]):
        out.append(tail[-1])
    return out


# ---------------------------------------------------------------- 持仓与产品

def holdings(con, code: str, chain_keywords: list[str]) -> dict:
    periods = _q(con, """
        select report_date, count(*) as n from etf_holding
        where code = ? group by 1 order by 1 desc
    """, [code])
    if not periods:
        return {"report_date": "", "rows": [], "note": "无持仓数据"}

    latest = periods[0]["report_date"]
    # 最新一期常常只有前十大；同时给最近一期「完整持仓」用于纯度测算
    full = next((p["report_date"] for p in periods if p["n"] >= 30), latest)

    def rows_of(d: str) -> list[dict]:
        return _q(con, """
            select stock_code, stock_name, weight, market_value
            from etf_holding where code = ? and report_date = ?
            order by weight desc
        """, [code, d])

    rows = rows_of(latest)
    full_rows = rows_of(full)

    def summarize(rs: list[dict]) -> dict:
        total = sum(r["weight"] or 0 for r in rs)
        chain = sum(r["weight"] or 0 for r in rs
                    if any(k in (r["stock_name"] or "") for k in chain_keywords))
        hhi = sum((r["weight"] or 0) ** 2 for r in rs)
        return {"count": len(rs), "total_weight": _r(total, 2),
                "chain_weight": _r(chain, 2),
                "chain_ratio": _r(chain / total if total else None, 4),
                "hhi": _r(hhi, 1), "top3": _r(sum((r["weight"] or 0) for r in rs[:3]), 2)}

    return {
        "report_date": latest, "rows": rows, "summary": summarize(rows),
        "full_date": full, "full_rows": full_rows[:40], "full_summary": summarize(full_rows),
        "note": "最新一期仅前十大" if len(rows) < 30 else "完整持仓",
    }


def fund_snapshot(con, code: str) -> dict:
    rows = _q(con, """
        select trade_date, name, module, theme, price, pct_chg, turnover, scale, premium_discount
        from etf_snapshot where code = ? order by trade_date desc limit 10
    """, [code])
    if not rows:
        return {"code": code}
    latest = rows[0]
    prem = next((r["premium_discount"] for r in rows if r["premium_discount"] is not None), None)
    return {
        "code": code, "day": latest["trade_date"],
        "name": (latest["name"] or "").replace(" ", ""),
        "module": (latest["module"] or "").replace(" ", ""),
        "theme": (latest["theme"] or "").replace(" ", ""),
        "price": _r(latest["price"]), "pct_chg": _r(latest["pct_chg"], 2),
        "turnover": _r(latest["turnover"], 2), "scale": _r(latest["scale"], 2),
        "premium_discount": _r(prem, 3),
    }


def peer_table(con, codes: list[str], bench: str = BENCH_CODE) -> list[dict]:
    out = []
    for code in codes:
        s = total_return_series(con, code, start="2019-01-01")
        if not s:
            continue
        snap = fund_snapshot(con, code)
        st = perf_stats(s, None, 252)
        st3 = perf_stats(s, None, 756)
        out.append({
            "code": code, "name": snap.get("name", code), "theme": snap.get("theme", ""),
            "scale": snap.get("scale"), "turnover": snap.get("turnover"),
            "premium_discount": snap.get("premium_discount"),
            "ret_1y": st.get("total_return"), "vol_1y": st.get("vol"),
            "mdd_1y": st.get("mdd"), "ret_3y": st3.get("total_return"),
            "days": len(s),
        })
    return out


# ---------------------------------------------------------------- 宏观

MACRO_SERIES = [
    ("shibor_3m", "Shibor 3M", "%"),
    ("cnbond_yield_10y", "中国 10Y 国债", "%"),
    ("usbond_yield_10y", "美国 10Y 国债", "%"),
    ("cn_us_spread", "中美 10Y 利差", "bp"),
    ("gpr_china", "中国地缘政治风险指数", ""),
    ("valuation_pe", "全 A 估值 PE", "倍"),
    ("valuation_pb", "全 A 估值 PB", "倍"),
]


def macro_latest(con) -> list[dict]:
    out = []
    for series, label, unit in MACRO_SERIES:
        rows = _q(con, """
            select day, value from macro_point where series = ?
            order by day desc limit 21
        """, [series])
        if not rows:
            continue
        latest, prev = rows[0], rows[-1]
        out.append({
            "series": series, "label": label, "unit": unit, "day": latest["day"],
            "value": _r(latest["value"], 3),
            "chg": _r(latest["value"] - prev["value"], 3) if len(rows) > 1 else None,
        })
    return out


# ---------------------------------------------------------------- 事件研究

def _trading_index(series: list[dict]) -> dict[str, int]:
    return {p["day"]: i for i, p in enumerate(series)}


def event_study(con, code: str, bench: str, keywords: list[str],
                start: str, end: str, window: tuple[int, int] = (-1, 3)) -> dict:
    """从 meta.db 找主题新闻，计算相对基准的 CAR。day0 取公告日之后的第一个交易日。"""
    if not keywords:
        return {"n": 0, "events": []}
    a, b = window
    pat = f"%{keywords[0]}%"
    extra = keywords[1:] or [keywords[0]]
    cond = " or ".join(["c.text like ?"] * len(extra))
    try:
        conn = sqlite3.connect(f"file:{settings.meta_db}?mode=ro", uri=True)
        conn.execute("pragma query_only = 1")
        sql = f"""
            select distinct substr(d.published_at, 1, 10) as d
            from documents d join chunks c on c.doc_id = d.id
            where d.doc_type in ('news', 'report', 'stock_news')
              and d.published_at >= ? and d.published_at <= ?
              and c.text like ? and ({cond})
            limit 8000
        """
        dates = [r[0] for r in conn.execute(sql, [start, end, pat, *[f"%{k}%" for k in extra]])]
        conn.close()
    except Exception as e:  # 语料库缺失不应阻断数值报告
        return {"n": 0, "events": [], "error": str(e)}

    series = total_return_series(con, code)
    bseries = total_return_series(con, bench)
    idx = _trading_index(series)
    bidx = _trading_index(bseries)
    days = [p["day"] for p in series]
    seen: set[str] = set()
    events = []
    for d in sorted(set(dates)):
        # day0 = 公告日之后第一个交易日
        pos = next((i for i, day in enumerate(days) if day > d), None)
        if pos is None or pos + b < 1 or pos + a < 0:
            continue
        day0 = days[pos]
        if day0 in seen or day0 not in bidx or bidx[day0] < 1:
            continue
        if days[pos + b] not in bidx:
            continue
        seen.add(day0)
        i0, i1 = pos + a, pos + b
        b_base = bseries[bidx[day0] - 1]["tr"]
        bench_ret = bseries[bidx[days[i1]]]["tr"] / b_base - 1
        etf_ret = series[i1]["tr"] / series[i0]["tr"] - 1
        events.append({"date": d, "day0": day0, "car": _r(etf_ret - bench_ret, 4),
                       "etf": _r(etf_ret, 4), "bench": _r(bench_ret, 4)})
    if not events:
        return {"n": 0, "events": []}
    cars = [e["car"] for e in events]
    mean = sum(cars) / len(cars)
    std = (sum((c - mean) ** 2 for c in cars) / (len(cars) - 1)) ** 0.5 if len(cars) > 1 else 0.0
    return {
        "n": len(events), "mean": _r(mean), "median": _r(sorted(cars)[len(cars) // 2]),
        "t_stat": _r(mean / (std / math.sqrt(len(cars))) if std else None, 2),
        "positive_ratio": _r(sum(1 for c in cars if c > 0) / len(cars)),
        "window": [a, b], "keywords": keywords, "events": events[-40:],
    }


# ---------------------------------------------------------------- 汇总

def collect(code: str, topic: str, peers: list[str], chain_keywords: list[str],
            event_keywords: list[str], bench: str = BENCH_CODE) -> dict:
    con = connect()
    try:
        series = total_return_series(con, code)
        if not series:
            raise SystemExit(f"{code} 无日线数据")
        bseries = total_return_series(con, bench)
        snap = fund_snapshot(con, code)
        hold = holdings(con, code, chain_keywords)
        peer_codes = [c for c in dict.fromkeys([code, *peers])]
        peer_rows = peer_table(con, peer_codes, bench)
        peer_series = []
        for row in peer_rows:
            s = total_return_series(con, row["code"], start="2019-01-01")
            peer_series.append({"code": row["code"], "name": row["name"],
                                "points": weekly(s, 756)})
        perf = {
            "1y": perf_stats(series, bseries, 252),
            "3y": perf_stats(series, bseries, 756),
            "all": perf_stats(series, bseries),
        }
        bench_perf = {
            "1y": perf_stats(bseries, None, 252),
            "3y": perf_stats(bseries, None, 756),
            "all": perf_stats(bseries, None),
        }
        last = series[-1]
        events = event_study(con, code, bench, event_keywords,
                             start=series[max(0, len(series) - 1300)]["day"],
                             end=last["day"])
        adjust = adjust_events(con, code)
        return {
            "meta": {
                "code": code, "topic": topic, "asof": last["day"],
                "start": series[0]["day"], "obs": len(series),
                "bench": bench, "bench_name": fund_snapshot(con, bench).get("name", bench),
                "generated_at": date.today().isoformat(),
                "adjust_count": len(adjust),
            },
            "chain_keywords": chain_keywords,
            "snapshot": snap,
            "perf": perf,
            "bench_perf": bench_perf,
            "holdings": hold,
            "peers": peer_rows,
            "peer_series": peer_series,
            "macro": macro_latest(con),
            "monthly": monthly_returns(series, 24),
            "daily": series,
            "bench_daily": bseries,
            "events": events,
        }
    finally:
        con.close()
