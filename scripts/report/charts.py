"""图表：纯 Python 生成 SVG，不依赖 matplotlib 字体与前端 CDN。

统一风格：标题即结论，主色红/深蓝，A 股习惯红涨绿跌；每张图自带图例与
"资料来源"由渲染层统一追加，避免图内文字与正文重复。
"""
from __future__ import annotations

import math

W = 860
FONT = "-apple-system,'PingFang SC','Hiragino Sans GB','Microsoft YaHei',sans-serif"
C_MAIN = "#c0392b"
C_BLUE = "#1f3a8a"
C_GRAY = "#9ca3af"
C_TEAL = "#0f766e"
C_AMBER = "#b45309"
C_GRID = "#e5e7eb"
C_INK = "#1f2937"
C_MUTED = "#6b7280"
PEER_COLORS = ["#93c5fd", "#a7f3d0", "#fcd34d", "#c4b5fd", "#fca5a5"]


def _esc(s: str) -> str:
    return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _ticks(lo: float, hi: float, n: int = 4) -> list[float]:
    if hi <= lo:
        hi = lo + 1
    step = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(step)) if step > 0 else 1
    for m in (1, 2, 2.5, 5, 10):
        if step <= m * mag:
            step = m * mag
            break
    start = math.floor(lo / step) * step
    out, v = [], start
    while v <= hi + step * 0.5:
        out.append(round(v, 10))
        v += step
    return out


def _fmt(v: float, kind: str) -> str:
    if kind == "pct":
        return f"{v * 100:.0f}%"
    if kind == "pct1":
        return f"{v * 100:.1f}%"
    if kind == "int":
        return f"{v:,.0f}"
    return f"{v:.2f}" if abs(v) < 100 else f"{v:,.0f}"


def line_chart(series: list[dict], title: str, *, height: int = 330, kind: str = "num",
               area: bool = False, zero_line: bool = False, ymin: float | None = None,
               ymax: float | None = None) -> str:
    """series: [{name, color, points:[(day, value)], dash?, width?}]"""
    series = [s for s in series if s.get("points")]
    if not series:
        return ""
    pad_l, pad_r, pad_t, pad_b = 62, 36, 52, 34
    days = sorted({d for s in series for d, _ in s["points"]})
    xmap = {d: i for i, d in enumerate(days)}
    vals = [v for s in series for _, v in s["points"] if v is not None]
    lo = ymin if ymin is not None else min(vals)
    hi = ymax if ymax is not None else max(vals)
    if hi == lo:
        hi, lo = hi + 1, lo - 1
    pad = (hi - lo) * 0.08
    lo, hi = lo - (0 if ymin is not None else pad), hi + (0 if ymax is not None else pad)
    ticks = _ticks(lo, hi)
    lo, hi = min(lo, ticks[0]), max(hi, ticks[-1])

    def X(i: int) -> float:
        return pad_l + i / max(1, len(days) - 1) * (W - pad_l - pad_r)

    def Y(v: float) -> float:
        return pad_t + (hi - v) / (hi - lo) * (height - pad_t - pad_b)

    body = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" '
            f'role="img" font-family="{FONT}">',
            f'<title>{_esc(title)}</title>',
            f'<rect width="{W}" height="{height}" fill="#fff"/>',
            f'<text x="{pad_l}" y="24" font-size="14" font-weight="600" fill="{C_INK}">{_esc(title)}</text>']

    for t in ticks:
        y = Y(t)
        body.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W - pad_r}" y2="{y:.1f}" '
                    f'stroke="{C_GRID}" stroke-width="1"/>')
        body.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" font-size="11" fill="{C_MUTED}" '
                    f'text-anchor="end">{_fmt(t, kind)}</text>')

    if zero_line and lo < 0 < hi:
        body.append(f'<line x1="{pad_l}" y1="{Y(0):.1f}" x2="{W - pad_r}" y2="{Y(0):.1f}" '
                    f'stroke="{C_MUTED}" stroke-width="1" stroke-dasharray="3 3"/>')

    for i in range(6):
        idx = round(i / 5 * (len(days) - 1))
        body.append(f'<text x="{X(idx):.1f}" y="{height - 10}" font-size="11" '
                    f'fill="{C_MUTED}" text-anchor="middle">{days[idx][2:]}</text>')

    for s in series:
        pts = [(X(xmap[d]), Y(v)) for d, v in s["points"] if v is not None]
        if not pts:
            continue
        if area:
            base = Y(max(lo, 0))
            path = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
            body.append(f'<path d="{path} L{pts[-1][0]:.1f},{base:.1f} L{pts[0][0]:.1f},{base:.1f} Z" '
                        f'fill="{s["color"]}" opacity="0.18"/>')
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        body.append(f'<polyline points="{points}" fill="none" stroke="{s["color"]}" '
                    f'stroke-width="{s.get("width", 2)}"{dash} stroke-linejoin="round"/>')

    lx = pad_l
    for s in series:
        body.append(f'<rect x="{lx}" y="34" width="10" height="3" fill="{s["color"]}"/>')
        label = s["name"]
        body.append(f'<text x="{lx + 14}" y="39" font-size="11" fill="{C_MUTED}">{_esc(label)}</text>')
        lx += 20 + len(label) * 8 + 16

    body.append("</svg>")
    return "\n".join(body)


def nav_chart(facts: dict, bench_name: str) -> str:
    window = 504
    etf = facts["daily"][-window:]
    bench = facts["bench_daily"][-window:]
    start = max(etf[0]["day"], bench[0]["day"]) if etf and bench else ""

    def norm(points):
        base = next((p["tr"] for p in points if p["day"] >= start), None)
        return [(p["day"], p["tr"] / base * 100) for p in points if base and p["day"] >= start]

    series = [
        {"name": facts["meta"]["code"], "color": C_MAIN, "points": norm(etf), "width": 2.4},
        {"name": bench_name, "color": C_GRAY, "points": norm(bench), "width": 1.6},
    ]
    for i, p in enumerate(facts.get("peer_series", [])[1:4], 0):
        pts = [x for x in p["points"] if x["day"] >= start]
        series.append({"name": p["name"], "color": PEER_COLORS[i],
                       "points": norm(pts), "width": 1.2, "dash": "4 3"})
    return line_chart(series, f"近两年总收益：{facts['snapshot'].get('name', '')} 与基准、同类（起点=100）",
                      kind="int")


def drawdown_chart(facts: dict, bench_name: str) -> str:
    def underwater(points):
        peak, out = -1e18, []
        for p in points:
            peak = max(peak, p["tr"])
            out.append((p["day"], p["tr"] / peak - 1))
        return out

    etf = underwater(facts["daily"][-756:])
    bench = underwater(facts["bench_daily"][-756:])
    series = [
        {"name": facts["meta"]["code"], "color": C_MAIN, "points": etf, "width": 1.8},
        {"name": bench_name, "color": C_GRAY, "points": bench, "width": 1.4},
    ]
    return line_chart(series, "回撤对比：主题 ETF 的波动显著高于宽基基准", kind="pct",
                      area=True, zero_line=True, ymax=0)


def holdings_chart(facts: dict) -> str:
    hold = facts["holdings"]
    rows = sorted(hold["rows"][:10], key=lambda r: r["weight"] or 0)
    if not rows:
        return ""
    chain_kw = facts.get("chain_keywords", [])
    height = 70 + 26 * len(rows)
    pad_l, pad_r = 118, 70
    body = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" font-family="{FONT}" role="img">',
            f'<title>前十大持仓与光模块链权重</title>',
            f'<rect width="{W}" height="{height}" fill="#fff"/>',
            f'<text x="18" y="24" font-size="14" font-weight="600" fill="{C_INK}">'
            f'前十大持仓：光模块链权重集中（{hold["report_date"]}）</text>']
    maxw = max(r["weight"] or 0 for r in rows) or 1
    for i, r in enumerate(rows):
        y = 48 + i * 26
        w = (r["weight"] or 0) / maxw * (W - pad_l - pad_r)
        color = C_MAIN if any(k in (r["stock_name"] or "") for k in chain_kw) else "#c7d2fe"
        body.append(f'<text x="{pad_l - 8}" y="{y + 11}" font-size="11.5" fill="{C_INK}" '
                    f'text-anchor="end">{_esc(r["stock_name"])}</text>')
        body.append(f'<rect x="{pad_l}" y="{y}" width="{w:.1f}" height="14" fill="{color}" rx="2"/>')
        body.append(f'<text x="{pad_l + w + 6:.1f}" y="{y + 11}" font-size="11" fill="{C_MUTED}">'
                    f'{r["weight"]:.2f}%</text>')
    body.append("</svg>")
    return "\n".join(body)


def quintile_chart(models: dict) -> str:
    groups = ["Q1(最低)", "Q2", "Q3", "Q4", "Q5(最高)"]
    series = []
    for key, color, label in (("ml", C_BLUE, "机器学习"), ("dl", C_TEAL, "深度学习")):
        m = models.get(key) or {}
        pred, actual = m.get("pred") or [], m.get("actual") or []
        if len(pred) < 20:
            continue
        idx = sorted(range(len(pred)), key=lambda i: pred[i])
        chunk = len(idx) // 5
        means = []
        for q in range(5):
            seg = idx[q * chunk:(q + 1) * chunk] if q < 4 else idx[4 * chunk:]
            means.append(sum(actual[i] for i in seg) / len(seg) if seg else 0)
        series.append((label, color, means))

    if not series:
        return ""
    height, pad_l, pad_t, pad_b = 320, 62, 56, 44
    vals = [v for _, _, ms in series for v in ms]
    lo, hi = min(0, min(vals)), max(0, max(vals))
    ticks = _ticks(lo, hi)
    lo, hi = min(lo, ticks[0]), max(hi, ticks[-1])

    def Y(v):
        return pad_t + (hi - v) / (hi - lo) * (height - pad_t - pad_b)

    body = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" font-family="{FONT}" role="img">',
            f'<title>预测分层的实际收益</title>',
            f'<rect width="{W}" height="{height}" fill="#fff"/>',
            f'<text x="{pad_l}" y="24" font-size="14" font-weight="600" fill="{C_INK}">'
            f'预测分层的实际收益：高分组是否单调占优（样本外）</text>']
    for t in ticks:
        y = Y(t)
        body.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W - 20}" y2="{y:.1f}" stroke="{C_GRID}"/>')
        body.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" font-size="11" fill="{C_MUTED}" '
                    f'text-anchor="end">{t * 100:.1f}%</text>')
    body.append(f'<line x1="{pad_l}" y1="{Y(0):.1f}" x2="{W - 20}" y2="{Y(0):.1f}" stroke="{C_MUTED}"/>')
    gw = (W - pad_l - 30) / 5
    bw = gw * 0.32
    for gi, g in enumerate(groups):
        gx = pad_l + gi * gw
        body.append(f'<text x="{gx + gw / 2:.1f}" y="{height - 16}" font-size="11" fill="{C_MUTED}" '
                    f'text-anchor="middle">{g}</text>')
        for si, (label, color, ms) in enumerate(series):
            x = gx + gw / 2 - (len(series) * bw) / 2 + si * bw
            y = Y(ms[gi])
            body.append(f'<rect x="{x:.1f}" y="{min(y, Y(0)):.1f}" width="{bw - 3:.1f}" '
                        f'height="{abs(Y(0) - y):.1f}" fill="{color}" rx="1"/>')
            body.append(f'<text x="{x + (bw - 3) / 2:.1f}" y="{min(y, Y(0)) - 4:.1f}" font-size="9.5" '
                        f'fill="{C_MUTED}" text-anchor="middle">{ms[gi] * 100:.1f}%</text>')
    lx = pad_l
    for label, color, _ in series:
        body.append(f'<rect x="{lx}" y="34" width="10" height="10" fill="{color}"/>')
        body.append(f'<text x="{lx + 14}" y="43" font-size="11" fill="{C_MUTED}">{label}</text>')
        lx += 70
    body.append("</svg>")
    return "\n".join(body)


def strategy_chart(models: dict) -> str:
    ml, dl = models.get("ml", {}).get("strategy", {}), models.get("dl", {}).get("strategy", {})
    if not ml.get("dates"):
        return ""
    series = [
        {"name": "机器学习择时", "color": C_BLUE, "points": list(zip(ml["dates"], ml["nav"])), "width": 2},
        {"name": "深度学习择时", "color": C_TEAL,
         "points": list(zip(dl.get("dates") or ml["dates"], dl.get("nav") or [])), "width": 2},
        {"name": "买入持有", "color": C_GRAY, "points": list(zip(ml["dates"], ml["hold_nav"])),
         "width": 1.4, "dash": "4 3"},
    ]
    return line_chart(series, "样本外择时净值：信号有效性与回撤控制（含 5bp 单边成本）", kind="num")


def regime_chart(models: dict) -> str:
    stats = models.get("regime", {}).get("stats", [])
    if not stats:
        return ""
    height, pad_l, pad_t, pad_b = 300, 62, 56, 44
    vals = [s["mean_fwd20"] for s in stats]
    lo, hi = min(0, min(vals)), max(0, max(vals))
    ticks = _ticks(lo, hi)
    lo, hi = min(lo, ticks[0]), max(hi, ticks[-1])
    colors = {"上行趋势": C_MAIN, "震荡盘整": C_AMBER, "下行回撤": C_TEAL}

    def Y(v):
        return pad_t + (hi - v) / (hi - lo) * (height - pad_t - pad_b)

    body = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" font-family="{FONT}" role="img">',
            f'<title>市场状态与未来 20 日平均收益</title>',
            f'<rect width="{W}" height="{height}" fill="#fff"/>',
            f'<text x="{pad_l}" y="24" font-size="14" font-weight="600" fill="{C_INK}">'
            f'市场状态与未来 20 日平均收益：状态划分只用训练集拟合</text>']
    for t in ticks:
        y = Y(t)
        body.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W - 20}" y2="{y:.1f}" stroke="{C_GRID}"/>')
        body.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" font-size="11" fill="{C_MUTED}" '
                    f'text-anchor="end">{t * 100:.1f}%</text>')
    body.append(f'<line x1="{pad_l}" y1="{Y(0):.1f}" x2="{W - 20}" y2="{Y(0):.1f}" stroke="{C_MUTED}"/>')
    gw = (W - pad_l - 40) / len(stats)
    for i, s in enumerate(stats):
        x = pad_l + i * gw + gw * 0.3
        w = gw * 0.4
        y = Y(s["mean_fwd20"])
        body.append(f'<rect x="{x:.1f}" y="{min(y, Y(0)):.1f}" width="{w:.1f}" '
                    f'height="{abs(Y(0) - y):.1f}" fill="{colors.get(s["state"], C_BLUE)}" rx="2"/>')
        body.append(f'<text x="{x + w / 2:.1f}" y="{min(y, Y(0)) - 6:.1f}" font-size="11" '
                    f'fill="{C_INK}" text-anchor="middle">{s["mean_fwd20"] * 100:.1f}%</text>')
        body.append(f'<text x="{x + w / 2:.1f}" y="{height - 22}" font-size="11.5" fill="{C_INK}" '
                    f'text-anchor="middle">{s["state"]}</text>')
        body.append(f'<text x="{x + w / 2:.1f}" y="{height - 8}" font-size="10" fill="{C_MUTED}" '
                    f'text-anchor="middle">{s["days"]} 天 · 胜率 {s["positive"] * 100:.0f}%</text>')
    body.append("</svg>")
    return "\n".join(body)


def monthly_heatmap(facts: dict) -> str:
    data = facts.get("monthly", [])
    if not data:
        return ""
    years = sorted({d["month"][:4] for d in data})
    cell_w, cell_h, pad_l, pad_t = 56, 34, 58, 56
    height = pad_t + len(years) * cell_h + 34
    vals = [d["ret"] for d in data]
    vmax = max(0.05, max(abs(v) for v in vals))

    def color(v):
        if v >= 0:
            a = min(0.85, abs(v) / vmax * 0.85 + 0.08)
            return f"rgba(192,57,43,{a:.2f})"
        a = min(0.85, abs(v) / vmax * 0.85 + 0.08)
        return f"rgba(15,118,110,{a:.2f})"

    body = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" font-family="{FONT}" role="img">',
            f'<title>月度收益热力图</title>',
            f'<rect width="{W}" height="{height}" fill="#fff"/>',
            f'<text x="{pad_l}" y="24" font-size="14" font-weight="600" fill="{C_INK}">'
            f'月度收益热力：主题行情的高波动特征</text>']
    for m in range(12):
        body.append(f'<text x="{pad_l + m * cell_w + cell_w / 2:.1f}" y="46" font-size="10.5" '
                    f'fill="{C_MUTED}" text-anchor="middle">{m + 1}月</text>')
    by = {(d["month"][:4], int(d["month"][5:])): d["ret"] for d in data}
    for yi, y in enumerate(years):
        body.append(f'<text x="{pad_l - 10}" y="{pad_t + yi * cell_h + 22}" font-size="11" '
                    f'fill="{C_MUTED}" text-anchor="end">{y}</text>')
        for m in range(1, 13):
            v = by.get((y, m))
            x = pad_l + (m - 1) * cell_w
            yy = pad_t + yi * cell_h
            if v is None:
                body.append(f'<rect x="{x}" y="{yy}" width="{cell_w - 3}" height="{cell_h - 3}" '
                            f'fill="#f3f4f6" rx="2"/>')
                continue
            body.append(f'<rect x="{x}" y="{yy}" width="{cell_w - 3}" height="{cell_h - 3}" '
                        f'fill="{color(v)}" rx="2"/>')
            fill = "#fff" if abs(v) > vmax * 0.45 else C_INK
            body.append(f'<text x="{x + (cell_w - 3) / 2:.1f}" y="{yy + 19}" font-size="10" '
                        f'fill="{fill}" text-anchor="middle">{v * 100:.1f}</text>')
    body.append(f'<text x="{pad_l}" y="{height - 8}" font-size="10" fill="{C_MUTED}">'
                f'单位：%，红涨绿跌</text>')
    body.append("</svg>")
    return "\n".join(body)


def event_chart(facts: dict) -> str:
    ev = facts.get("events") or {}
    events = ev.get("events") or []
    if len(events) < 3:
        return ""
    events = events[-20:]
    height, pad_l, pad_t, pad_b = 300, 62, 56, 46
    vals = [e["car"] for e in events]
    lo, hi = min(0, min(vals)), max(0, max(vals))
    ticks = _ticks(lo, hi)
    lo, hi = min(lo, ticks[0]), max(hi, ticks[-1])
    gw = (W - pad_l - 30) / len(events)

    def Y(v):
        return pad_t + (hi - v) / (hi - lo) * (height - pad_t - pad_b)

    body = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" font-family="{FONT}" role="img">',
            f'<title>主题新闻后的超额收益</title>',
            f'<rect width="{W}" height="{height}" fill="#fff"/>',
            f'<text x="{pad_l}" y="24" font-size="14" font-weight="600" fill="{C_INK}">'
            f'主题新闻后的超额收益（CAR[-1,+3]，相对基准）</text>']
    for t in ticks:
        y = Y(t)
        body.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W - 20}" y2="{y:.1f}" stroke="{C_GRID}"/>')
        body.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" font-size="11" fill="{C_MUTED}" '
                    f'text-anchor="end">{t * 100:.1f}%</text>')
    body.append(f'<line x1="{pad_l}" y1="{Y(0):.1f}" x2="{W - 20}" y2="{Y(0):.1f}" stroke="{C_MUTED}"/>')
    bw = max(3, gw * 0.55)
    for i, e in enumerate(events):
        x = pad_l + i * gw + (gw - bw) / 2
        y = Y(e["car"])
        color = C_MAIN if e["car"] >= 0 else C_TEAL
        body.append(f'<rect x="{x:.1f}" y="{min(y, Y(0)):.1f}" width="{bw:.1f}" '
                    f'height="{abs(Y(0) - y):.1f}" fill="{color}" rx="1"/>')
    for i in range(0, len(events), max(1, len(events) // 5)):
        x = pad_l + i * gw + gw / 2
        body.append(f'<text x="{x:.1f}" y="{height - 24}" font-size="9.5" fill="{C_MUTED}" '
                    f'text-anchor="middle">{events[i]["day0"][2:]}</text>')
    body.append(f'<text x="{pad_l}" y="{height - 8}" font-size="10" fill="{C_MUTED}">'
                f'n={ev.get("n")}，均值 {ev.get("mean", 0) * 100:.2f}%，t={ev.get("t_stat")}</text>')
    body.append("</svg>")
    return "\n".join(body)


def render_all(facts: dict, models: dict, bench_name: str) -> dict[str, str]:
    return {
        "nav": nav_chart(facts, bench_name),
        "drawdown": drawdown_chart(facts, bench_name),
        "holdings": holdings_chart(facts),
        "quintile": quintile_chart(models),
        "strategy": strategy_chart(models),
        "regime": regime_chart(models),
        "monthly": monthly_heatmap(facts),
        "event": event_chart(facts),
    }
