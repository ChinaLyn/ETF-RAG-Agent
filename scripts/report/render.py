"""渲染：把区块渲染成自包含 HTML（可打印为 PDF）与 Markdown。"""
from __future__ import annotations

import html
import re

CSS = """
:root{--red:#c0392b;--blue:#1f3a8a;--ink:#111827;--muted:#6b7280;--line:#e5e7eb;--soft:#f8fafc}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:#eef1f5;color:var(--ink);
  font:14px/1.78 -apple-system,'PingFang SC','Hiragino Sans GB','Microsoft YaHei',sans-serif;
  -webkit-font-smoothing:antialiased}
.page{width:940px;max-width:100%;margin:24px auto;background:#fff;padding:46px 58px 54px;
  box-shadow:0 2px 16px rgba(17,24,39,.08)}
.cover{border-top:5px solid var(--red);padding-top:18px}
.cover .top{display:flex;justify-content:space-between;align-items:center;
  font-size:12px;color:var(--muted);letter-spacing:.06em}
.cover h1{font-size:31px;line-height:1.3;margin:26px 0 6px;letter-spacing:-.01em}
.cover .sub{font-size:16px;color:var(--blue);font-weight:600;margin-bottom:4px}
.cover .tag{font-size:13px;color:var(--muted);margin-bottom:24px}
.cover .meta{display:flex;justify-content:space-between;font-size:12px;color:var(--muted);
  border-bottom:1px solid var(--line);padding-bottom:12px;margin-bottom:20px}
.rating{display:inline-block;border:1px solid var(--red);color:var(--red);
  padding:6px 14px;font-weight:600;font-size:13px;border-radius:2px;margin-bottom:4px}
.rating-note{font-size:11px;color:var(--muted);margin-bottom:18px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0 26px}
.kpi{background:var(--soft);border-left:3px solid var(--blue);padding:10px 12px}
.kpi .k{font-size:11px;color:var(--muted)}
.kpi .v{font-size:17px;font-weight:700;margin-top:3px;font-variant-numeric:tabular-nums}
.cover .disclaimer{font-size:11px;color:var(--muted);border-top:1px solid var(--line);
  padding-top:12px;margin-top:18px;line-height:1.7}
h2{font-size:20px;margin:44px 0 14px;padding-left:12px;border-left:4px solid var(--red);
  line-height:1.35}
h2,h3{scroll-margin-top:24px}
h2 .en{display:block;font-size:10px;color:var(--muted);letter-spacing:.14em;
  font-weight:500;margin-top:3px}
h3{font-size:15px;margin:26px 0 8px;color:var(--blue)}
p{margin:9px 0 11px;text-align:justify}
strong{font-weight:700}
sup.cite{color:var(--red);font-size:10px;vertical-align:super;margin-left:1px}
sup.cite a{color:var(--red);text-decoration:none}
code{background:#f3f4f6;padding:1px 4px;border-radius:3px;font-size:12px;
  font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
a{color:var(--blue);text-decoration:none}
ul,ol{margin:8px 0 14px;padding-left:22px}
li{margin:6px 0;text-align:justify}
table.data{width:100%;border-collapse:collapse;margin:12px 0 6px;font-size:12.5px}
table.data th{background:#f3f4f6;color:#374151;font-weight:600;text-align:left;
  padding:8px 9px;border-top:1px solid #d1d5db;border-bottom:1px solid #d1d5db}
table.data th.num{text-align:right}
table.data th.c{text-align:center}
table.data td{padding:7px 9px;border-bottom:1px solid #eef0f3;
  font-variant-numeric:tabular-nums}
table.data tr:nth-child(even) td{background:#fbfbfc}
table.data .num{text-align:right}
table.data .c{text-align:center}
.note{font-size:11px;color:var(--muted);margin:2px 0 18px;line-height:1.6}
figure{margin:20px 0 6px}
figure svg{width:100%;height:auto;border:1px solid #f0f1f3}
figcaption{font-size:12px;color:#374151;margin-top:6px}
.source{font-size:11px;color:var(--muted);margin-top:2px}
.quotes{background:var(--soft);border-left:3px solid var(--blue);padding:12px 16px;margin:14px 0}
.quotes .q{padding:8px 0;border-bottom:1px dashed #e2e8f0}
.quotes .q:last-child{border-bottom:none}
.quotes .qt{font-weight:600;font-size:12.5px}
.quotes .qm{font-size:11px;color:var(--muted);margin:2px 0 4px}
.quotes .qx{font-size:12.5px;color:#374151}
.refs{font-size:11.5px;color:#4b5563;padding-left:0;list-style:none}
.refs li{margin:5px 0;padding-left:0}
.refs .rid{color:var(--red);font-weight:600;margin-right:4px}
.toc{display:grid;grid-template-columns:1fr 1fr;gap:4px 28px;font-size:13px;
  border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:14px 0;margin:22px 0}
.toc-title{font-size:10px;letter-spacing:.18em;color:var(--muted);font-weight:600}
.toc div{color:#374151;display:flex;gap:9px;align-items:baseline}
.toc a{color:#374151}
.toc a:hover{color:var(--red)}
.toc-num{font-size:11px;color:var(--muted);font-variant-numeric:tabular-nums;min-width:18px}
.pdf-btn{position:fixed;right:24px;bottom:24px;z-index:50;display:inline-flex;align-items:center;
  gap:7px;border:0;border-radius:24px;background:var(--red);color:#fff;cursor:pointer;
  font:600 13px/1 -apple-system,'PingFang SC','Hiragino Sans GB','Microsoft YaHei',sans-serif;
  padding:12px 18px;box-shadow:0 4px 14px rgba(192,57,43,.35)}
.pdf-btn:hover{background:#a93226}
.pdf-btn:focus-visible{outline:2px solid var(--blue);outline-offset:2px}
.pdf-btn svg{width:14px;height:14px}
.disclaimer{font-size:11px;color:var(--muted);border-top:1px solid var(--line);
  margin-top:34px;padding-top:14px;line-height:1.8}
.toc-page{page-break-before:always;page-break-after:always}
@media print{
  body{background:#fff}
  .page{width:auto;margin:0;padding:0;box-shadow:none}
  @page{size:A4;margin:17mm 15mm}
  h2{page-break-after:avoid}
  figure,table.data,.quotes{page-break-inside:avoid}
  .page-break{page-break-before:always}
  .pdf-btn{display:none!important}
}
@media (max-width:960px){
  .page{width:auto;margin:0;padding:26px 18px}
  .kpis{grid-template-columns:repeat(2,1fr)}
  .toc{grid-template-columns:1fr}
  .pdf-btn{right:14px;bottom:14px;padding:10px 15px}
}
"""


def _inline(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text or "")
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", text)


def _cells(row, align) -> str:
    out = []
    for i, c in enumerate(row):
        cls = {"r": "num", "c": "c"}.get(align[i] if i < len(align) else "l", "")
        out.append(f'<td class="{cls}">{html.escape(str(c))}</td>')
    return "".join(out)


def _table(b: dict) -> str:
    align = b.get("align", [])
    heads = []
    for i, h in enumerate(b["head"]):
        cls = {"r": "num", "c": "c"}.get(align[i] if i < len(align) else "l", "")
        heads.append(f'<th class="{cls}">{html.escape(str(h))}</th>')
    head = "".join(heads)
    rows = "".join(f"<tr>{_cells(r, align)}</tr>" for r in b["rows"])
    note = f'<div class="note">{html.escape(b["note"])}</div>' if b.get("note") else ""
    return f'<table class="data"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>{note}'


def _figure(b: dict, no: int = 0) -> str:
    cap = f"图表 {no}｜{b['caption']}" if no else b["caption"]
    return (f'<figure>{b["svg"]}<figcaption>{html.escape(cap)}</figcaption>'
            f'<div class="source">{html.escape(b["source"])}</div></figure>')


def _quotes(b: dict) -> str:
    items = "".join(
        f'<div class="q"><div class="qt">{html.escape(i["title"])}'
        f'<sup class="cite">[{i["ref"]}]</sup></div>'
        f'<div class="qm">{html.escape(i["meta"])}</div>'
        f'<div class="qx">{html.escape(i["text"])}</div></div>'
        for i in b["items"])
    note = f'<div class="note" style="margin-top:8px">{html.escape(b.get("note", ""))}</div>' if b.get("note") else ""
    return f'<div class="quotes">{items}</div>{note}'


def render_html(report: dict, title: str) -> str:
    cover = report["cover"]
    kpis = "".join(f'<div class="kpi"><div class="k">{html.escape(k)}</div>'
                   f'<div class="v">{html.escape(str(v))}</div></div>' for k, v in cover["kpis"])
    parts = [f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)}</title><style>{CSS}</style></head>
<body>
<button class="pdf-btn" type="button" onclick="window.print()"
  aria-label="导出为 PDF" title="在打印对话框中选择「另存为 PDF」">
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
    stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="M12 3v12m0 0l-4-4m4 4l4-4M4 17v2a2 2 0 002 2h12a2 2 0 002-2v-2"/>
  </svg>导出 PDF
</button>
<div class="page">
<div class="cover">
  <div class="top"><span>{html.escape(cover['org'])} · {html.escape(cover['kind'])}</span>
    <span>{html.escape(cover['date'])}</span></div>
  <h1>{html.escape(cover['title'])}</h1>
  <div class="sub">{html.escape(cover['subtitle'])}</div>
  <div class="tag">{html.escape(cover['tagline'])}</div>
  <div class="meta"><span>数据截止：{html.escape(cover['asof'])}</span>
    <span>复权口径：分红 + 份额折算</span></div>
  <div class="rating">{html.escape(cover['rating'])}</div>
  <div class="rating-note">{html.escape(cover['rating_note'])}</div>
  <div class="kpis">{kpis}</div>
  <div class="disclaimer">{html.escape(cover['disclaimer'])}</div>
</div>
"""]

    sec = 0
    fig_no = 0
    for b in report["blocks"]:
        t = b["t"]
        if t == "toc":
            items = "".join(
                f'<div><span class="toc-num">{i:02d}</span>'
                f'<a href="#sec-{i}">{html.escape(x)}</a></div>'
                for i, x in enumerate(b["items"], 1))
            parts.append('<div class="toc-page"><div class="toc-title">目录 CONTENTS</div>'
                         f'<div class="toc">{items}</div></div>')
        elif t == "h2":
            sec += 1
            parts.append(f'<h2 id="sec-{sec}">{html.escape(b["text"])}'
                         f'<span class="en">{html.escape(b.get("en", ""))}</span></h2>')
        elif t == "h3":
            parts.append(f'<h3>{html.escape(b["text"])}</h3>')
        elif t == "p":
            parts.append(f"<p>{_inline(b['text'])}</p>")
        elif t == "bullets":
            tag = "ol" if b.get("ordered") else "ul"
            items = "".join(f"<li>{_inline(x)}</li>" for x in b["items"])
            parts.append(f"<{tag}>{items}</{tag}>")
        elif t == "table":
            parts.append(_table(b))
        elif t == "figure":
            fig_no += 1
            parts.append(_figure(b, fig_no))
        elif t == "quotes":
            parts.append(_quotes(b))
        elif t == "refs":
            items = "".join(
                f'<li id="ref-{i["ref"]}"><span class="rid">[{i["ref"]}]</span>{html.escape(i["title"])}'
                f'（{html.escape(i["meta"])}{"，p." + str(i["page"]) if i.get("page") else ""}；'
                f'chunk {html.escape(i["chunk"])}）</li>' for i in b["items"])
            parts.append(f'<ol class="refs">{items}</ol>')
        elif t == "disclaimer":
            parts.append(f'<div class="disclaimer">{html.escape(b["text"])}</div>')
        elif t == "break":
            parts.append('<div class="page-break"></div>')

    parts.append("</div></body></html>")
    return "\n".join(parts)


def _md_inline(text: str) -> str:
    text = re.sub(r'<sup class="cite">\[(.*?)\]</sup>', r"[\1]", text or "")
    return text


def render_markdown(report: dict, title: str) -> str:
    cover = report["cover"]
    out = [f"# {title}", "", f"> {cover['org']} · {cover['kind']}  ",
           f"> 数据截止 {cover['asof']} ｜ {cover['rating']}（{cover['rating_note']}）", ""]
    out.append("| 指标 | 数值 | 指标 | 数值 |")
    out.append("|---|---|---|---|")
    k = cover["kpis"]
    for i in range(0, len(k), 2):
        a = k[i]
        b = k[i + 1] if i + 1 < len(k) else ("", "")
        out.append(f"| {a[0]} | {a[1]} | {b[0]} | {b[1]} |")
    out.append("")

    fig_no = 0
    for blk in report["blocks"]:
        t = blk["t"]
        if t == "toc":
            out.append("## 目录")
            out.extend(f"- {i:02d} {x}" for i, x in enumerate(blk["items"], 1))
            out.append("")
        elif t == "h2":
            out.append(f"## {blk['text']}")
            out.append("")
        elif t == "h3":
            out.append(f"### {blk['text']}")
            out.append("")
        elif t == "p":
            out.append(_md_inline(blk["text"]))
            out.append("")
        elif t == "bullets":
            for i, x in enumerate(blk["items"], 1):
                mark = f"{i}." if blk.get("ordered") else "-"
                out.append(f"{mark} {_md_inline(x)}")
            out.append("")
        elif t == "table":
            head = "| " + " | ".join(blk["head"]) + " |"
            align = "|" + "|".join({"r": "---:", "c": ":---:"}.get(a, "---")
                                   for a in blk.get("align", ["l"] * len(blk["head"]))) + "|"
            out.extend([head, align])
            for row in blk["rows"]:
                out.append("| " + " | ".join(str(c) for c in row) + " |")
            if blk.get("note"):
                out.extend(["", f"> {blk['note']}"])
            out.append("")
        elif t == "figure":
            fig_no += 1
            cap = f"图表 {fig_no}｜{blk['caption']}"
            out.append(f"![{cap}](charts/{_fig_name(blk)})")
            out.extend(["", f"> {cap}。{blk['source']}", ""])
        elif t == "quotes":
            for i in blk["items"]:
                out.append(f"> **{i['title']}**[{i['ref']}]  ")
                out.append(f"> {i['meta']}  ")
                out.append(f"> {i['text']}")
                out.append("")
            if blk.get("note"):
                out.extend([f"*{blk['note']}*", ""])
        elif t == "refs":
            for i in blk["items"]:
                page = f"，p.{i['page']}" if i.get("page") else ""
                out.append(f"{i['ref']}. {i['title']}（{i['meta']}{page}；chunk {i['chunk']}）")
            out.append("")
        elif t == "disclaimer":
            out.extend(["---", "", f"*{blk['text']}*"])
    return "\n".join(out)


_FIG_NAMES = {}


def _fig_name(b: dict) -> str:
    # 由 build_report 在渲染前注入，避免在纯文本里解析 SVG
    return b.get("name", "chart.svg")
