"""生成研享（yanxiangreport.com）研报 PDF 下载清单 CSV。

只读 sitemap 与公开详情页（robots.txt 允许 `/report/`，禁止 `/search`、`/api/`），
不碰网盘链接、不绕过登录。抓到的元数据（标题/机构/日期/页数/评级/目标价/摘要）
写进 CSV，供人工按需下载 PDF 后走 `/upload` 入库。

用法：
    python scripts/yanxiang_csv.py --limit 50          # 最近更新的 50 份
    python scripts/yanxiang_csv.py --since 2026-11-01  # 该日期后更新的全部
    python scripts/yanxiang_csv.py --limit 0           # 全量约 1.4 万份（慢）
    python scripts/yanxiang_csv.py --theme 光模块,算力  # 标题/摘要命中关键词
"""
from __future__ import annotations

import argparse
import csv
import html as html_mod
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

BASE = "https://www.yanxiangreport.com"
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/122.0 Safari/537.36 rag-agent-list/0.1")
SITEMAPS = ["reports-1.xml", "reports-2.xml", "reports-3.xml"]
OUT_DEFAULT = Path("data/eval/yanxiang_download.csv")

FIELDS = ["report_id", "published_at", "org", "title", "category", "pages",
          "size_mb", "rating", "target_price", "summary", "url", "filename"]


def _get(url: str) -> str:
    """只用标准库，宿主机没有 requests 也能跑。"""
    last = None
    for i in range(3):
        try:
            req = Request(url, headers={"User-Agent": UA,
                                        "Accept-Encoding": "identity"})
            with urlopen(req, timeout=30) as resp:
                return resp.read().decode("utf-8", "replace")
        except Exception as e:          # 网络抖动重试两次
            last = e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"GET {url} failed: {last}")


def sitemap_urls() -> list[tuple[str, str]]:
    """返回 [(报告页 URL, lastmod)]，按 lastmod 倒序。"""
    rows: list[tuple[str, str]] = []
    for name in SITEMAPS:
        xml = _get(f"{BASE}/sitemaps/{name}")
        for loc, mod in re.findall(
                r"<loc>([^<]+/report/[^<]+)</loc><lastmod>([^<]+)</lastmod>", xml):
            rows.append((loc, mod))
    rows.sort(key=lambda x: x[1], reverse=True)
    return rows


def _plain(s: str) -> str:
    """去标签/注释/转义，压缩空白。"""
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"<[^>]+>", "", s)
    s = html_mod.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def _between(html: str, start_kw: str, end_kw: str) -> str:
    """取两个标记之间的 HTML；start_kw 从标记之后开始（不含标记本身）。"""
    i = html.find(start_kw)
    if i < 0:
        return ""
    j = html.find(end_kw, i + len(start_kw))
    return html[i + len(start_kw): j if j > 0 else i + 6000]


def _clean(v: str) -> str:
    return "" if v.strip() in {"—", "-", "N/A"} else v.strip()


def parse_report(url: str, html: str) -> dict:
    rid = url.rstrip("/").rsplit("/", 1)[-1]
    m = re.search(r"<h1[^>]*>(.*?)</h1>", html, flags=re.S)
    title = _plain(m.group(1)) if m else ""
    if not title:
        m = re.search(r"<title>(.*?)</title>", html, flags=re.S)
        title = _plain(m.group(1)).split("｜")[0]

    info: dict[str, str] = {}
    for dt, dd in re.findall(r"<dt[^>]*>(.*?)</dt><dd[^>]*>(.*?)</dd>", html, flags=re.S):
        k, v = _plain(dt), _plain(dd)
        if k and v:
            info[k] = v

    pages = ""
    if (m := re.search(r"(\d+)\s*页", info.get("页数 / 大小", ""))):
        pages = m.group(1)
    size = ""
    if (m := re.search(r"([\d.]+)\s*MB", info.get("页数 / 大小", ""))):
        size = m.group(1)

    summary = _plain(_between(html, "摘要</h2>", "核心观点</h2>"))
    summary = re.sub(r"^(?:中文摘要|English|Abstract|\s)+", "", summary)[:500]

    return {
        "report_id": rid,
        "published_at": _clean(info.get("发布日期", "")),
        "org": _clean(info.get("券商", "")),
        "title": title,
        "category": _clean(info.get("分类", "")),
        "pages": pages,
        "size_mb": size,
        "rating": _clean(info.get("投资评级", "")),
        "target_price": _clean(info.get("目标价", "")),
        "summary": summary,
        "url": url,
        "filename": "",
    }


def safe_filename(row: dict) -> str:
    date = row["published_at"] or "0000-00-00"
    org = re.sub(r"[\\/:*?\"<>|\s]+", "", row["org"])[:20] or "研报"
    title = re.sub(r"[\\/:*?\"<>|\s]+", "", row["title"])[:40]
    return f"{date}_{org}_{title}_{row['report_id']}.pdf"


def main() -> int:
    ap = argparse.ArgumentParser(description="生成研享研报 PDF 下载清单 CSV")
    ap.add_argument("--limit", type=int, default=50,
                    help="抓多少份（按 sitemap lastmod 倒序；0=全量约 1.4 万）")
    ap.add_argument("--since", default="", help="只看 lastmod >= 该日期（YYYY-MM-DD）")
    ap.add_argument("--theme", default="", help="标题/摘要关键词过滤，逗号分隔")
    ap.add_argument("--workers", type=int, default=3, help="并发数（默认 3，礼貌抓取）")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    args = ap.parse_args()

    print("拉取 sitemap …", file=sys.stderr)
    items = sitemap_urls()
    if args.since:
        items = [x for x in items if x[1] >= args.since]
    if args.limit:
        items = items[: args.limit]
    print(f"待抓详情页 {len(items)} 份（并发 {args.workers}）…", file=sys.stderr)

    rows: list[dict] = []
    errors = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(_get, url): (url, mod) for url, mod in items}
        for n, fut in enumerate(as_completed(futs), 1):
            url, _ = futs[fut]
            try:
                rows.append(parse_report(url, fut.result()))
            except Exception as e:      # 单页失败不中断整批
                errors += 1
                print(f"  ! {url}: {e}", file=sys.stderr)
            if n % 10 == 0:
                print(f"  进度 {n}/{len(items)}", file=sys.stderr)

    if args.theme:
        kws = [k.strip() for k in args.theme.split(",") if k.strip()]
        rows = [r for r in rows
                if any(k in r["title"] + r["summary"] for k in kws)]

    rows.sort(key=lambda r: r["published_at"], reverse=True)
    for r in rows:
        r["filename"] = safe_filename(r)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"\n已写 {out}：{len(rows)} 行，失败 {errors} 页")
    print(f"字段：{', '.join(FIELDS)}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
