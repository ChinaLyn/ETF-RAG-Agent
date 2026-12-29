"""从源库读出可检索文本，统一成 Document。

两类来源：

* **快照**（`data/raw/policy_snapshot.db`）—— 批量迁移用，`iter_docs` 按顺序翻页；
* **源库**（`SOURCE_DB`，默认 ETF_Agent 的 policy.db）—— 实时增量用，
  `iter_since` 按自增 id 游标取新行，配合 `sources.cursor` 断点续传。

注意 `research_report` / `industry_report` 只有元数据、没有正文，
所以这里把「机构 / 评级 / 目标价 / 链接」拼成一段描述性文本 —— 能支持
「最近有哪些关于白酒的研报」这类问题，但它不是原文，`meta.thin=True` 标出来，
免得检索命中后当成正文引用。
"""
from __future__ import annotations

import ast
import json
import sqlite3
from pathlib import Path

from app.config import settings
from app.schema import Document

ROOT = Path(__file__).resolve().parents[2]

# body=None 表示没有正文字段，需要按 fields 拼装
SPEC: dict[str, dict] = {
    "news": dict(title="title", body="content", date="publish_time", url="url",
                 doc_type="news", fields=[]),
    "stock_news": dict(title="title", body="content", date="publish_time", url="url",
                       doc_type="stock_news", fields=[("media", "媒体"), ("code", "标的代码")]),
    "policy_event": dict(title="event_title", body=None, date="created_at", url="",
                         doc_type="policy_event", fields=[]),
    "research_report": dict(
        title="title", body=None, date="publish_date", url="detail_url", doc_type="report",
        fields=[("stock_name", "标的"), ("org", "机构"), ("researcher", "研究员"),
                ("rating", "评级"), ("rating_change", "评级变动"),
                ("target_price", "目标价"), ("report_type", "报告类型")]),
    "industry_report": dict(
        title="title", body=None, date="publish_date", url="detail_url", doc_type="report",
        fields=[("industry_name", "行业"), ("org", "机构"), ("researcher", "研究员"),
                ("rating", "评级"), ("rating_change", "评级变动"),
                ("report_type", "报告类型")]),
}

_POLICY_FIELDS = (("category", "类别"), ("policy_level", "层级"), ("regions", "地区"),
                  ("sectors", "影响板块"), ("transmission_chain", "传导链"),
                  ("etf_candidates", "候选ETF"), ("evidence_quotes", "原文依据"),
                  ("uncertainties", "不确定点"))


def source_db() -> Path:
    """实时采集读哪个库。默认指向 ETF_Agent，可用 SOURCE_DB 覆盖。"""
    return Path(settings.source_db)


def snapshot_path() -> Path:
    return Path(settings.snapshot_db)


def _as_text(v) -> str:
    """把各种“像个 JSON 的字符串”展平成人能读的一段。

    源库里很多列存的是 Python repr（单引号）而不是合法 JSON，直接用
    json.loads 会失败并把原串括进正文——那些括号、引号会污染向量，
    所以这里再试一次 literal_eval。
    """
    if v is None:
        return ""
    if isinstance(v, (bytes, bytearray)):
        return v.decode("utf-8", "ignore")
    s = str(v).strip()
    if not s or s[0] not in "[{":
        return s
    obj = None
    try:
        obj = json.loads(s)
    except Exception:
        try:
            obj = ast.literal_eval(s)
        except Exception:
            return s
    if isinstance(obj, list):
        parts = []
        for x in obj:
            if isinstance(x, dict):
                parts.append("、".join(f"{k}={v}" for k, v in x.items() if v not in (None, "")))
            elif x not in (None, ""):
                parts.append(str(x))
        return "；".join(p for p in parts if p)
    if isinstance(obj, dict):
        return "；".join(f"{k}：{v}" for k, v in obj.items() if v not in (None, "", [], {}))
    return str(obj)


def _compose(row: dict, fields) -> str:
    parts = []
    for k, label in fields:
        v = _as_text(row.get(k))
        if not v or v in ("0", "None"):
            continue
        # 单个字段（如 evidence_quotes）可能上万字，会把整块上下文吃光，截断它
        if len(v) > 400:
            v = v[:400] + "…"
        parts.append(f"{label}：{v}")
    return "\n".join(parts)


def row_to_document(table: str, row: dict, *, offset: int = 0) -> Document | None:
    spec = SPEC[table]
    title = _as_text(row.get(spec["title"]))
    if spec["body"]:
        body = _as_text(row.get(spec["body"]))
        thin = False
    else:
        fields = _POLICY_FIELDS if table == "policy_event" else spec["fields"]
        body = _compose(row, fields)
        thin = True
    if not title and not body:
        return None
    if len(body) < 20 and len(title) < 20:
        return None
    text = (title + "\n" + body).strip()
    if not text:
        return None
    return Document(
        title=title[:200] or f"{table}#{row.get('id')}",
        text=text,
        source=table,
        published_at=_as_text(row.get(spec["date"]))[:19],
        url=_as_text(row.get(spec["url"]))[:500] if spec["url"] else "",
        doc_type=spec["doc_type"],
        media="text",
        meta={"table": table, "row_id": row.get("id"), "thin": thin},
        key="" if not thin else f"meta:{table}:{row.get('id')}",
    )


def _table_cols(con: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in con.execute(f'pragma table_info("{table}")')]


def iter_docs(db: str | Path | None = None, sources: list[str] | None = None,
              limit: int | None = None, offset: int = 0):
    """全量翻页（批量迁移）。已导出过的行会重导，靠 ingest 的幂等性兜住。"""
    db = Path(db or snapshot_path())
    if not db.exists():
        raise FileNotFoundError(f"快照不存在：{db}（先跑 migration/migrate_etf_data.py）")

    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        produced = 0
        for table in (sources or list(SPEC)):
            if table not in SPEC:
                continue
            cols = _table_cols(con, table)
            if SPEC[table]["title"] not in cols:
                continue                                   # 源库没这张表，跳过
            for row in con.execute(f'select * from "{table}" order by rowid limit ? offset ?',
                                   ((limit or -1), offset if produced == 0 else 0)):
                d = row_to_document(table, dict(row), offset=produced)
                if d is None:
                    continue
                yield d
                produced += 1
                if limit and produced >= limit:
                    return
    finally:
        con.close()


def iter_since(table: str, after_id: int, limit: int = 200,
               db: str | Path | None = None):
    """增量：按自增 id 取新行。产出 (id, Document)，id 用于推进游标。"""
    if table not in SPEC:
        raise KeyError(f"未知来源：{table}")
    db = Path(db or source_db())
    if not db.exists():
        raise FileNotFoundError(f"源库不存在：{db}")

    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        cols = _table_cols(con, table)
        if "id" not in cols or SPEC[table]["title"] not in cols:
            return
        sql = f'select * from "{table}" where id > ? order by id limit ?'
        for row in con.execute(sql, (after_id, limit)):
            d = row_to_document(table, dict(row))
            if d is None:
                # 空行也占一个 id，必须让游标越过它，否则会卡在这里永远前进不了
                yield int(row["id"]), None
                continue
            yield int(row["id"]), d
    finally:
        con.close()