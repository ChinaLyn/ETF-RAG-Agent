#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Week 2 单测：PDF 页码 / FTS / agentic 多跳 / memory / 证据不足拒答。

跑法（容器内，临时库，不碰生产数据）：
  docker compose run --rm --no-deps \
    -e STORE=memory -e EMBED_PROVIDER=hash \
    -e META_DB=/tmp/agent-w2.db -e DATA_DIR=/tmp/agent-w2-data \
    -v "$PWD/app:/app/app" -v "$PWD/tests:/app/tests" \
    --entrypoint python api -m unittest tests.test_week2 -v

PDF 用例不依赖真实语料：现场拼一个 3 页、带文本层的 PDF，
验证「第 N 页 → chunk.page」这条链路（审计里生产库 page=0 是因为没有 PDF 语料）。
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TMP = tempfile.mkdtemp(prefix="agent-w2-")
os.environ.setdefault("META_DB", str(Path(_TMP) / "meta.db"))
os.environ.setdefault("DATA_DIR", _TMP)
os.environ.setdefault("STORE", "memory")
os.environ.setdefault("EMBED_PROVIDER", "hash")
os.environ.setdefault("DUCKDB_PATH", str(ROOT / "data/market.duckdb"))

from app.agent import loop                               # noqa: E402
from app.agent import tools                              # noqa: E402
from app.agent.planner import Plan, RulePlanner          # noqa: E402
from app.agent.router import ToolCall                    # noqa: E402
from app.agent.tools import ToolResult                   # noqa: E402
from app.extract.text import UnsupportedFile, extract    # noqa: E402
from app.ingest import indexer, meta                     # noqa: E402
from app.rag import agentic                              # noqa: E402
from app.rag.chunker import split_document               # noqa: E402
from app.rag.retriever import get_store                  # noqa: E402
from app.schema import Document, Hit                     # noqa: E402


def setUpModule() -> None:
    meta.init_db()


def _hit(cid: str, text: str, title: str = "材料") -> Hit:
    return Hit(cid, "1", text, 0.9, "news", title,
               {"published_at": "2026-11-20", "page": 0, "url": ""})


# ── Day 8：PDF 页码 ────────────────────────────────────────────────────
def _make_pdf(pages: list[str]) -> bytes:
    """拼一个最小可读 PDF（Helvetica 文本层），不引第三方写库。"""
    n = len(pages)
    font_id = 3 + 2 * n
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
    objs: dict[int, str] = {
        1: "<< /Type /Catalog /Pages 2 0 R >>",
        2: f"<< /Type /Pages /Kids [{kids}] /Count {n} >>",
        font_id: "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    for i, text in enumerate(pages):
        pid, cid = 3 + 2 * i, 4 + 2 * i
        objs[pid] = (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                     f"/Contents {cid} 0 R "
                     f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>")
        stream = f"BT /F1 14 Tf 72 720 Td ({text}) Tj ET"
        objs[cid] = f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream"

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    for oid in sorted(objs):
        offsets[oid] = len(out)
        out += f"{oid} 0 obj\n{objs[oid]}\nendobj\n".encode("latin-1")
    xref = len(out)
    size = font_id + 1
    out += f"xref\n0 {size}\n".encode()
    out += b"0000000000 65535 f \n"
    for oid in range(1, size):
        out += f"{offsets[oid]:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {size} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    return bytes(out)


class PdfPageTests(unittest.TestCase):
    PAGES = [
        "Page one: central bank cuts reserve requirement ratio by 25bp this quarter.",
        "Page two: optical module orders upgrade to 1.6T, lead times extend to 20 weeks.",
        "Page three: risk disclosure states the fund may swing more than 40 percent.",
    ]

    def _pdf(self, pages: list[str]) -> Path:
        p = Path(_TMP) / "sample.pdf"
        p.write_bytes(_make_pdf(pages))
        return p

    def test_extract_marks_pages(self) -> None:
        text, info = extract(self._pdf(self.PAGES))
        self.assertEqual(info["pages"], 3)
        self.assertEqual(info["media"], "pdf")
        self.assertEqual(info["extractor"], "pypdf")
        for i in range(1, 4):
            self.assertIn(f"## 第{i}页", text)

    def test_page_number_lands_in_chunk(self) -> None:
        text, info = extract(self._pdf(self.PAGES))
        doc = Document(title="三页样本", text=text, source="upload",
                       media="pdf", doc_type="pdf")
        chunks = split_document(doc, max_tokens=400, min_chars=10,
                                modality="pdf", extractor="pypdf")
        self.assertEqual(sorted({c.page for c in chunks}), [1, 2, 3])
        first = next(c for c in chunks if c.page == 2)
        self.assertIn("1.6T", first.text)
        self.assertEqual(first.heading, "第2页")

    def test_scanned_pdf_without_text_fails_loudly(self) -> None:
        # 全空页 → 没有文本层，extract 必须报错而不是返回空串
        with self.assertRaises(UnsupportedFile):
            extract(self._pdf(["   "]))


# ── Day 9：FTS 索引与回退 ──────────────────────────────────────────────
class FtsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        get_store().drop_collection()
        indexer.ingest_document(Document(
            title="算力资本开支跟踪",
            text="北美云厂商上调 2027 年算力资本开支指引，光模块与交换芯片受益。" * 6,
            source="news", published_at="2026-11-22"), origin="news")
        indexer.ingest_document(Document(
            title="内部会议纪要",
            text="内部研报：机构近期小幅加仓光模块，但仓位仍低于历史均值。" * 6,
            source="upload", access_level="internal",
            published_at="2026-11-23"), origin="upload")

    def test_fts_table_created(self) -> None:
        with meta.conn() as c:
            name = c.execute("select name from sqlite_master where type='table'"
                             " and name='chunks_fts'").fetchone()
            ver = c.execute("pragma user_version").fetchone()[0]
        self.assertIsNotNone(name, "chunks_fts 未建，混合召回会退化成纯 LIKE")
        self.assertGreaterEqual(ver, 1)

    def test_triggers_keep_row_count_in_sync(self) -> None:
        with meta.conn() as c:
            n_chunks = c.execute("select count(*) from chunks").fetchone()[0]
            n_fts = c.execute("select count(*) from chunks_fts").fetchone()[0]
        self.assertGreater(n_chunks, 0)
        self.assertEqual(n_chunks, n_fts)

    def test_long_query_hits_via_trigram(self) -> None:
        rows = meta.search_chunks_fts("资本开支")
        self.assertTrue(rows)
        self.assertTrue(any("资本开支" in r["text"] for r in rows))

    def test_short_query_falls_back_to_like(self) -> None:
        rows = meta.search_chunks_fts("加仓")       # 2 字，trigram 命中不了
        self.assertTrue(rows)
        self.assertTrue(any("加仓" in r["text"] or "加仓" in r["title"] for r in rows))

    def test_access_level_filter(self) -> None:
        pub = meta.search_chunks_fts("内部研报", access_levels=["public"])
        self.assertFalse(any("内部研报" in r["text"] for r in pub))
        internal = meta.search_chunks_fts("内部研报", access_levels=["internal"])
        self.assertTrue(internal)


class FtsSyncTests(unittest.TestCase):
    def test_update_and_delete_are_reflected(self) -> None:
        indexer.ingest_document(Document(
            title="同步样本",
            text="这是一篇用于验证 FTS 触发器同步的普通说明文本，内容与量子通信无关。" * 5,
            source="news"), origin="news")
        with meta.conn() as c:
            row = c.execute("select id, rowid from chunks where title='同步样本'"
                            " limit 1").fetchone()
        self.assertIsNotNone(row)
        cid, rid = row["id"], row["rowid"]

        with meta.conn() as c:
            c.execute("update chunks set text=? where id=?",
                      ("量子通信卫星完成组网测试，密钥分发距离刷新纪录。" * 5, cid))
        self.assertTrue(meta.search_chunks_fts("量子通信"))

        with meta.conn() as c:
            n_before = c.execute("select count(*) from chunks_fts").fetchone()[0]
            c.execute("delete from chunks where id=?", (cid,))
            n_after = c.execute("select count(*) from chunks_fts").fetchone()[0]
        self.assertEqual(n_after, n_before - 1)


# ── Day 10：agentic 改写 / 多跳 / 充分性 ───────────────────────────────
class AgenticTests(unittest.TestCase):
    def test_split_compound_question(self) -> None:
        subs = agentic.split_sub_questions("光模块订单进展；最大回撤是多少")
        self.assertEqual(len(subs), 2)
        for s in subs:
            self.assertGreaterEqual(len(s), 2)

    def test_short_metric_pair_not_split(self) -> None:
        subs = agentic.split_sub_questions("分析 515880 的收益和回撤")
        self.assertEqual(len(subs), 1, f"「收益/回撤」被拆坏了：{subs}")

    def test_rewrite_strips_noise(self) -> None:
        qs = agentic.rewrite_queries("帮我看看光模块最近有什么新闻")
        self.assertGreaterEqual(len(qs), 2)
        cleaned = qs[1]
        for w in ("帮我", "最近", "有什么"):
            self.assertNotIn(w, cleaned)
        self.assertIn("光模块", cleaned)

    def test_needs_multihop(self) -> None:
        self.assertTrue(agentic.needs_multihop("515880 和 510300 近一年收益对比"))
        self.assertTrue(agentic.needs_multihop("光模块进展；回撤情况"))
        self.assertFalse(agentic.needs_multihop("515880 近一年收益是多少"))

    def test_multihop_brings_both_sides(self) -> None:
        def fake(q: str, top_k: int = 8) -> list[Hit]:
            if "回撤" in q and "光模块" in q:
                return [_hit("c1", "光模块订单进展：厂商上调 1.6T 订单指引，订单能见度提升")]
            if "回撤" in q:
                return [_hit("c2", "近三年最大回撤是多少：2022 年最大回撤 -45%")]
            if "光模块" in q:
                return [_hit("c1", "光模块订单进展：厂商上调 1.6T 订单指引，订单能见度提升")]
            return []

        res = agentic.agentic_retrieve("光模块订单进展；最大回撤是多少",
                                       retrieve_fn=fake)
        self.assertGreaterEqual(res.hops, 2)
        self.assertTrue(any("回撤" in q for q in res.queries))
        body = "\n".join(h.text for h in res.hits)
        self.assertIn("1.6T", body)
        self.assertIn("回撤", body)
        self.assertTrue(res.sufficient, res.reason)
        self.assertGreaterEqual(res.coverage, 0.45)

    def test_insufficient_when_coverage_low(self) -> None:
        def fake(q: str, top_k: int = 8) -> list[Hit]:
            return [_hit("c9", "宏观利率与汇率周报：美元指数震荡")]

        res = agentic.agentic_retrieve("光模块订单进展；最大回撤是多少",
                                       retrieve_fn=fake)
        self.assertTrue(res.hits)
        self.assertFalse(res.sufficient)
        self.assertIn("coverage", res.reason)

    def test_no_hits(self) -> None:
        res = agentic.agentic_retrieve("光模块订单进展；回撤",
                                       retrieve_fn=lambda q, top_k=8: [])
        self.assertEqual(res.hits, [])
        self.assertFalse(res.sufficient)
        self.assertEqual(res.reason, "no_hits")


class SearchToolAgenticTests(unittest.TestCase):
    def test_payload_exposes_agentic_fields(self) -> None:
        from app.rag.agentic import AgenticResult
        res = AgenticResult(
            query="光模块进展；回撤", hits=[_hit("c1", "光模块 1.6T 订单上调")],
            queries=["光模块进展；回撤", "最大回撤"], sub_questions=["光模块进展", "最大回撤"],
            hops=2, coverage=0.8, sufficient=True)
        with patch("app.rag.agentic.needs_multihop", return_value=True), \
             patch("app.rag.agentic.agentic_retrieve", return_value=res):
            r = tools.call("search_docs", {"query": "光模块进展；最大回撤", "top_k": 3})
        self.assertTrue(r.ok, r.error)
        self.assertEqual(r.data["hops"], 2)
        self.assertEqual(r.data["queries"], ["光模块进展；回撤", "最大回撤"])
        self.assertIs(r.data["sufficient"], True)
        self.assertEqual(r.data["count"], 1)

    def test_simple_query_keeps_week1_shape(self) -> None:
        r = tools.call("search_docs", {"query": "光模块 1.6T", "top_k": 2})
        self.assertTrue(r.ok, r.error)
        self.assertEqual(r.data["hops"], 1)
        self.assertIsNone(r.data["sufficient"])


# ── Day 10：证据不足时拒答 ─────────────────────────────────────────────
class NoEvidenceTests(unittest.TestCase):
    def test_all_search_insufficient_refuses(self) -> None:
        def runner(name, args, *, timeout_s, run_id, session_id):
            return ToolResult("search_docs", True, data={
                "query": "光模块进展；资本开支", "count": 1, "truncated": False,
                "hits": [{"chunk_id": "c1", "doc_id": "1", "title": "无关材料",
                          "doc_type": "news", "page": 0, "published_at": "",
                          "score": 0.5, "snippet": "宏观利率周报", "url": ""}],
                "queries": ["光模块进展；资本开支", "资本开支"],
                "sub_questions": ["光模块进展", "资本开支"],
                "hops": 2, "coverage": 0.2, "sufficient": False,
                "reason": "coverage 0.20 < 0.45"})

        out = loop.run("光模块进展；资本开支", planner=RulePlanner(),
                       tool_runner=runner,
                       answer_fn=lambda q, m: self.fail("证据不足时不应调用模型"))
        self.assertEqual(out["status"], "done")
        self.assertIn("没有检索到足够的证据", out["answer"])
        self.assertEqual(out["context"]["sufficient"], False)
        self.assertEqual(out["context"]["rounds"], 2)
        kinds = [(s["kind"], s["name"]) for s in out["steps"]]
        self.assertIn(("observation", "evidence"), kinds)

    def test_numeric_observation_bypasses_refusal(self) -> None:
        def runner(name, args, *, timeout_s, run_id, session_id):
            if name == "search_docs":
                return ToolResult("search_docs", True, data={
                    "query": "q", "count": 0, "truncated": False, "hits": [],
                    "queries": ["q"], "sub_questions": ["q"], "hops": 1,
                    "coverage": 0.1, "sufficient": False, "reason": "coverage"})
            return ToolResult("query_duckdb", True, data={
                "columns": ["total_return_pct"], "rows": [[12.3]],
                "row_count": 1, "truncated": False, "sql": "select 1"})

        plan = Plan("mixed", [ToolCall("search_docs", {"query": "q"}),
                              ToolCall("query_duckdb", {"sql": "select 1",
                                                        "limit": 5})], planner="rule")
        out = loop.run("q", planner=_PlannerStub(plan), tool_runner=runner,
                       answer_fn=lambda q, m: "有数值，按数值回答")
        self.assertEqual(out["answer"], "有数值，按数值回答")


class _PlannerStub:
    def __init__(self, plan: Plan) -> None:
        self.plan_obj = plan
        self.name = plan.planner

    def plan(self, question, history=None):
        return self.plan_obj


# ── Day 11：memory 去重 / 冲突 / 过期 / 软删 ───────────────────────────
class MemoryTests(unittest.TestCase):
    def test_same_value_merges(self) -> None:
        a = meta.add_memory("session", "m-merge", "风险偏好", "保守型", confidence=0.6)
        self.assertEqual(a["status"], "active")
        b = meta.add_memory("session", "m-merge", "风险偏好", "保守型", confidence=0.9)
        self.assertEqual(b["status"], "existing")
        rows = meta.list_memories("session", "m-merge")
        self.assertEqual(len(rows), 1)
        self.assertGreaterEqual(rows[0]["confidence"], 0.9)

    def test_conflict_does_not_overwrite(self) -> None:
        old = meta.add_memory("session", "m-conf", "关注行业", "光模块")
        new = meta.add_memory("session", "m-conf", "关注行业", "半导体")
        self.assertEqual(new["status"], "conflicted")
        self.assertEqual(new["conflict_with"], old["id"])
        active = meta.list_memories("session", "m-conf")
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["value"], "光模块")
        self.assertEqual(meta.get_memory(new["id"])["status"], "conflicted")

    def test_resolve_keep_new_supersedes_old(self) -> None:
        meta.add_memory("session", "m-keep", "仓位上限", "20%")
        new = meta.add_memory("session", "m-keep", "仓位上限", "30%")
        before = meta.memory_stats().get("superseded", 0)
        self.assertTrue(meta.resolve_memory(new["id"], keep=True))
        active = meta.list_memories("session", "m-keep")
        self.assertEqual([r["value"] for r in active], ["30%"])
        self.assertEqual(meta.memory_stats().get("superseded", 0), before + 1)

    def test_resolve_drop_new_keeps_old(self) -> None:
        meta.add_memory("session", "m-drop", "基准", "沪深300")
        new = meta.add_memory("session", "m-drop", "基准", "中证500")
        self.assertTrue(meta.resolve_memory(new["id"], keep=False))
        active = meta.list_memories("session", "m-drop")
        self.assertEqual([r["value"] for r in active], ["沪深300"])

    def test_expire(self) -> None:
        row = meta.add_memory("session", "m-exp", "临时口径", "含分红", ttl_days=1)
        with meta.conn() as c:
            c.execute("update memories set expires_at=datetime('now','-1 hour')"
                      " where id=?", (row["id"],))
        self.assertGreaterEqual(meta.expire_memories(), 1)
        self.assertEqual(meta.get_memory(row["id"])["status"], "expired")
        self.assertFalse(any(r["id"] == row["id"]
                             for r in meta.list_memories("session", "m-exp")))

    def test_delete_is_soft(self) -> None:
        row = meta.add_memory("session", "m-del", "关注指数", "科创50")
        self.assertTrue(meta.delete_memory(row["id"]))
        self.assertFalse(meta.delete_memory(row["id"]))     # 不重复计数
        self.assertEqual(meta.get_memory(row["id"])["status"], "deleted")
        self.assertFalse(any(r["id"] == row["id"]
                             for r in meta.list_memories("session", "m-del")))

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            meta.add_memory("session", "m-bad", "  ", "x")

    def test_memory_block_reads_session_and_project(self) -> None:
        meta.add_memory("session", "s-memory-block", "语气", "简洁直接")
        meta.add_memory("project", "", "口径", "收益按复权计算")
        block = loop._memory_block("s-memory-block")
        self.assertIn("语气", block)
        self.assertIn("简洁直接", block)
        self.assertIn("口径", block)
        self.assertIn("复权", block)


if __name__ == "__main__":
    unittest.main(verbosity=2)
