#!/usr/bin/env python3
"""Week 5：本地 Ollama 双后端 + 视觉抽取回归。

覆盖：
* auto 路由：JSON/规划/长 prompt 走云端，短问答走本地；
* 本地失败按 LLM_FALLBACK_CLOUD 回退云端，trace 记 fallback；
* thinking 变体只返回 reasoning 时给出可诊断报错；
* 本地推理（billing=local）成本为 0；
* VISION_API=ollama 的端点归一化；
* 图片走 VLM、扫描 PDF 渲染逐页读图、视觉关闭时明确报错。
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app import trace
from app.agent import llm
from app.config import settings
from app.extract import text as extract_text
from app.extract import vlm
from app.extract.text import UnsupportedFile, extract


class RouteTests(unittest.TestCase):
    def test_auto_routes_structured_to_cloud(self) -> None:
        with mock.patch.object(llm.settings, "llm_mode", "auto"):
            for task in ("planner", "multi", "numeric", "coding"):
                self.assertEqual(llm.pick_backend(task, [{"role": "user", "content": "hi"}]).name,
                                 "cloud", task)
            self.assertEqual(llm.pick_backend(
                "chat", [{"role": "user", "content": "hi"}],
                response_format={"type": "json_object"}).name, "cloud")

    def test_auto_routes_short_prompt_local(self) -> None:
        with mock.patch.object(llm.settings, "llm_mode", "auto"):
            b = llm.pick_backend("chat", [{"role": "user", "content": "你好"}])
        self.assertEqual(b.name, "local")
        self.assertEqual(b.model, settings.local_llm_model)

    def test_auto_routes_long_prompt_cloud(self) -> None:
        long_msg = [{"role": "user", "content": "x" * (settings.llm_local_max_chars + 1)}]
        with mock.patch.object(llm.settings, "llm_mode", "auto"):
            self.assertEqual(llm.pick_backend("answer", long_msg).name, "cloud")

    def test_cloud_mode_always_cloud(self) -> None:
        with mock.patch.object(llm.settings, "llm_mode", "cloud"):
            self.assertEqual(llm.pick_backend("chat", [{"role": "user", "content": "hi"}]).name,
                             "cloud")


class FallbackTests(unittest.TestCase):
    def test_local_failure_falls_back_to_cloud(self) -> None:
        seen = []

        def fake_call(backend, *args, **kwargs):
            seen.append(backend.name)
            if backend.name == "local":
                raise llm.LLMError("connect refused")
            return "cloud answer", {"prompt_tokens": 10, "completion_tokens": 2}

        with mock.patch.object(llm.settings, "llm_mode", "auto"), \
                mock.patch.object(llm.settings, "llm_fallback_cloud", True), \
                mock.patch.object(llm.settings, "trace_enabled", False), \
                mock.patch.object(llm, "_call", side_effect=fake_call):
            text, usage = llm.chat_full([{"role": "user", "content": "hi"}])
        self.assertEqual(text, "cloud answer")
        self.assertEqual(usage["prompt_tokens"], 10)
        self.assertEqual(seen, ["local", "cloud"])

    def test_cloud_mode_does_not_fallback(self) -> None:
        with mock.patch.object(llm.settings, "llm_mode", "cloud"), \
                mock.patch.object(llm.settings, "trace_enabled", False), \
                mock.patch.object(llm, "_call", side_effect=llm.LLMError("boom")):
            with self.assertRaises(llm.LLMError):
                llm.chat_full([{"role": "user", "content": "hi"}])

    def test_thinking_only_response_is_diagnosable(self) -> None:
        backend = llm.Backend("local", "http://x", "k", "qwen3-vl:8b", 1)
        data = {"choices": [{"message": {"content": "", "reasoning_content": "想了很久"}}]}
        with self.assertRaises(llm.LLMError) as cm:
            llm._content(data, backend)
        self.assertIn("instruct", str(cm.exception))


class TraceCostTests(unittest.TestCase):
    def test_local_billing_is_free(self) -> None:
        sp = trace.Span(trace_id="t", span_id="s", parent_id="", name="llm.chat",
                        kind="llm", start_ms=0, tokens_in=10000, tokens_out=10000,
                        attrs={"billing": "local"})
        self.assertEqual(sp.price(), 0.0)

    def test_cloud_billing_uses_price(self) -> None:
        sp = trace.Span(trace_id="t", span_id="s", parent_id="", name="llm.chat",
                        kind="llm", start_ms=0, tokens_in=1_000_000, tokens_out=0,
                        attrs={"billing": "cloud"})
        self.assertAlmostEqual(sp.price(), settings.trace_price_in, places=6)


class VisionTests(unittest.TestCase):
    def test_ollama_endpoint_strips_v1(self) -> None:
        with mock.patch.object(vlm.settings, "vision_api", "ollama"), \
                mock.patch.object(vlm.settings, "vision_base", "http://host:11434/v1"):
            self.assertEqual(vlm._endpoint(), ("ollama", "http://host:11434/api/chat"))

    def test_image_uses_vlm_when_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "chart.png"
            p.write_bytes(b"fake-png")
            with mock.patch.object(extract_text.settings, "vision_enabled", True), \
                    mock.patch.object(extract_text.vlm, "describe_image",
                                      return_value="## 图表\n沪深300 +1.2%"):
                text, info = extract(p)
        self.assertIn("沪深300", text)
        self.assertEqual(info["media"], "image")
        self.assertTrue(info["extractor"].startswith("vlm:"))

    def test_image_rejected_when_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "chart.png"
            p.write_bytes(b"fake-png")
            with mock.patch.object(extract_text.settings, "vision_enabled", False):
                with self.assertRaises(UnsupportedFile) as cm:
                    extract(p)
        self.assertIn("VISION_ENABLED=1", str(cm.exception))

    def test_scanned_pdf_renders_pages_to_vlm(self) -> None:
        try:
            import fitz
        except ImportError:                                    # pragma: no cover
            self.skipTest("未安装 pymupdf")
        with tempfile.TemporaryDirectory() as d:
            pdf = Path(d) / "scan.pdf"
            doc = fitz.open()
            doc.new_page()
            doc.save(pdf)
            doc.close()
            with mock.patch.object(extract_text.settings, "vision_enabled", True), \
                    mock.patch.object(extract_text.settings, "vision_max_pages", 8), \
                    mock.patch.object(extract_text.vlm, "describe_image_bytes",
                                      return_value="扫描页文字"):
                text, info = extract(pdf)
        self.assertIn("扫描页文字", text)
        self.assertEqual(info["pages"], 1)
        self.assertEqual(info["extractor"], "vlm")

    def test_scanned_pdf_error_mentions_vision_switch(self) -> None:
        try:
            import fitz
        except ImportError:                                    # pragma: no cover
            self.skipTest("未安装 pymupdf")
        with tempfile.TemporaryDirectory() as d:
            pdf = Path(d) / "scan.pdf"
            doc = fitz.open()
            doc.new_page()
            doc.save(pdf)
            doc.close()
            with mock.patch.object(extract_text.settings, "vision_enabled", False):
                with self.assertRaises(UnsupportedFile) as cm:
                    extract(pdf)
        self.assertIn("VISION_ENABLED=1", str(cm.exception))


def main() -> int:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for case in (RouteTests, FallbackTests, TraceCostTests, VisionTests):
        suite.addTests(loader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    unittest.main()
