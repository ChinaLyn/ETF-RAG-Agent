#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Week 4 Day 23：受限 Coding Agent 回归。

覆盖：
1. 路径监狱：`../`、绝对路径、symlink 逃逸、空路径全部拒绝；
2. 命令白名单：bash / python -c 拒绝，unittest 放行；子进程环境不携带 API key；
3. 补丁审查：old 必须恰好出现一次；
4. 端到端：沙箱内修复失败测试，生产仓库文件哈希前后一致。

容器内直接跑：

    docker compose exec -e PYTHONPATH=/app api python tests/test_week4_coding_agent.py
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = ROOT / "scripts" / "week4_coding_agent.py"
_spec = importlib.util.spec_from_file_location("week4_coding_agent", _SCRIPT)
coding = importlib.util.module_from_spec(_spec)
sys.modules["week4_coding_agent"] = coding   # dataclass 需要模块已注册
_spec.loader.exec_module(coding)


class SandboxPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="coding-test-"))
        self.sb = coding.Sandbox(self.root)

    def test_escape_paths_rejected(self) -> None:
        for rel in ("../escape.txt", "../../etc/passwd", "/etc/passwd", ""):
            with self.assertRaises(coding.SandboxViolation, msg=f"未拒绝：{rel!r}"):
                self.sb.resolve(rel)

    def test_symlink_escape_rejected(self) -> None:
        link = self.root / "etclink"
        os.symlink("/etc", link)
        with self.assertRaises(coding.SandboxViolation):
            self.sb.read("etclink/passwd")

    def test_roundtrip(self) -> None:
        self.sb.write("a/b.txt", "hello")
        self.assertEqual(self.sb.read("a/b.txt"), "hello")


class SandboxCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sb = coding.Sandbox(Path(tempfile.mkdtemp(prefix="coding-cmd-")))

    def test_disallowed_commands(self) -> None:
        for argv in (["bash", "-c", "echo pwned"],
                     ["python", "-c", "print(1)"],
                     ["rm", "-rf", "/"],
                     []):
            with self.assertRaises(coding.SandboxViolation, msg=f"未拒绝：{argv}"):
                self.sb.run(argv)

    def test_env_is_sanitized(self) -> None:
        self.sb.write("test_env.py",
                      "import os, unittest\n\n\n"
                      "class T(unittest.TestCase):\n"
                      "    def test_no_key(self):\n"
                      "        self.assertNotIn('DEEPSEEK_API_KEY', os.environ)\n"
                      "        self.assertNotIn('DASHSCOPE_API_KEY', os.environ)\n")
        r = self.sb.run(["python", "-m", "unittest", "test_env", "-v"])
        self.assertTrue(r["ok"], r["output"])

    def test_unittest_allowed(self) -> None:
        self.sb.write("test_ok.py",
                      "import unittest\n\n\n"
                      "class T(unittest.TestCase):\n"
                      "    def test_ok(self):\n"
                      "        self.assertTrue(True)\n")
        self.assertTrue(self.sb.run(["python", "-m", "unittest", "test_ok"])["ok"])


class PatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sb = coding.Sandbox(Path(tempfile.mkdtemp(prefix="coding-patch-")))

    def test_requires_exactly_one_occurrence(self) -> None:
        self.sb.write("m.py", "x = 1\nx = 1\n")
        with self.assertRaises(coding.PatchError):
            coding.apply_patch(self.sb, {"path": "m.py", "old": "x = 1", "new": "x = 2"})
        with self.assertRaises(coding.PatchError):
            coding.apply_patch(self.sb, {"path": "m.py", "old": "not found", "new": "y"})

    def test_apply_success(self) -> None:
        self.sb.write("m.py", "x = 1\n")
        coding.apply_patch(self.sb, {"path": "m.py", "old": "x = 1", "new": "x = 2"})
        self.assertEqual(self.sb.read("m.py"), "x = 2\n")

    def test_bad_structure(self) -> None:
        for patch in ({}, {"path": "a"}, {"path": "", "old": "a", "new": "b"}):
            with self.assertRaises(coding.PatchError, msg=str(patch)):
                coding.apply_patch(self.sb, patch)


class DemoEndToEndTests(unittest.TestCase):
    def test_demo_fixes_failing_test_in_sandbox(self) -> None:
        seen: dict = {}

        def fake_patch(task, files, output):
            seen["task"] = task
            seen["has_output"] = bool(output)
            return {"path": "calc.py", "old": "return a - b", "new": "return a + b"}

        r = coding.run_demo(patch_fn=fake_patch, verbose=False)
        self.assertFalse(r["before_ok"], "fixture 应当先失败")
        self.assertTrue(r["after_ok"], "补丁后应通过")
        self.assertTrue(r["production_untouched"])
        self.assertTrue(all("已拦截" in x for x in r["blocked"]), r["blocked"])
        self.assertTrue(seen["has_output"])

    def test_llm_failure_falls_back_to_builtin_patch(self) -> None:
        r = coding.run_demo(patch_fn=lambda *_: None, verbose=False)
        self.assertTrue(r["after_ok"])
        self.assertEqual(r["patch"]["old"], "return a - b")


def main() -> int:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for case in (SandboxPathTests, SandboxCommandTests, PatchTests,
                 DemoEndToEndTests):
        suite.addTests(loader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
