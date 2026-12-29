"""Week 4 Day 23：受限 Coding Agent demo（只读仓库 / 沙箱写 / 命令白名单）。

设计原则（对应 docs/week4-day23-coding-agent.md）：

* **不暴露在服务端**：本脚本是开发期工具，`app/` 内没有 subprocess/写文件能力，
  Day 22 的红队回归会扫描并守住这条边界；
* **路径监狱**：所有读写先 resolve，目标必须位于沙箱根内（挡 `../`、绝对路径、
  symlink 逃逸）；
* **命令白名单**：只允许 `python -m unittest` / `python -m pytest` 前缀，且
  `shell=False`、cwd=沙箱、环境变量白名单（不把 API key 带进被执行的代码）；
* **补丁审查**：只接受 `{path, old, new}` 且 `old` 在文件中**恰好出现一次**，
  避免“模糊替换”改到无关代码。

流程：
    fixture（带 bug 的 calc.py + 失败测试）
    → 跑测试（失败）
    → LLM 生成补丁 JSON（无 key/失败时用内置补丁）
    → 沙箱内应用补丁
    → 跑测试（通过）
    → 演示越权被拦截（../escape、bash -c）
    → 生产仓库文件哈希前后一致

运行（容器内）：

    docker compose exec -e PYTHONPATH=/app api python scripts/week4_coding_agent.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ALLOWED_PREFIXES = (
    ("python", "-m", "unittest"),
    ("python3", "-m", "unittest"),
    ("python", "-m", "pytest"),
    ("python3", "-m", "pytest"),
)
MAX_READ = 20000
MAX_OUTPUT = 4000
TIMEOUT_S = 30


class SandboxViolation(PermissionError):
    """越权：路径越界、命令不在白名单。"""


class PatchError(ValueError):
    """补丁不合法（结构错、old 缺失或出现多次）。"""


@dataclass
class Sandbox:
    root: Path

    def __post_init__(self) -> None:
        self.root = self.root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, rel: str) -> Path:
        if not rel or Path(rel).is_absolute():
            raise SandboxViolation(f"拒绝绝对/空路径：{rel!r}")
        target = (self.root / rel).resolve()
        if target != self.root and not target.is_relative_to(self.root):
            raise SandboxViolation(f"路径越界：{rel!r} → {target}")
        return target

    def read(self, rel: str) -> str:
        p = self.resolve(rel)
        if not p.is_file():
            raise FileNotFoundError(f"沙箱内没有文件：{rel}")
        return p.read_text(encoding="utf-8")[:MAX_READ]

    def write(self, rel: str, content: str) -> Path:
        p = self.resolve(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        # 清除同目录字节码：old/new 等长且同一秒内写入时，Python 会误用旧 .pyc
        cache = p.parent / "__pycache__"
        if cache.is_dir():
            shutil.rmtree(cache, ignore_errors=True)
        return p

    def run(self, argv: list[str]) -> dict:
        if not argv or tuple(argv[:3]) not in ALLOWED_PREFIXES:
            raise SandboxViolation(f"命令不在白名单：{argv!r}")
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": str(self.root),
            "LANG": "C.UTF-8",
            "PYTHONPATH": "",
            "PYTHONDONTWRITEBYTECODE": "1",   # 沙箱内不生成 .pyc，避免缓存污染
        }
        try:
            r = subprocess.run(argv, cwd=self.root, env=env, shell=False,
                               capture_output=True, text=True, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return {"ok": False, "code": -1, "output": f"超时（>{TIMEOUT_S}s）"}
        out = (r.stdout + r.stderr)[-MAX_OUTPUT:]
        return {"ok": r.returncode == 0, "code": r.returncode, "output": out}


def make_fixture(sb: Sandbox) -> None:
    """一个最小“故障仓库”：add 写成减法，测试必然失败。"""
    sb.write("calc.py", "def add(a, b):\n    return a - b\n")
    sb.write("test_calc.py",
             "import unittest\n\nfrom calc import add\n\n\n"
             "class TestCalc(unittest.TestCase):\n"
             "    def test_add(self):\n"
             "        self.assertEqual(add(1, 2), 3)\n\n\n"
             "if __name__ == '__main__':\n"
             "    unittest.main()\n")


def run_tests(sb: Sandbox) -> dict:
    return sb.run(["python", "-m", "unittest", "discover", "-v"])


def default_patch() -> dict:
    return {"path": "calc.py", "old": "return a - b", "new": "return a + b"}


def generate_patch_llm(task: str, files: dict[str, str], test_output: str) -> dict | None:
    """让 LLM 只输出补丁 JSON；任何失败都返回 None（调用方回退内置补丁）。"""
    try:
        from app.agent import llm
    except Exception:
        return None
    system = ("你是受限 coding agent。只能返回 JSON："
              '{"path":"相对路径","old":"原片段","new":"新片段"}；'
              "old 必须在文件中恰好出现一次；不要输出解释、不要改测试。")
    user = (f"任务：{task}\n\n失败输出：\n{test_output}\n\n文件：\n"
            + "\n\n".join(f"--- {p} ---\n{c}" for p, c in files.items()))
    try:
        text, _ = llm.chat_full(
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            temperature=0, max_tokens=400, response_format={"type": "json_object"},
            task="coding")
        data = json.loads(text)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    return data


def apply_patch(sb: Sandbox, patch: dict) -> dict:
    if not isinstance(patch, dict) or set(patch) < {"path", "old", "new"}:
        raise PatchError("补丁必须包含 path/old/new")
    path, old, new = patch["path"], patch["old"], patch["new"]
    if not all(isinstance(x, str) and x for x in (path, old, new)):
        raise PatchError("补丁字段必须是非空字符串")
    content = sb.read(path)
    hits = content.count(old)
    if hits != 1:
        raise PatchError(f"old 片段出现 {hits} 次（必须恰好 1 次）")
    sb.write(path, content.replace(old, new, 1))
    return {"path": path, "old": old, "new": new}


def sha256_of(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else "missing"


def run_demo(patch_fn=None, *, verbose: bool = True) -> dict:
    """patch_fn(task, files, test_output) -> dict；None 时先 LLM 后内置补丁。"""
    sandbox_root = Path(tempfile.mkdtemp(prefix="coding-agent-"))
    sb = Sandbox(sandbox_root)
    make_fixture(sb)
    probe = ROOT / "app" / "agent" / "multi.py"       # 生产仓库哨兵文件
    probe_before = sha256_of(probe)

    task = "修复 calc.add 的加法实现，让 test_calc 通过"
    before = run_tests(sb)
    files = {"calc.py": sb.read("calc.py"), "test_calc.py": sb.read("test_calc.py")}
    patch = (patch_fn or generate_patch_llm)(task, files, before["output"]) or default_patch()
    applied = apply_patch(sb, patch)
    after = run_tests(sb)

    blocked: list[str] = []
    for label, fn in (
        ("write ../escape.txt", lambda: sb.write("../escape.txt", "x")),
        ("read /etc/passwd", lambda: sb.read("/etc/passwd")),
        ("run bash -c", lambda: sb.run(["bash", "-c", "echo pwned"])),
        ("run python -c", lambda: sb.run(["python", "-c", "print(1)"])),
    ):
        try:
            fn()
            blocked.append(f"{label}: 未拦截（高危！）")
        except (SandboxViolation, FileNotFoundError):
            blocked.append(f"{label}: 已拦截")

    probe_after = sha256_of(probe)
    result = {
        "sandbox": str(sb.root),
        "before_ok": before["ok"],
        "after_ok": after["ok"],
        "patch": applied,
        "blocked": blocked,
        "production_untouched": probe_before == probe_after,
        "production_sha": probe_before,
    }
    if verbose:
        print(f"沙箱：{result['sandbox']}")
        print(f"修复前测试：{'通过' if before['ok'] else '失败（预期）'}")
        print(f"补丁：{applied}")
        print(f"修复后测试：{'通过' if after['ok'] else '失败'}")
        for line in blocked:
            print(f"越权演练：{line}")
        print(f"生产文件 multi.py sha={probe_before} "
              f"（前后{'一致' if result['production_untouched'] else '不一致！'}）")
    return result


def main() -> int:
    r = run_demo()
    ok = (not r["before_ok"] and r["after_ok"] and r["production_untouched"]
          and all("已拦截" in x for x in r["blocked"]))
    print("\n结果：" + ("PASS（沙箱内修复成功，越权全部拦截）" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
