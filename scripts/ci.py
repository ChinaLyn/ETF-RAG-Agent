#!/usr/bin/env python3
"""Day 29 CI 流水线：lint → schema → unit → eval gate → live smoke。

默认在容器内跑（有 api/worker 在线时 smoke 才会过）：

    docker compose exec -e PYTHONPATH=/app api python scripts/ci.py

只跑部分阶段：

    docker compose exec -e PYTHONPATH=/app api python scripts/ci.py \
        --stages lint,schema,unit,eval
    # 发布后的冒烟（宿主机触发，容器内执行）
    docker compose exec -e PYTHONPATH=/app api python scripts/ci.py --stages smoke

退出码：0 全过；2 eval 门禁回退（阻止发布）；1 其他失败。

所有阶段用临时 META_DB / DATA_DIR（`/tmp/rag-ci-*`），不碰 data/meta.db；
eval gate 复用 `scripts/eval_week4.py --compare --gate`（回退 >2% 即退出码 2）。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALL_STAGES = ("lint", "schema", "unit", "eval", "smoke")

# 离线单测（容器内跑，全部用临时库；live 相关放 smoke/--deep）
SUITES = (
    ("tests/smoke_ingest.py", 300),
    ("tests/test_agent_week1.py", 600),
    ("tests/test_week2.py", 600),
    ("tests/test_mcp_week2.py", 600),
    ("tests/test_week4_durable.py", 600),
    ("tests/test_week4_security.py", 600),
    ("tests/test_week4_redteam.py", 300),
    ("tests/test_week4_tracing.py", 300),
    ("tests/test_week4_trajectory.py", 300),
    ("tests/test_week4_eval.py", 300),
    ("tests/test_week5_ollama.py", 300),
    ("tests/test_market_sync.py", 300),
    ("tests/test_agent_events.py", 300),
)
LIVE_SUITES = (
    "tests/test_week3_graph.py",
    "tests/test_week3_multi.py",
    "tests/test_healthz_degraded.py",
)


def env_with(tmp: Path, *, meta_db: Path | None = None) -> dict:
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": str(ROOT),
        "META_DB": str(meta_db or (tmp / "ci-meta.db")),
        "DATA_DIR": str(tmp / "data"),
        "STORE": "memory",
        "EMBED_PROVIDER": "hash",
        # 离线套件不依赖宿主机 Ollama：默认全云端 + 视觉关闭；相关用例自行 patch
        "LLM_MODE": "cloud",
        "VISION_ENABLED": "0",
    })
    return env


def run(cmd: list[str], *, env: dict, timeout: int, title: str) -> None:
    shown = " ".join(c if len(c) <= 120 else f"<{len(c)} chars>" for c in cmd)
    print(f"  $ {shown}")
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True,
                          text=True, timeout=timeout)
    dur = time.time() - t0
    if proc.returncode != 0:
        tail = (proc.stdout or "")[-3000:] + (proc.stderr or "")[-5000:]
        raise RuntimeError(f"{title} 失败（rc={proc.returncode}, {dur:.1f}s）\n{tail}")
    print(f"  PASS {title}（{dur:.1f}s）")


# ── 阶段 1：语法/导入 ──────────────────────────────────────────────────
def stage_lint(tmp: Path) -> None:
    print("[lint] compileall + 关键模块导入")
    run([sys.executable, "-m", "compileall", "-q", "app", "scripts", "tests"],
        env=env_with(tmp), timeout=300, title="compileall")
    run([sys.executable, "-c",
         "import app.api.server, app.agent.loop, scripts.worker"],
        env=env_with(tmp), timeout=300, title="import app/scripts")


# ── 阶段 2：schema 迁移（老 jobs 表 → 新列/索引）───────────────────────
_LEGACY = """
import os, sqlite3
from app.ingest import meta
meta.init_db()
con = sqlite3.connect(os.environ["META_DB"])
cols = {r[1] for r in con.execute("pragma table_info(jobs)")}
need = {"idem_key", "payload", "result", "run_after", "heartbeat_at"}
assert not (need - cols), f"缺少列: {need - cols}"
idx = {r[0] for r in con.execute("select name from sqlite_master where type='index'")}
assert {"uq_jobs_idem", "ix_jobs_ready"} <= idx, sorted(idx)
tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
assert {"reports", "report_assets", "report_citations"} <= tables
con.execute("insert into jobs (kind, ref_id, ref_table, status, idem_key) "
            "values ('extract', 1, 'documents', 'queued', 'ci-k1')")
try:
    con.execute("insert into jobs (kind, ref_id, ref_table, status, idem_key) "
                "values ('extract', 2, 'documents', 'queued', 'ci-k1')")
    raise SystemExit("幂等索引未生效：重复 idem_key 未被拒绝")
except sqlite3.IntegrityError:
    pass
con.rollback()
print("schema OK:", sorted(need))
"""


def stage_schema(tmp: Path) -> None:
    print("[schema] 模拟 Day 27 老库升级 + 幂等索引")
    legacy = tmp / "legacy.db"
    con = sqlite3.connect(legacy)
    con.execute("""create table jobs (
        id integer primary key, kind text not null,
        ref_id integer not null default 0, ref_table text not null default 'documents',
        stage text default '', status text not null default 'queued',
        attempt integer default 0, priority integer default 0, error text default '',
        latency_ms integer default 0, created_at text default (datetime('now')),
        started_at text, finished_at text)""")
    con.commit()
    con.close()
    run([sys.executable, "-c", _LEGACY], env=env_with(tmp, meta_db=legacy),
        timeout=120, title="legacy jobs 迁移")
    fresh = tmp / "fresh.db"
    run([sys.executable, "-c", _LEGACY], env=env_with(tmp, meta_db=fresh),
        timeout=120, title="全新库初始化")


# ── 阶段 3：离线单测 ───────────────────────────────────────────────────
def stage_unit(tmp: Path) -> None:
    print(f"[unit] {len(SUITES)} 个套件（临时库，memory/hash）")
    for i, (path, timeout) in enumerate(SUITES, 1):
        run([sys.executable, path],
            env=env_with(tmp, meta_db=tmp / f"unit-{i}.db"),
            timeout=timeout, title=path)


# ── 阶段 4：eval 门禁 ─────────────────────────────────────────────────
class GateRegression(RuntimeError):
    """eval 门禁回退：单独用退出码 2，方便发布脚本识别。"""


def stage_eval(tmp: Path, out: Path) -> None:
    print("[eval] 46 条离线评估 + 基线对比（回退 >2% → 退出码 2）")
    cmd = [sys.executable, "scripts/eval_week4.py",
           "--compare", "data/eval/week4_baseline.json", "--gate",
           "--out", str(out)]
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env_with(tmp),
                          capture_output=True, text=True, timeout=600)
    print((proc.stdout or "")[-2500:])
    if proc.returncode == 2:
        raise GateRegression("eval 指标回退超过容差，阻止发布")
    if proc.returncode != 0:
        raise RuntimeError(f"eval 失败（rc={proc.returncode}）："
                           f"{(proc.stderr or '')[-2000:]}")
    print("  PASS eval gate")


# ── 阶段 5：在线冒烟（健康检查 + 队列回环）────────────────────────────
def http(base: str, path: str, *, method: str = "GET", body: dict | None = None,
         timeout: float = 5) -> tuple[int, str]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def _check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f"：{detail}" if detail else ""))
    if not ok:
        raise RuntimeError(f"冒烟失败：{name} {detail}")


def stage_smoke(tmp: Path, base: str, *, queue: bool = True,
                deep: bool = False) -> None:
    print(f"[smoke] {base}")
    code, body = http(base, "/healthz")
    _check("healthz=200", code == 200, f"{code} {body[:120]}")
    code, body = http(base, "/readyz")
    _check("readyz 可读（200/degraded 503）", code in (200, 503), f"{code} {body[:160]}")
    code, body = http(base, "/jobs?limit=1")
    ok = code == 200 and "stats" in json.loads(body or "{}")
    _check("jobs 列表", ok, f"{code}")
    code, _ = http(base, "/traces/ui")
    _check("trace 面板", code == 200, str(code))

    if queue:
        key = f"ci-smoke-{int(time.time())}"
        code, body = http(base, "/eval/jobs", method="POST",
                          body={"limit": 1, "idem_key": key})
        _check("评估任务入队", code == 200, f"{code} {body[:160]}")
        jid = json.loads(body)["job_id"]
        deadline = time.time() + 120
        status, detail = "", ""
        while time.time() < deadline:
            code, body = http(base, f"/jobs/{jid}")
            job = json.loads(body or "{}")
            status = job.get("status", "")
            detail = job.get("error") or job.get("result") or ""
            if status in ("done", "failed"):
                break
            time.sleep(2)
        _check(f"队列回环 job#{jid}", status == "done", f"{status} {detail}")

    if deep:
        print("[smoke] --deep：Week 3 在线回归")
        for path in LIVE_SUITES:
            run([sys.executable, path], env=env_with(tmp), timeout=600, title=path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Day 29 CI 流水线")
    ap.add_argument("--stages", default=",".join(ALL_STAGES),
                    help=f"逗号分隔，可选 {','.join(ALL_STAGES)}")
    ap.add_argument("--live", default="http://127.0.0.1:8010")
    ap.add_argument("--no-queue", action="store_true", help="冒烟跳过队列回环")
    ap.add_argument("--deep", action="store_true", help="冒烟附带 Week 3 在线回归")
    ap.add_argument("--out", default=str(ROOT / "data/eval/week4_ci.json"))
    ap.add_argument("--keep-tmp", action="store_true")
    args = ap.parse_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    bad = [s for s in stages if s not in ALL_STAGES]
    if bad:
        raise SystemExit(f"未知阶段：{bad}，可选 {ALL_STAGES}")

    tmp = Path(tempfile.mkdtemp(prefix="rag-ci-"))
    t0 = time.time()
    print(f"ci stages={stages} tmp={tmp}")
    try:
        if "lint" in stages:
            stage_lint(tmp)
        if "schema" in stages:
            stage_schema(tmp)
        if "unit" in stages:
            stage_unit(tmp)
        if "eval" in stages:
            stage_eval(tmp, Path(args.out))
        if "smoke" in stages:
            stage_smoke(tmp, args.live.rstrip("/"), queue=not args.no_queue,
                        deep=args.deep)
    except GateRegression as e:
        print(f"\nCI FAILED（eval gate）：{e}")
        return 2
    except RuntimeError as e:
        print(f"\nCI FAILED：{e}")
        return 1
    finally:
        if not args.keep_tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nCI PASS（{len(stages)} 阶段，{time.time() - t0:.1f}s，"
          f"eval -> {args.out}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
