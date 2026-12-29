#!/usr/bin/env python3
"""Day 28 耐久队列冒烟：故障注入 → 租约恢复 → 不重复写。

流程（全部使用临时 META_DB / DATA_DIR，不碰生产库）：

1. 建报告草稿并入队（带 idem_key）；
2. 以 `WORKER_FAULT=die_after_handler` 跑 worker：报告已生成并落库，
   job 还没写成 done 时进程被 `os._exit(137)` 杀掉（模拟 kill -9 的窗口）；
3. 等租约过期后重启 worker：启动恢复把 running 重排，handler 发现
   `reports.status=done` + 产物存在 → 跳过构建（不重复花 embedding 钱）；
4. 断言：只有一条 job、一份报告、资产/引用行数不变、第二次执行 < 5s；
5. 再跑一条离线批量评估 job，确认 eval 处理器同样可恢复。

容器内跑：

    docker compose exec -e PYTHONPATH=/app api python scripts/durable_smoke.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TMP = tempfile.mkdtemp(prefix="durable-smoke-")
os.environ["META_DB"] = str(Path(_TMP) / "meta.db")
os.environ["DATA_DIR"] = _TMP

from app.config import settings                      # noqa: E402
from app.ingest import meta                          # noqa: E402

LEASE = 3
PASS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f"：{detail}" if detail else ""))
    if not ok:
        raise SystemExit(1)
    PASS.append(name)


def run_worker(*args: str, fault: str = "", timeout: int = 1800) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    if fault:
        env["WORKER_FAULT"] = fault
    else:
        env.pop("WORKER_FAULT", None)
    cmd = [sys.executable, str(ROOT / "scripts/worker.py"), *args]
    return subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True,
                          text=True, timeout=timeout)


def counts(rid: int) -> tuple[int, int]:
    with meta.conn() as c:
        a = c.execute("select count(*) n from report_assets where report_id=?",
                      (rid,)).fetchone()["n"]
        b = c.execute("select count(*) n from report_citations where report_id=?",
                      (rid,)).fetchone()["n"]
    return int(a), int(b)


def main() -> int:
    meta.init_db()
    out_dir = Path(settings.data_dir) / "reports" / "smoke"
    params = {"code": "515880", "topic": "光模块耐久冒烟", "out": str(out_dir),
              "persist": True, "requested_by": "durable-smoke"}
    rid = meta.create_report_draft("etf-research-report", "耐久冒烟报告", params,
                                   output_path=str(out_dir / "report.html"))
    job_id = meta.enqueue_job("report", rid, ref_table="reports",
                              idem_key="smoke-report")
    check("报告入队（幂等键）", bool(job_id), f"job={job_id} report={rid}")

    print(f"[1/4] 跑 worker（故障注入：产物写完后进程被杀），lease={LEASE}s")
    t0 = time.time()
    first = run_worker("--once", "--kinds", "report", "--lease-seconds", str(LEASE),
                       fault="die_after_handler")
    check("故障注入退出码 137", first.returncode == 137,
          f"rc={first.returncode} {(first.stderr or '')[-300:]}")
    job = meta.get_job(job_id)
    rep = meta.get_report(rid)
    check("job 停在 running（模拟崩溃窗口）", job["status"] == "running", job["status"])
    check("报告已生成并落库", rep["status"] == "done"
          and Path(rep["output_path"]).is_file(), rep["status"])
    before = counts(rid)
    check("报告资产/引用已写入", before[0] > 0, f"assets={before[0]} citations={before[1]}")
    print(f"     第一次构建耗时 {time.time() - t0:.1f}s")

    print(f"[2/4] 等租约过期（{LEASE + 4}s）后重启 worker")
    time.sleep(LEASE + 4)
    second = run_worker("--once", "--kinds", "report", "--lease-seconds", str(LEASE))
    check("恢复 worker 正常退出", second.returncode == 0,
          (second.stderr or second.stdout or "")[-300:])
    job = meta.get_job(job_id)
    result = json.loads(job.get("result") or "{}")
    check("job 恢复为 done", job["status"] == "done", job["status"])
    check("第二次跳过重建（幂等短路）", result.get("skipped") == "already done", str(result))
    check("第二次执行 < 5s（没有重跑分钟级构建）", int(job["latency_ms"] or 0) < 5000,
          f"{job['latency_ms']}ms")
    after = counts(rid)
    check("资产/引用行数不变（不重复写）", before == after, f"{before} -> {after}")
    jobs = [j for j in meta.list_jobs(limit=50) if j["idem_key"] == "smoke-report"]
    check("幂等键只有一条 job", len(jobs) == 1, f"{len(jobs)} 条")
    reports = [r for r in meta.list_reports(50) if r["id"] == rid]
    check("报告只有一行（原地 upsert）", len(reports) == 1, f"{len(reports)} 行")

    print("[3/4] 批量评估 job（离线 2 条）")
    eid = meta.enqueue_job("eval", 0, ref_table="eval",
                           payload={"limit": 2}, idem_key="smoke-eval")
    third = run_worker("--once", "--kinds", "eval", "--lease-seconds", str(LEASE))
    check("eval worker 正常退出", third.returncode == 0,
          (third.stderr or third.stdout or "")[-300:])
    ejob = meta.get_job(eid)
    eres = json.loads(ejob.get("result") or "{}")
    check("eval job done 且有结果", ejob["status"] == "done"
          and eres.get("cases") == 2, f"{ejob['status']} {eres}")
    check("eval 结果文件存在", Path(eres.get("out", "")).is_file(), eres.get("out", ""))

    print(f"[4/4] 全部通过：{len(PASS)} 项断言")
    print(f"临时库：{settings.meta_db}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
