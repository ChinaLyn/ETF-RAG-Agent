#!/usr/bin/env python3
"""worker：常驻进程，消费 jobs 队列（Day 28 起含长任务）。

四类任务（`--kinds` 可只开子集，冒烟/排障用）：

* `extract` —— 上传件抽正文（PDF 解析等）；
* `index`   —— 单篇重建索引；
* `report`  —— 研报生成（分钟级，子进程跑 `scripts/report/build_report.py`）；
* `eval`    —— 批量评估（离线 46 条，零 LLM 成本）。

耐久语义：

* **幂等**：任务可带 `idem_key`，同一业务请求永远只有一条 job；report 产物
  `status=done` 且文件存在时直接跳过（kill 后重跑不会重复花 embedding 钱）；
  `build_report.py --report-id` 原地更新报告，先删旧资产/引用再插，不重复写。
* **租约**：claim 记 `heartbeat_at`，长任务执行期间每 5s 续租；worker 被
  `kill -9` 后心跳停止，重启时 `reap_stale_jobs` 把过期 running 任务重排。
* **重试/死信**：失败按 `5 * 2^n` 秒退避回 queued，超过 `--max-attempt` 进
  failed（死信），可人工 `POST /jobs/{id}/retry` 重投。
* **优雅退出**：SIGTERM 终止当前子进程后退出，任务留给下一次租约恢复；
  连续处理 50 条后回到主循环，避免采集任务被饿死。

故障注入：`WORKER_FAULT=die_after_handler` 在 handler 成功返回后直接
`os._exit(137)`，模拟「产物已写、job 还没落终态」时进程被杀（冒烟脚本用）。
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import security                             # noqa: E402
from app.config import settings                      # noqa: E402
from app.ingest import collector, indexer, market_sync, meta, text_sources, upload  # noqa: E402

TICK = float(os.environ.get("WORKER_INTERVAL", "15"))
COLLECT_EVERY = float(os.environ.get("WORKER_COLLECT_INTERVAL", "300"))
MARKET_EVERY = float(os.environ.get("WORKER_MARKET_INTERVAL", "1800"))
COMPENSATE_EVERY = float(os.environ.get("WORKER_COMPENSATE_INTERVAL", "120"))
COLLECT_LIMIT = int(os.environ.get("WORKER_COLLECT_LIMIT", "20"))
COMPENSATE_LIMIT = int(os.environ.get("WORKER_COMPENSATE_LIMIT", "200"))
LEASE = float(os.environ.get("WORKER_LEASE_SECONDS", "120"))
MAX_ATTEMPT = int(os.environ.get("WORKER_MAX_ATTEMPT", "3"))
FAULT = os.environ.get("WORKER_FAULT", "").strip()

_STOP = False


class WorkerStop(RuntimeError):
    """收到退出信号：当前任务不落终态，交给租约恢复。"""


def log(msg: str) -> None:
    print(f"[worker {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _graceful(signum, _frame) -> None:
    global _STOP
    _STOP = True
    log(f"收到信号 {signum}，当前任务结束后退出")


def _run_cmd(cmd: list[str], job_id: int) -> str:
    """跑子进程，期间定时续租；SIGTERM 时终止子进程。"""
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(5):
            try:
                if _STOP:
                    proc.terminate()
                else:
                    meta.heartbeat_job(job_id)
            except Exception:                  # 续租失败不打断业务，租约兜底
                pass

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        out, err = proc.communicate()
    finally:
        stop.set()
        thread.join(timeout=1)
    if _STOP:
        raise WorkerStop(f"子进程已终止：{' '.join(cmd[:2])}")
    if proc.returncode != 0:
        tail = " / ".join((err or out or "").strip().splitlines()[-8:])
        raise RuntimeError(f"子进程退出码 {proc.returncode}: {tail[-800:]}")
    return out or ""


# ── 四类任务 ───────────────────────────────────────────────────────────
def run_extract(job: dict) -> dict:
    return {"result": upload.process_extract(int(job["ref_id"]))}


def run_index(job: dict) -> dict:
    return {"result": indexer.reindex_document(int(job["ref_id"]))}


def run_report(job: dict) -> dict:
    """研报生成：done + 产物存在 → 跳过（幂等短路，不重复耗 embedding）。"""
    rid = int(job["ref_id"])
    rep = meta.get_report(rid)
    if not rep:
        raise ValueError(f"report {rid} 不存在")
    params = json.loads(rep.get("params") or "{}")
    out_raw = str(params.get("out") or "").strip()
    if not out_raw and rep.get("output_path"):
        parent = Path(str(rep["output_path"])).parent.as_posix()
        out_raw = "" if parent in ("", ".") else parent
    if not out_raw:
        raise ValueError(f"report {rid} 缺输出目录（params.out 与 output_path 都为空）")
    out_dir = security.safe_report_dir(out_raw)
    html_path = out_dir / "report.html"
    if rep.get("status") == "done" and html_path.is_file():
        return {"skipped": "already done", "report_id": rid, "output": str(html_path)}
    code = str(params.get("code") or "").strip()
    if not code:
        raise ValueError(f"report {rid} 的 params 缺 code")
    topic = str(params.get("topic") or "")
    meta.update_report_status(rid, "running")
    cmd = [sys.executable, str(ROOT / "scripts/report/build_report.py"),
           "--code", code, "--topic", topic, "--out", str(out_dir),
           "--persist", "--report-id", str(rid)]
    try:
        _run_cmd(cmd, int(job["id"]))
        meta.update_report_status(rid, "done", output_path=str(html_path))
    except WorkerStop:
        raise
    except Exception as e:
        meta.update_report_status(rid, "error", error=f"{type(e).__name__}: {e}")
        raise
    return {"report_id": rid, "output": str(html_path)}


def run_eval(job: dict) -> dict:
    """批量评估（离线）：输出固定为 data/eval/jobs/job-{id}.json，重跑覆盖。"""
    payload = json.loads(job.get("payload") or "{}")
    limit = int(payload.get("limit") or 0)
    out = Path(settings.data_dir) / "eval" / "jobs" / f"job-{int(job['id'])}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "scripts/eval_week4.py"), "--out", str(out)]
    if limit > 0:
        cmd += ["--limit", str(limit)]
    _run_cmd(cmd, int(job["id"]))
    data = json.loads(out.read_text(encoding="utf-8"))
    offline = data.get("offline") or {}
    return {"out": str(out), "cases": data.get("cases"), "mode": data.get("mode"),
            "case_pass": offline.get("case_pass")}


KINDS = {
    "extract": run_extract,
    "index": run_index,
    "report": run_report,
    "eval": run_eval,
}


# ── 调度 ───────────────────────────────────────────────────────────────
def run_job(kind: str, handler) -> bool:
    """取一条任务并执行。返回 True 表示干过活（可以立刻再来一轮）。"""
    job = meta.claim_job(kind)
    if not job:
        return False
    t0 = time.time()
    attempt = int(job.get("attempt") or 0) + 1
    try:
        res = handler(job)
        if FAULT == "die_after_handler":
            log(f"{kind}#{job['id']} 故障注入：handler 完成后直接退出（模拟 kill -9）")
            os._exit(137)
        meta.finish_job(job["id"], "done",
                        latency_ms=int((time.time() - t0) * 1000), result=res)
        log(f"{kind}#{job['id']} ref={job['ref_id']} done {res}")
    except WorkerStop as e:
        log(f"{kind}#{job['id']} 中断：{e}（等租约恢复）")
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        latency = int((time.time() - t0) * 1000)
        delay = min(60, 5 * (2 ** min(attempt, 4)))
        status = meta.fail_job(job["id"], err, max_attempt=MAX_ATTEMPT,
                               delay_s=delay, latency_ms=latency)
        if status == "queued":
            log(f"{kind}#{job['id']} 失败将重试（{delay}s 后）：{err}")
        else:
            log(f"{kind}#{job['id']} 最终失败（死信）：{err}")
            traceback.print_exc()
    return True


def drain_jobs(kinds: list[str]) -> int:
    """把队列里的活干完（最多 50 轮，防止无限循环卡住采集节奏）。"""
    done = 0
    for _ in range(50):
        worked = False
        for kind in kinds:
            worked = run_job(kind, KINDS[kind]) or worked
        if not worked:
            break
        done += 1
    return done


def main() -> None:
    global LEASE, MAX_ATTEMPT
    ap = argparse.ArgumentParser(description="jobs worker（Day 28 耐久队列）")
    ap.add_argument("--once", action="store_true", help="清空一次队列后退出（冒烟/排障）")
    ap.add_argument("--kinds", default="", help="逗号分隔，默认全部：extract,index,report,eval")
    ap.add_argument("--lease-seconds", type=float, default=LEASE,
                    help="租约秒数：running 心跳超过该时长未续租即回收")
    ap.add_argument("--max-attempt", type=int, default=MAX_ATTEMPT)
    args = ap.parse_args()

    LEASE = max(1.0, float(args.lease_seconds))
    MAX_ATTEMPT = max(1, int(args.max_attempt))
    kinds = [x.strip() for x in args.kinds.split(",") if x.strip()] or list(KINDS)
    bad = [k for k in kinds if k not in KINDS]
    if bad:
        raise SystemExit(f"未知任务类型：{bad}，可选 {list(KINDS)}")

    signal.signal(signal.SIGTERM, _graceful)
    signal.signal(signal.SIGINT, _graceful)
    settings.ensure_dirs()
    meta.init_db()

    rec = meta.reap_stale_jobs(LEASE, MAX_ATTEMPT)
    if rec["requeued"] or rec["dead"]:
        log(f"启动恢复：重排 {rec['requeued']} 条，死信 {rec['dead']} 条")

    if args.once:
        n = drain_jobs(kinds)
        log(f"--once 完成 {n} 轮，退出")
        return

    full = set(kinds) == set(KINDS)
    if full:
        collector.register_sources()
    log(f"start kinds={','.join(kinds)} tick={TICK}s lease={LEASE:.0f}s "
        f"max_attempt={MAX_ATTEMPT} embed={settings.embed_provider}/"
        f"{settings.embed_model} store={settings.store}")

    last_collect = 0.0
    last_comp = 0.0
    last_market = 0.0
    while not _STOP:
        try:
            if full and time.time() - last_comp > COMPENSATE_EVERY:
                last_comp = time.time()
                r = indexer.compensate(COMPENSATE_LIMIT)
                if r["scanned"]:
                    log(f"补偿：扫到 {r['scanned']} 块，补写 {r['vectors']} 向量，"
                        f"修好 {r['docs_fixed']} 篇")

            drain_jobs(kinds)

            if full and time.time() - last_collect > COLLECT_EVERY:
                last_collect = time.time()
                # 逐源采集，并且每源之后清一次队列 —— 否则一次 250 篇的采集
                # 会把上传的 extract 任务饿住一两分钟（实测过：干等 90s）。
                for name in text_sources.SPEC:
                    drain_jobs(kinds)
                    try:
                        res = collector.collect(name, limit=COLLECT_LIMIT)
                    except Exception as e:
                        log(f"采集 {name} 失败：{type(e).__name__}: {e}")
                        continue
                    if res.get("errors"):
                        log(f"采集 {name}：{res['from']}→{res['to']} 后停在 "
                            f"{res['errors'][0]}")
                        last_collect = 0.0      # 下一轮尽快重试这一条
                    elif res["to"] != res["from"]:
                        log(f"采集 {name}：{res['from']}→{res['to']}，入库 "
                            f"{res['ingested']} 篇")

            # 行情是另一条链路：文本走 sources 游标，数值走 DuckDB max(id)
            if full and time.time() - last_market > MARKET_EVERY:
                last_market = time.time()
                try:
                    r = market_sync.sync()
                    if r.get("changed"):
                        detail = "，".join(f"{t}+{v['inserted']}"
                                          for t, v in r["tables"].items())
                        log(f"行情同步：{detail}")
                    elif not r.get("ok"):
                        log(f"行情同步失败：{r.get('error')}")
                except Exception as e:
                    log(f"行情同步失败：{type(e).__name__}: {e}")
        except Exception:
            log("主循环异常（10s 后继续）：")
            traceback.print_exc()
            time.sleep(10)
            continue
        time.sleep(TICK)
    log("已停止")


if __name__ == "__main__":
    main()
