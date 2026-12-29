"""Agent 运行事件总线（进程内，线程安全）。

一次 run 的事件按 seq 单调递增：

    run.started → step.started/step.finished … → run.awaiting|run.answer → run.finished

用途：API 把事件转成 SSE 推给运行台；对话页与运行台可以同时订阅同一个
run；断线后凭 `after_seq` 从历史补播（内存保留最近若干次运行）。

多副本部署时这个进程内总线需要换成 Redis pub/sub；当前单 uvicorn 进程够用。
事件只做展示，权威状态仍然在 SQLite（agent_runs / agent_steps）。
"""
from __future__ import annotations

import json
import queue
import threading
import time
from collections import OrderedDict

# ── 事件类型 ──────────────────────────────────────────────────────────
RUN_STARTED = "run.started"        # data: question/session_id/planner/resume/approval
STEP_STARTED = "step.started"      # data: 步骤头（seq/kind/name/args）
STEP_FINISHED = "step.finished"    # data: 步骤全量（含 status/result/error/latency）
RUN_AWAITING = "run.awaiting"      # data: 待审批的写操作 calls + step_key
RUN_ANSWER = "run.answer"          # data: answer/citations/usage
RUN_FINISHED = "run.finished"      # data: status/error/usage/message_id
PING = "ping"                      # SSE 心跳，不入历史、不占 seq

MAX_RUNS = 200                 # 内存里保留最近多少次运行的事件历史
MAX_EVENTS_PER_RUN = 500       # 单次运行的事件上限（防长跑/死循环撑爆内存）
MAX_DATA_CHARS = 32_000        # 单事件 data 的序列化上限，超出降级为预览（防 SSE 堵塞）


def _guard(data: dict) -> dict:
    """序列化超限时截断成预览：前端拿不到完整结构也不会拖垮流。"""
    try:
        raw = json.dumps(data, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return {"truncated": True, "preview": str(data)[:MAX_DATA_CHARS]}
    if len(raw) <= MAX_DATA_CHARS:
        return data
    return {"truncated": True, "preview": raw[:MAX_DATA_CHARS] + "…"}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class EventBus:
    """run_id → 历史事件 + 活跃订阅者队列。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._history: OrderedDict[str, list[dict]] = OrderedDict()
        self._subs: dict[str, list[queue.Queue]] = {}
        self._seq: dict[str, int] = {}

    def publish(self, run_id: str, type_: str, data: dict | None = None) -> dict:
        """追加一条事件并唤醒所有订阅者；返回带 seq 的事件。"""
        with self._lock:
            seq = self._seq.get(run_id, 0) + 1
            self._seq[run_id] = seq
            if run_id not in self._history:
                self._history[run_id] = []
            self._history.move_to_end(run_id)
            hist = self._history[run_id]
            ev = {"seq": seq, "ts": _now(), "run_id": run_id,
                  "type": type_, "data": _guard(data or {})}
            hist.append(ev)
            if len(hist) > MAX_EVENTS_PER_RUN:
                del hist[:len(hist) - MAX_EVENTS_PER_RUN]
            while len(self._history) > MAX_RUNS:
                old_id, _ = self._history.popitem(last=False)
                self._seq.pop(old_id, None)
            subs = list(self._subs.get(run_id, []))
        for q in subs:
            try:
                q.put_nowait(ev)
            except queue.Full:
                # 订阅者读得慢就丢事件；重连时用 after_seq 补播保证不丢状态
                pass
        return ev

    def subscribe(self, run_id: str,
                  after_seq: int = 0) -> tuple[list[dict], queue.Queue]:
        """返回 (历史补播, 后续事件队列)；补播与订阅在同一把锁里完成，不漏事件。"""
        q: queue.Queue = queue.Queue(maxsize=1000)
        with self._lock:
            backlog = [e for e in self._history.get(run_id, []) if e["seq"] > after_seq]
            self._subs.setdefault(run_id, []).append(q)
        return backlog, q

    def unsubscribe(self, run_id: str, q: queue.Queue) -> None:
        with self._lock:
            subs = self._subs.get(run_id) or []
            if q in subs:
                subs.remove(q)
            if not subs:
                self._subs.pop(run_id, None)

    def history(self, run_id: str, after_seq: int = 0) -> list[dict]:
        with self._lock:
            return [e for e in self._history.get(run_id, []) if e["seq"] > after_seq]

    def clear(self) -> None:
        """测试用：清空历史与订阅。"""
        with self._lock:
            self._history.clear()
            self._subs.clear()
            self._seq.clear()


bus = EventBus()
