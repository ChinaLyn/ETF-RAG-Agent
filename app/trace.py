"""轻量 tracing：跨组件 span + 采样 + 落 meta.db。

为什么不直接上 OpenTelemetry / Langfuse：

* 镜像离线构建，多一个 SDK 就多一份装不上的风险（Week 1 的教训）；
* 本项目单进程、低 QPS，需要的不是分布式 trace 后端，而是「一次请求里
  检索/工具/LLM/报告各花了多久、花了多少 token、错在哪」；
* span 字段按 OTLP 习惯命名（trace_id/span_id/parent_id/name/kind/
  start_ms/duration_ms/status/attributes），将来真要接 OTel 可以平移。

采样策略（Day 26 验收）：

* 头部采样：``TRACE_SAMPLE_RATE`` 决定一条 trace 是否默认保留（开发 1.0，
  生产建议 0.1）；
* 尾部强制保留：trace 结束时只要有 error span 或总时长 >= ``TRACE_SLOW_MS``，
  即使没被采样也整条落盘并标 ``forced=1``——慢点和错误永远不丢；
* span 先放内存，根 span 结束时一次性写库；进程被 kill 会丢未 flush 的
  trace，这对排障可接受，也不能让 tracing 阻断业务。

边界：tracing 自身的任何异常都被吞掉，绝不影响请求/工具执行。
"""
from __future__ import annotations

import random
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator

from app import security
from app.config import settings
from app.ingest import meta

# 同一个请求内的同步代码共享 trace；线程池调用由 anyio 拷贝上下文，仍可见
_CURRENT: ContextVar["Trace | None"] = ContextVar("rag_trace", default=None)


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str
    name: str
    kind: str
    start_ms: int
    duration_ms: int = 0
    status: str = "ok"
    error: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cost_yuan: float = 0.0
    attrs: dict[str, Any] = field(default_factory=dict)

    def price(self) -> float:
        """按配置的元/百万 token 折算成本；本地推理（billing=local）不计费。"""
        if self.attrs.get("billing") == "local":
            return 0.0
        return (self.tokens_in * settings.trace_price_in
                + self.tokens_out * settings.trace_price_out) / 1_000_000

    def as_row(self) -> dict:
        return {
            "trace_id": self.trace_id, "span_id": self.span_id,
            "parent_id": self.parent_id, "name": self.name, "kind": self.kind,
            "start_ms": self.start_ms, "duration_ms": self.duration_ms,
            "status": self.status, "error": self.error[:500],
            "tokens_in": self.tokens_in, "tokens_out": self.tokens_out,
            "cost_yuan": round(self.cost_yuan, 8), "attrs": self.attrs,
        }


@dataclass
class Trace:
    trace_id: str
    sampled: bool
    spans: list[Span] = field(default_factory=list)
    stack: list[Span] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


class SpanHandle:
    """给业务代码改 span 的小把手；未开启 tracing 时是空操作。"""

    def __init__(self, span: Span | None) -> None:
        self._span = span

    def set(self, **attrs: Any) -> "SpanHandle":
        if self._span is not None:
            self._span.attrs.update(attrs)
        return self

    def usage(self, tokens_in: int = 0, tokens_out: int = 0) -> "SpanHandle":
        if self._span is not None:
            self._span.tokens_in = int(tokens_in or 0)
            self._span.tokens_out = int(tokens_out or 0)
            self._span.cost_yuan = self._span.price()
        return self

    def fail(self, error: str) -> "SpanHandle":
        if self._span is not None:
            self._span.status = "error"
            self._span.error = security.redact(str(error))[:500]
        return self


def _sampled() -> bool:
    rate = min(1.0, max(0.0, settings.trace_sample_rate))
    return rate >= 1.0 or random.random() < rate


@contextmanager
def span(name: str, kind: str = "generic", **attrs: Any) -> Iterator[SpanHandle]:
    """包住一段工作：自动记录耗时/父子关系/异常，根 span 结束时落盘。"""
    if not settings.trace_enabled:
        yield SpanHandle(None)
        return

    tr = _CURRENT.get()
    is_root = tr is None
    if is_root:
        tr = Trace(trace_id=uuid.uuid4().hex, sampled=_sampled())
        _CURRENT.set(tr)

    with tr.lock:
        parent_id = tr.stack[-1].span_id if tr.stack else ""
        sp = Span(trace_id=tr.trace_id, span_id=uuid.uuid4().hex[:16],
                  parent_id=parent_id, name=name, kind=kind,
                  start_ms=int(time.time() * 1000), attrs=dict(attrs))
        tr.spans.append(sp)
        tr.stack.append(sp)

    handle = SpanHandle(sp)
    started = time.perf_counter()
    try:
        yield handle
    except BaseException as e:            # 记录后原样抛出，不改变业务语义
        handle.fail(f"{type(e).__name__}: {e}")
        raise
    finally:
        sp.duration_ms = max(0, int((time.perf_counter() - started) * 1000))
        sp.cost_yuan = sp.price()
        with tr.lock:
            if sp in tr.stack:
                tr.stack.remove(sp)
        if is_root:
            _flush(tr)


def annotate(**attrs: Any) -> None:
    """给当前活跃 span 补字段（如 http span 上的 session_id）。"""
    tr = _CURRENT.get()
    if tr is None:
        return
    with tr.lock:
        if tr.stack:
            tr.stack[-1].attrs.update(attrs)


def mark_error(message: str) -> None:
    """业务层已经处理掉的错误（如 5xx 响应）也能标到当前 span 上。"""
    tr = _CURRENT.get()
    if tr is None:
        return
    with tr.lock:
        if tr.stack:
            tr.stack[-1].status = "error"
            tr.stack[-1].error = security.redact(str(message))[:500]


def _flush(tr: Trace) -> None:
    _CURRENT.set(None)
    if not tr.spans:
        return
    root = next((s for s in tr.spans if not s.parent_id), tr.spans[0])
    slow = root.duration_ms >= settings.trace_slow_ms
    has_error = any(s.status == "error" for s in tr.spans)
    if not (tr.sampled or slow or has_error):
        return
    forced = 0 if tr.sampled else 1
    try:
        meta.insert_trace_spans(
            tr.trace_id, [{**s.as_row(), "forced": forced} for s in tr.spans])
    except Exception:
        # 指标断一条不影响业务；下次请求照常。
        pass


def current_trace_id() -> str:
    tr = _CURRENT.get()
    return tr.trace_id if tr else ""


__all__ = ["span", "annotate", "mark_error", "current_trace_id", "SpanHandle"]
