"""回归：/healthz 降级标记。

配置 STORE=milvus 时：
* milvus_fallback_memory：make_store 静默降级成 MemoryStore（含 STORE 大小写变体）；
* milvus_unreachable：count 返回 -1 / 抛异常 / 返回非 int，或 get_store 抛异常；
* vectors_empty：集合为空/未加载。
MilvusStore 正常（vectors>0）与 STORE=memory 合法模式：status=ok。
探活异常不得把 /healthz 打成 500；/readyz 在 degraded 时返回 503（LB/监控用）。

容器内直接跑（无 pytest）：

    docker compose exec -e PYTHONPATH=/app api python tests/test_healthz_degraded.py
"""
from __future__ import annotations

import sys

from app.api import server
from app.config import settings
from app.rag.store import MemoryStore, MilvusStore


class FakeMilvusStore(MilvusStore):
    """继承真实实现但不走 __init__（不连库）；子类必须被 isinstance 判定放行。"""

    def __init__(self, n) -> None:
        self.n = n

    def count(self):
        return self.n


class BrokenStore(MilvusStore):
    def __init__(self) -> None:
        pass

    def count(self) -> int:
        raise RuntimeError("boom")


def raise_getter():
    raise RuntimeError("connect failed")


def check(name: str, r: dict, want_status: str, want_degraded: list[str]) -> None:
    assert r["status"] == want_status, f"{name}: status={r['status']} != {want_status}"
    assert r["degraded"] == want_degraded, f"{name}: degraded={r['degraded']}"
    print(f"PASS {name}: status={r['status']} degraded={r['degraded']}")


def check_http_contract() -> None:
    """HTTP 契约：探活异常时 /healthz 仍 200（容器不判死），/readyz 503（监控报警）。"""
    try:
        from fastapi.testclient import TestClient
    except Exception:  # 无 httpx 的开发环境跳过
        print("SKIP http_contract: fastapi.testclient 不可用")
        return
    client = TestClient(server.app)
    resp = client.get("/healthz")
    assert resp.status_code == 200, resp.status_code
    assert resp.json()["degraded"] == ["milvus_unreachable"], resp.json()["degraded"]
    ready = client.get("/readyz")
    assert ready.status_code == 503, ready.status_code
    assert ready.json()["status"] == "degraded", ready.json()["status"]
    print("PASS http_contract: healthz=200 readyz=503")


def check_readyz_ok() -> None:
    """就绪探针在正常态返回 200。"""
    try:
        from fastapi.testclient import TestClient
    except Exception:
        print("SKIP readyz_ok: fastapi.testclient 不可用")
        return
    resp = TestClient(server.app).get("/readyz")
    assert resp.status_code == 200, resp.status_code
    print("PASS readyz_ok: 200")


def main() -> None:
    old_store, old_getter = settings.store, server.get_store
    try:
        settings.store = "milvus"
        server.get_store = lambda: MemoryStore()
        check("fallback_memory", server.healthz(), "degraded", ["milvus_fallback_memory"])

        server.get_store = lambda: FakeMilvusStore(5)
        check("milvus_ok", server.healthz(), "ok", [])
        check_readyz_ok()

        server.get_store = lambda: FakeMilvusStore(0)
        check("vectors_empty", server.healthz(), "degraded", ["vectors_empty"])

        server.get_store = lambda: FakeMilvusStore(-1)
        check("milvus_unreachable", server.healthz(), "degraded", ["milvus_unreachable"])

        server.get_store = lambda: FakeMilvusStore(None)  # 不守 count()->int 契约
        check("count_not_int", server.healthz(), "degraded", ["milvus_unreachable"])

        server.get_store = lambda: BrokenStore()  # count 抛异常不得穿出 -> 500
        check("count_raises", server.healthz(), "degraded", ["milvus_unreachable"])

        server.get_store = raise_getter  # store 构造抛异常也不得 500
        check("get_store_raises", server.healthz(), "degraded", ["milvus_unreachable"])
        check_http_contract()  # 用当前（异常）getter 走真实 HTTP 栈：200/503

        settings.store = "Milvus"  # 大小写变体：make_store 会走内存库，必须报降级
        server.get_store = lambda: MemoryStore()
        check("store_case_variant", server.healthz(), "degraded", ["milvus_fallback_memory"])

        settings.store = "memory"  # 本地 memory 模式是合法配置，不标记
        server.get_store = lambda: MemoryStore()
        check("memory_mode_ok", server.healthz(), "ok", [])
    finally:
        settings.store, server.get_store = old_store, old_getter
    print("ALL PASS")


if __name__ == "__main__":
    sys.exit(main())
