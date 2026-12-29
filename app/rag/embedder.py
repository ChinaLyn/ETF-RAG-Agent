"""向量化：默认 hash 兜底（可跑通流程），配了 key 就走真模型。

为什么要 hash 兜底：没有 API key 时也要能跑通全链路、做单元测试。
它不做语义理解，只保证维度一致、结果可复现 —— 生产必须换成真模型。
"""
from __future__ import annotations

import hashlib
import json
import urllib.request

import numpy as np

from app.config import settings


def _hash_vec(text: str, dim: int) -> np.ndarray:
    """字符 n-gram 哈希到固定维度，L2 归一化。确定性、无依赖。"""
    vec = np.zeros(dim, dtype=np.float32)
    t = text[:2000]
    for i in range(len(t)):
        for n in (2, 3):
            gram = t[i:i + n]
            if len(gram) < n:
                continue
            h = int(hashlib.md5(gram.encode("utf-8")).hexdigest()[:8], 16)
            vec[h % dim] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def _api_embed(texts: list[str]) -> np.ndarray:
    payload = {"model": settings.embed_model, "input": texts}
    req = urllib.request.Request(
        settings.embed_base.rstrip("/") + "/embeddings",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {settings.embed_key}"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read())
    arr = np.array([d["embedding"] for d in data["data"]], dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-8, None)


def embed_texts(texts: list[str]) -> np.ndarray:
    """返回 (n, dim) float32，已 L2 归一化。"""
    if not texts:
        return np.zeros((0, settings.embed_dim), dtype=np.float32)
    if settings.embed_provider == "dashscope":
        # 配了 dashscope 却没 key 属于误配：静默退化成 hash 会让检索质量悄悄崩掉，宁可启动就炸。
        if not settings.embed_key:
            raise RuntimeError(
                "EMBED_PROVIDER=dashscope 但缺少 key：请填 DASHSCOPE_API_KEY 或 VISION_API_KEY")
        out = []
        bs = 10
        for i in range(0, len(texts), bs):
            out.append(_api_embed(texts[i:i + bs]))
        arr = np.vstack(out)
    else:
        arr = np.vstack([_hash_vec(t, settings.embed_dim) for t in texts])
    if arr.shape[1] != settings.embed_dim:
        raise ValueError(f"维度不一致：模型 {arr.shape[1]} vs 配置 {settings.embed_dim}")
    return arr.astype(np.float32)
