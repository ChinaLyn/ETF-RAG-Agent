"""视觉抽取：把图片/扫描页交给 VLM 转写成 Markdown。

两种协议：

* `openai`：百炼 qwen-vl 等 OpenAI 兼容 `/chat/completions`（image_url + base64）；
* `ollama`：本地 Ollama 原生 `/api/chat`（messages.images），base 误填 `/v1` 会自动去掉。

只做「转写」，不做总结：扫描件入库要保留原文，后续切块/引用才有依据。
失败抛 `VLMError`，由 extract 层转成 `UnsupportedFile`，文档状态里能看到原因。
"""
from __future__ import annotations

import base64
import http.client
import json
import mimetypes
import urllib.error
import urllib.request
from pathlib import Path

from app import security, trace
from app.config import settings

PROMPT = (
    "你是文档转写助手。把图片中的文字按阅读顺序完整转写为 Markdown："
    "表格用 Markdown 表格，标题用 #/##，公式用 LaTeX。"
    "只输出转写结果，不要总结、不要解释、不要编造；看不清的字用 [不清楚] 标注。"
)

# 单页扫描件通常 800~2000 字，2048 token 足够；表格密集页可用 VISION_EXTRA_TOKENS 加预算
MAX_OUTPUT_TOKENS = 2048


class VLMError(RuntimeError):
    """视觉调用失败：未启用、key 缺失、网络不通、上游非 200、只返回 thinking。"""


def _endpoint() -> tuple[str, str]:
    """返回 (协议, 端点)。ollama 允许 base 误填 /v1，这里统一去掉。"""
    api = (settings.vision_api or "openai").strip().lower()
    base = (settings.vision_base or "").strip().rstrip("/")
    if not base:
        raise VLMError("VISION_BASE_URL 未配置")
    if api == "ollama":
        if base.endswith("/v1"):
            base = base[:-3].rstrip("/")
        return "ollama", base + "/api/chat"
    return "openai", base + "/chat/completions"


def _headers(api: str) -> dict:
    if api == "ollama":
        return {"Content-Type": "application/json"}
    if not settings.vision_key:
        raise VLMError("VISION_API_KEY/DASHSCOPE_API_KEY 未配置，无法调用云端视觉模型")
    return {"Content-Type": "application/json",
            "Authorization": f"Bearer {settings.vision_key}"}


def _request(api: str, url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=_headers(api))
    try:
        with urllib.request.urlopen(req, timeout=settings.vision_timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = security.redact(e.read().decode("utf-8", "ignore")[:300])
        raise VLMError(f"vision HTTP {e.code}：{body}") from e
    except urllib.error.URLError as e:
        raise VLMError(f"连接视觉端点 {url} 失败："
                       f"{security.redact(str(e.reason))}") from e
    except (http.client.HTTPException, OSError, ValueError) as e:
        raise VLMError(security.redact(
            f"调用视觉端点 {url} 失败：{type(e).__name__}: {e}")) from e


def _content(data: dict, api: str) -> str:
    """取正文；thinking 变体只吐思考内容时要给可诊断的报错。"""
    try:
        if api == "ollama":
            msg = data["message"]
            raw = msg.get("content")
            text = raw.strip() if isinstance(raw, str) else ""
            thinking = msg.get("thinking") or ""
        else:
            msg = data["choices"][0]["message"]
            raw = msg.get("content")
            text = raw.strip() if isinstance(raw, str) else ""
            thinking = msg.get("reasoning_content") or ""
    except (KeyError, IndexError, TypeError) as e:
        raise VLMError(security.redact(f"视觉响应结构异常：{str(data)[:200]}")) from e
    if text:
        return raw
    if thinking:
        raise VLMError(
            "VLM 只返回了 thinking、content 为空：thinking 变体不适合读图，"
            "请换 qwen3-vl:8b-instruct 或增大 VISION_EXTRA_TOKENS")
    raise VLMError("VLM 返回空内容")


def _usage(data: dict, api: str) -> tuple[int, int]:
    if api == "ollama":
        return (int(data.get("prompt_eval_count") or 0),
                int(data.get("eval_count") or 0))
    u = data.get("usage") or {}
    return int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)


def describe_image_bytes(data: bytes, mime: str = "image/png",
                         prompt: str = PROMPT) -> str:
    """把一张图片转写成 Markdown 文本。"""
    if not settings.vision_enabled:
        raise VLMError("视觉抽取未启用：设置 VISION_ENABLED=1")
    api, url = _endpoint()
    b64 = base64.b64encode(data).decode()
    max_tokens = MAX_OUTPUT_TOKENS + settings.vision_extra_tokens
    if api == "ollama":
        payload = {
            "model": settings.vision_model,
            "messages": [{"role": "user", "content": prompt, "images": [b64]}],
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": max_tokens},
        }
    else:
        payload = {
            "model": settings.vision_model,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ]}],
            "temperature": 0.1,
            "max_tokens": max_tokens,
            "stream": False,
        }

    with trace.span("llm.vision", kind="llm", model=settings.vision_model,
                    backend=api, max_tokens=max_tokens) as h:
        if api == "ollama":
            h.set(billing="local")          # 本地读图无 API 成本
        try:
            resp = _request(api, url, payload)
            text = _content(resp, api)
        except VLMError as e:
            h.fail(str(e))
            raise
        h.usage(*_usage(resp, api))
        return text


def describe_image(path: str | Path) -> str:
    """按扩展名猜 MIME，读取文件后交给 VLM。"""
    p = Path(path)
    mime = mimetypes.guess_type(p.name)[0] or "image/png"
    return describe_image_bytes(p.read_bytes(), mime)
