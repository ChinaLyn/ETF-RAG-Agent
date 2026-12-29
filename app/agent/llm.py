"""文本 LLM：双后端（云端 DeepSeek / 本地 Ollama），OpenAI 兼容 /chat/completions。

不用 openai SDK，沿用 embedder.py 的 urllib 风格，少一个依赖。
DeepSeek 的 key 只能调文本模型，做不了向量化和读图 —— 那两件事在百炼或本地 VLM。

`LLM_MODE` 决定后端：

* `cloud`：全部走 DeepSeek（默认，行为与接入前一致）；
* `local`：全部走 Ollama（本地 qwen3-vl-instruct 等）；
* `auto`：结构化/复杂任务（JSON 规划、多智能体、数值、代码）固定云端，
  短 prompt 的普通问答走本地，本地失败按 `LLM_FALLBACK_CLOUD` 回退云端。
"""
from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from app import security, trace
from app.config import settings

DEFAULT_SYSTEM = "你是行情与新闻分析助手，回答简洁，只依据给定材料，不确定就直说。"

# RAG 场景专用：要求带编号引用，且禁止编造来源
RAG_SYSTEM = (
    "你是行情与新闻分析助手。严格只依据<材料>回答，材料里没有的就明确说“材料里没有”。"
    "每个结论后用 [1] [2] 标注引用的是第几条材料，编号必须来自材料，不得编造。"
    "如果材料之间矛盾，把两种说法都列出来并指出分歧。"
)


class LLMError(RuntimeError):
    """调用失败：key 缺失、网络不通、上游返回非 200、模型只吐 reasoning。"""


@dataclass(frozen=True)
class Backend:
    """一个 OpenAI 兼容端点；本地与云端只在 base/key/model/timeout 上不同。"""

    name: str
    base: str
    key: str
    model: str
    timeout: float
    extra_tokens: int = 0


# 必须走云端的任务：JSON 结构化输出、规划、多智能体、数值口径、代码补丁。
# 本地 8B 在 JSON/长上下文上不稳定，省下的 token 不值得评估指标回退。
CLOUD_TASKS = frozenset({"planner", "multi", "numeric", "report", "coding", "json", "sql"})


def _cloud() -> Backend:
    return Backend("cloud", settings.text_base, settings.text_key,
                   settings.text_model, settings.llm_timeout)


def _local() -> Backend:
    return Backend("local", settings.local_llm_base, settings.local_llm_key,
                   settings.local_llm_model, settings.local_llm_timeout,
                   settings.local_llm_extra_tokens)


def _prompt_chars(messages: list[dict]) -> int:
    return sum(len(str(m.get("content") or "")) for m in messages)


def pick_backend(task: str = "chat", messages: list[dict] | None = None,
                 response_format: dict | None = None) -> Backend:
    """按 LLM_MODE 与任务复杂度挑后端。

    auto 的规则很保守：只要带 response_format、任务名在 CLOUD_TASKS 里、
    或 prompt 超过 LLM_LOCAL_MAX_CHARS，就走云端；其余短问答才走本地。
    """
    mode = (settings.llm_mode or "cloud").strip().lower()
    if mode == "local":
        return _local()
    if mode != "auto":
        return _cloud()
    if response_format or (task or "").strip().lower() in CLOUD_TASKS:
        return _cloud()
    if _prompt_chars(messages or []) <= settings.llm_local_max_chars:
        return _local()
    return _cloud()


def chat_full(messages: list[dict], temperature: float = 0.3,
              max_tokens: int = 1024, response_format: dict | None = None,
              task: str = "chat") -> tuple[str, dict]:
    """包一层 span：后端、模型、token、耗时、失败原因都进 trace（Day 26）。"""
    backend = pick_backend(task, messages, response_format)
    with trace.span("llm.chat", kind="llm", model=backend.model,
                    backend=backend.name, task=task, max_tokens=max_tokens,
                    prompt_chars=_prompt_chars(messages),
                    local_max_chars=settings.llm_local_max_chars) as h:
        if backend.name == "local":
            h.set(billing="local")          # 本地推理无 API 成本，trace 记 0
        try:
            text, usage = _call(backend, messages, temperature, max_tokens, response_format)
        except LLMError as e:
            mode = (settings.llm_mode or "cloud").strip().lower()
            can_fallback = (backend.name == "local" and settings.llm_fallback_cloud
                            and mode == "auto")
            if not can_fallback:
                h.fail(str(e))
                raise
            h.set(fallback="cloud", local_error=security.redact(str(e))[:200],
                  billing="cloud")
            try:
                text, usage = _call(_cloud(), messages, temperature, max_tokens,
                                    response_format)
            except LLMError as e2:
                h.fail(f"local: {e}；cloud 回退: {e2}")
                raise
        h.usage(int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0))
        return text, usage


def _call(backend: Backend, messages: list[dict], temperature: float,
          max_tokens: int, response_format: dict | None) -> tuple[str, dict]:
    """返回 (正文, usage)。usage 用来回写 messages.tokens_in/out。"""
    if backend.name == "cloud" and not backend.key:
        raise LLMError("DEEPSEEK_API_KEY 未配置，无法调用云端文本模型")
    if backend.name == "local" and not backend.base:
        raise LLMError("LLM_LOCAL_BASE_URL 未配置，无法调用本地文本模型")

    payload = {
        "model": backend.model,
        "messages": messages,
        "temperature": temperature,
        # thinking 变体需要额外预算，否则 content 会被 reasoning 吃空
        "max_tokens": max_tokens + backend.extra_tokens,
        "stream": False,
    }
    if response_format:
        payload["response_format"] = response_format
    req = urllib.request.Request(
        backend.base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {backend.key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=backend.timeout) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = security.redact(e.read().decode("utf-8", "ignore")[:300])
        raise LLMError(f"{backend.name} HTTP {e.code}：{body}") from e
    except urllib.error.URLError as e:
        raise LLMError(f"连接 {backend.name} {backend.base} 失败："
                       f"{security.redact(str(e.reason))}") from e
    except (http.client.HTTPException, OSError, ValueError) as e:
        # IncompleteRead / 读超时 / 非 JSON 响应：都归为可降级的调用失败。
        # 否则会逃出 LLMError 使整个 run 从 done 打成 error（Day 25 轨迹评估发现）。
        raise LLMError(security.redact(
            f"调用 {backend.name} {backend.base} 失败：{type(e).__name__}: {e}")) from e
    return _content(data, backend), (data.get("usage") or {})


def _content(data: dict, backend: Backend) -> str:
    """取正文；thinking 变体常把预算全用在 reasoning 上，要给可诊断的报错。"""
    try:
        msg = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as e:
        raise LLMError(security.redact(f"上游响应结构异常：{str(data)[:200]}")) from e
    raw = msg.get("content")
    text = raw.strip() if isinstance(raw, str) else ""
    if text:
        return raw
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if reasoning:
        raise LLMError(
            f"{backend.name} 模型 {backend.model} 只返回了 reasoning、content 为空："
            "thinking 变体的预算被思考耗尽，请换 -instruct 版本或增大 max_tokens")
    raise LLMError(security.redact(
        f"{backend.name} 模型 {backend.model} 返回空内容：{str(data)[:200]}"))


def chat(messages: list[dict], temperature: float = 0.3, max_tokens: int = 1024,
         task: str = "chat") -> str:
    """messages 为 [{"role": "system"/"user"/"assistant", "content": "..."}]。"""
    return chat_full(messages, temperature, max_tokens, task=task)[0]


def ask(question: str, system: str = DEFAULT_SYSTEM) -> str:
    return chat([{"role": "system", "content": system},
                 {"role": "user", "content": question}])


def build_context(hits: list) -> str:
    """把召回结果拼成编号材料。编号与 message_citations.rank 一一对应。"""
    lines = []
    for i, h in enumerate(hits, 1):
        meta = getattr(h, "meta", {}) or {}
        when = meta.get("published_at") or ""
        page = f" 第{meta['page']}页" if meta.get("page") else ""
        head = f"[{i}] 《{security.clean_material(getattr(h, 'title', ''))}》{when}{page}"
        # 单条过长会挤掉后面几条的预算，截断而不是丢弃；块标记必须降级，
        # 否则材料正文里的 </材料> 能提前闭合块（Day 27 修复）
        body = security.clean_material(getattr(h, "text", ""))[:1200]
        lines.append(f"{head}\n{body}")
    return "\n\n".join(lines)


def answer(question: str, hits: list, history: list[dict] | None = None,
           temperature: float = 0.2, max_tokens: int = 1200) -> tuple[str, dict]:
    """RAG 生成：材料在前、问题在后，历史只带最近几条且不复述材料。

    1200 而不是 900：本地 8B 列举类回答实测在 900 token 处被截断
    （1272 字，结尾断在句中），云端多出的 token 成本可忽略。
    """
    messages = [{"role": "system", "content": RAG_SYSTEM}]
    for m in (history or [])[-6:]:
        role, content = m.get("role"), (m.get("content") or "")[:1200]
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    ctx = build_context(hits) or "（本次没有检索到材料）"
    messages.append({"role": "user",
                     "content": f"<材料>\n{ctx}\n</材料>\n\n问题：{question}"})
    return chat_full(messages, temperature=temperature, max_tokens=max_tokens,
                     task="answer")