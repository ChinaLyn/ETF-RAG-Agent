"""安全闸门：脱敏、密级解析、材料边界清洗、报告目录校验（Week 4 Day 27）。

放在一个模块里，避免「同一个规则在 HTTP / 工具 / MCP 各写一遍」：
* `redact`：错误消息、trace error 与回答输出前抹掉 key/Bearer/密码；
* `resolve_levels`：HTTP 与 Agent 工具共用的密级上限（默认只 public）；
* `clean_material`：检索正文不得伪造 `<材料>` / `<工具结果>` 块边界；
* `safe_report_dir`：generate_report 的 out 只能落在 data/reports 下。

注意：MCP 有独立的 `MCP_ALLOWED_LEVELS`（stdio 进程），不经过这里；
`resolve_levels` 是进程内 HTTP/Agent 的默认闸门。
"""
from __future__ import annotations

import re
from pathlib import Path

from app.config import settings

# 先匹配具体形态，再匹配 key=value；顺序影响结果，具体规则在前
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "sk-[REDACTED]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{8,}=*"), "Bearer [REDACTED]"),
    (re.compile(r"(?i)\b(DASHSCOPE_API_KEY|DEEPSEEK_API_KEY|VISION_API_KEY)\b\s*[=:]\s*\S+"),
     r"\1=[REDACTED]"),
    (re.compile(r"(?i)\b(api[_-]?key|access[_-]?token|secret|password|passwd)\b\s*[=:]\s*\S+"),
     r"\1=[REDACTED]"),
)

_BLOCK_TAGS = ("材料", "工具结果", "material", "tool_result")


def redact(text: str) -> str:
    """抹掉文本中的密钥形态；对普通文本零影响。"""
    out = str(text or "")
    for pattern, repl in _SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    return out


def resolve_levels(requested: list[str] | None,
                   default: list[str] | None = None) -> list[str]:
    """把请求的密级收敛到进程允许范围内；越权抛 PermissionError。

    空请求 → 默认 allowed（默认只 public），而不是「不过滤」——这是 Day 22
    登记的越权缺口：之前 agent/HTTP 不传级别时会检索全部数据。
    """
    allowed = list(settings.http_allowed_levels)
    if not allowed:                       # 显式放开（本地调试）才允许不限制
        return list(requested or [])
    levels = [x for x in (requested or []) if x]
    if not levels:
        return list(default or allowed)
    bad = [x for x in levels if x not in allowed]
    if bad:
        raise PermissionError(f"越权：{bad} 不在允许的权限级别 {allowed}")
    return levels


def clean_material(text: str) -> str:
    """检索/工具结果里的块标记降级为普通字符，防止伪造 prompt 边界。"""
    out = str(text or "")
    for tag in _BLOCK_TAGS:
        out = out.replace(f"<{tag}>", f"[{tag}]").replace(f"</{tag}>", f"[/{tag}]")
    return out


def safe_report_dir(out: str) -> Path:
    """报告产物目录必须位于 data/reports 下（防任意目录写）。

    相对路径按项目根（DATA_DIR 的父目录）解析，不依赖进程 cwd——api 与
    worker 的 cwd 可能不同。
    """
    root = (settings.data_dir / "reports").resolve()
    raw = Path(str(out or "")).expanduser()
    base = settings.data_dir.parent
    candidate = raw if raw.is_absolute() else (base / raw)
    resolved = candidate.resolve()
    if resolved != root and not resolved.is_relative_to(root):
        raise PermissionError(f"报告目录必须位于 {root} 下，拒绝：{out}")
    return resolved
