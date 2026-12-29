"""集中配置：环境变量优先，其次 configs/rag.yaml，最后默认值。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

# 本地直接 uvicorn 启动时也能读到 .env；容器内已由 env_file 注入，重复加载无副作用。
load_dotenv(ROOT / ".env")


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


_YAML = _load_yaml(ROOT / "configs" / "rag.yaml")


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def _env_any(*keys: str, default: str = "") -> str:
    """按顺序返回第一个非空的 env，用于兼容多套命名（如 DASHSCOPE_* 与 VISION_*）。"""
    for k in keys:
        v = os.environ.get(k, "").strip()
        if v:
            return v
    return default


@dataclass
class Settings:
    store: str = _env("STORE", "memory").lower()   # 入口归一化：STORE=Milvus 不应静默跑内存库
    milvus_uri: str = _env("MILVUS_URI", str(ROOT / "data/index/milvus.db"))
    collection: str = _env("MILVUS_COLLECTION", "rag_chunks")
    meta_db: str = _env("META_DB", str(ROOT / "data/meta.db"))

    # 数值平面（DuckDB）：ETF 行情、宏观序列等「按列聚合」的数据
    duckdb_path: str = _env("DUCKDB_PATH", str(ROOT / "data/market.duckdb"))
    # 实时采集的源库（只读）：默认指向 ETF_Agent 的活库
    source_db: str = _env("SOURCE_DB", "./data/source/policy.db")
    snapshot_db: str = _env("SNAPSHOT_DB", str(ROOT / "data/raw/policy_snapshot.db"))

    # 向量：百炼 text-embedding-v4。key 与视觉共用同一把百炼 key，故回落到 VISION_API_KEY。
    # base 只认 DASHSCOPE_BASE：视觉可以切到本地 Ollama，embedding 仍必须走百炼。
    embed_provider: str = _env("EMBED_PROVIDER", "hash")
    embed_model: str = _env("EMBED_MODEL", "text-embedding-v4")
    embed_dim: int = int(_env("EMBED_DIM", "1024"))
    embed_key: str = _env_any("DASHSCOPE_API_KEY", "VISION_API_KEY")
    embed_base: str = _env("DASHSCOPE_BASE") or \
        "https://dashscope.aliyuncs.com/compatible-mode/v1"

    # 文本 LLM：双后端。cloud=DeepSeek（默认）；local=Ollama/任意 OpenAI 兼容端点。
    # LLM_MODE: cloud | local | auto（auto=简单任务走 local，复杂/JSON 任务走 cloud）
    llm_mode: str = _env("LLM_MODE", "cloud").lower()
    text_key: str = _env_any("LLM_CLOUD_API_KEY", "DEEPSEEK_API_KEY")
    text_base: str = _env_any("LLM_CLOUD_BASE_URL", "DEEPSEEK_BASE_URL",
                              default="https://api.deepseek.com")
    text_model: str = _env_any("LLM_CLOUD_MODEL", "DEEPSEEK_MODEL", "MODEL_TEXT",
                               default="deepseek-chat")
    # auto 路由：prompt 字符数 ≤ 阈值且非 JSON/复杂任务时走本地。
    # 默认 2000 配原版模型（num_ctx 4096，中文约 1 token/字，再留 900 输出）；
    # 按 docs/week5 派生 8k 模型后，.env 设 6500（6500 + 1200 输出 < 8192）。
    llm_local_max_chars: int = int(_env("LLM_LOCAL_MAX_CHARS", "2000"))
    # 本地失败时是否回退云端（仅 LLM_MODE=auto 生效）
    llm_fallback_cloud: bool = _env("LLM_FALLBACK_CLOUD", "1") == "1"
    llm_timeout: float = float(_env("LLM_TIMEOUT", "120"))

    # 本地文本 LLM：Ollama 的 OpenAI 兼容端点（容器内用 host.docker.internal）
    local_llm_key: str = _env("LLM_LOCAL_API_KEY", "ollama")
    local_llm_base: str = _env("LLM_LOCAL_BASE_URL",
                               "http://host.docker.internal:11434/v1")
    local_llm_model: str = _env("LLM_LOCAL_MODEL", "qwen3-vl:8b-instruct")
    local_llm_timeout: float = float(_env("LLM_LOCAL_TIMEOUT", "180"))
    # thinking 变体需要额外预算；instruct 版保持 0
    local_llm_extra_tokens: int = int(_env("LLM_LOCAL_EXTRA_TOKENS", "0"))

    # 视觉：默认百炼 qwen-vl；VISION_API=ollama 时默认指向本地 Ollama 的 qwen3-vl。
    # VISION_API: openai（/v1/chat/completions + image_url）| ollama（/api/chat + images）
    vision_enabled: bool = _env("VISION_ENABLED", "0") == "1"
    vision_api: str = _env("VISION_API", "openai").lower()
    vision_key: str = _env("VISION_API_KEY") or (
        "" if vision_api == "ollama" else _env("DASHSCOPE_API_KEY"))
    vision_base: str = _env("VISION_BASE_URL") or (
        "http://host.docker.internal:11434" if vision_api == "ollama"
        else _env_any("DASHSCOPE_BASE",
                      default="https://dashscope.aliyuncs.com/compatible-mode/v1"))
    vision_model: str = _env("VISION_MODEL") or _env("MODEL_VISION") or (
        "qwen3-vl:8b-instruct" if vision_api == "ollama" else "qwen3-vl-plus")
    vision_timeout: float = float(_env("VISION_TIMEOUT", "180"))
    vision_extra_tokens: int = int(_env("VISION_EXTRA_TOKENS", "0"))
    # 扫描件渲染：页数上限与 DPI（本地 8B 建议 4–8 页、120–150dpi）
    vision_max_pages: int = int(_env("VISION_MAX_PAGES", "8"))
    vision_dpi: int = int(_env("VISION_DPI", "150"))

    # Agent Loop：默认 rule 规划器（离线可测、零成本）；llm 走 DeepSeek JSON 规划。
    agent_planner: str = _env("AGENT_PLANNER", "rule")
    agent_max_turns: int = int(_env("AGENT_MAX_TURNS", "4"))
    agent_max_replans: int = int(_env("AGENT_MAX_REPLANS", "1"))
    agent_parallel_tools: bool = _env("AGENT_PARALLEL_TOOLS", "1") == "1"
    agent_parallel_workers: int = int(_env("AGENT_PARALLEL_WORKERS", "4"))
    agent_deadline_ms: int = int(_env("AGENT_DEADLINE_MS", "30000"))
    agent_tool_timeout: float = float(_env("AGENT_TOOL_TIMEOUT", "12"))
    agent_context_chars: int = int(_env("AGENT_CONTEXT_CHARS", "12000"))
    # Week 3 迁移开关：loop=手写循环（Week 2），graph=LangGraph 状态机；可随时回滚
    agent_engine: str = _env("AGENT_ENGINE", "loop")
    # 写工具（generate_report）是否先人工确认（HITL，graph 引擎生效）
    agent_require_approval: bool = _env("AGENT_REQUIRE_APPROVAL", "0") == "1"

    # Agent Memory：自动抽取（rule|llm|auto）与长会话滚动摘要阈值
    memory_auto_extract: bool = _env("MEMORY_AUTO_EXTRACT", "1") == "1"
    memory_extract_mode: str = _env("MEMORY_EXTRACT_MODE", "auto").lower()
    memory_compact_threshold: int = int(_env("MEMORY_COMPACT_THRESHOLD", "12"))

    # Week 4：Tracing（span 落 meta.db，面板 /traces）
    trace_enabled: bool = _env("TRACE_ENABLED", "1") == "1"
    # 头部采样率：开发 1.0 全采；生产建议 0.1（错误/慢请求仍会强制保留）
    trace_sample_rate: float = float(_env("TRACE_SAMPLE_RATE", "1.0"))
    # 根 span 超过这个毫秒数→整条 trace 强制保留（慢点不丢）
    trace_slow_ms: int = int(_env("TRACE_SLOW_MS", "3000"))
    # 成本单价：元/百万 token，默认 DeepSeek 标准价（按需改，不写死）
    trace_price_in: float = float(_env("TRACE_PRICE_IN_PER_M", "2"))
    trace_price_out: float = float(_env("TRACE_PRICE_OUT_PER_M", "8"))

    # Week 4 Day 27：安全边界
    # HTTP 与 Agent 工具默认只能检索这些密级；越权请求直接 403/拒绝
    http_allowed_levels: tuple[str, ...] = tuple(
        x.strip() for x in _env("HTTP_ALLOWED_LEVELS", "public").split(",") if x.strip())
    # 管理接口（trace 面板/详情）令牌；空=不启用（开发默认），生产必须设置
    admin_token: str = _env("ADMIN_TOKEN")

    recall_k: int = int(_env("TOP_K_RECALL", str(_YAML.get("retrieve", {}).get("recall_k", 30))))
    final_k: int = int(_env("TOP_K_FINAL", str(_YAML.get("retrieve", {}).get("final_k", 8))))
    use_rerank: bool = _env("USE_RERANK", str(_YAML.get("retrieve", {}).get("use_rerank", "false"))).lower() == "true"
    rrf_k: int = int(_YAML.get("retrieve", {}).get("rrf_k", 60))

    chunk_max_tokens: int = int(_YAML.get("chunk", {}).get("max_tokens", 800))
    chunk_overlap: int = int(_YAML.get("chunk", {}).get("overlap", 100))
    chunk_min_chars: int = int(_YAML.get("chunk", {}).get("min_chars", 40))

    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(ROOT / "data"))))

    def ensure_dirs(self) -> None:
        for p in (self.data_dir / "raw", self.data_dir / "index", self.data_dir / "eval"):
            p.mkdir(parents=True, exist_ok=True)


settings = Settings()
