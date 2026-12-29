# ETF 投研 Agent

在同一次研究中核对行情计算与行业证据，查看研报写入前的审批与恢复。

[部署指南 · 自备数据与模型](#部署与模型配置)

[![点击播放 ETF-RAG-Agent 项目演示](demo/cover.jpg)](https://chinalyn.github.io/ETF-RAG-Agent/)

**[▶ 在线播放 · 02:21](https://chinalyn.github.io/ETF-RAG-Agent/)** · [下载 MP4](https://github.com/ChinaLyn/ETF-RAG-Agent/raw/refs/heads/main/demo/ETF-Agent.mp4) · [演示目录](demo/)

[回放操作与证据](demo/README.md) · [历史研报](demo/515880.html) · [架构与数据](docs/architecture.md) · [检索评测](docs/evaluation.md)

研究员拿到一个行业观点后，需要区分可计算的指标和需要查证的判断。本项目把行情计算交给 DuckDB，把新闻与研报检索交给知识库，在同一次运行中保留 SQL、返回值、原文片段与引用。涉及写入的研报任务可以暂停，由人决定是否继续。

## 按时间查看运行过程

| 位置 | 操作 | 可以核对的内容 |
|---|---|---|
| 00:12 | 提交混合问题 | 一次资料检索和两次行情计算 |
| 00:37 | 展开工具结果 | 观察窗口、起止日、样本数与最大回撤 |
| 00:51 | 核对上下文 | 字符预算、截断计数、最终选用的证据 |
| 01:17 | 请求生成研报 | 审批前的写工具参数，拒绝后恢复同一次运行 |
| 01:42 | 进入研报库 | 历史样例的截止日期、图表与附录 |

## 在本机回放

在项目根目录执行以下命令。只需 Python 3.10 或更新版本。

```sh
python3 demo/replay.py
```

打开 <http://127.0.0.1:18720/agent/ui>，按 [案例说明](demo/README.md) 复制问题。回放只读取仓库内的实测事件，服务仅绑定本机。按 Ctrl+C 结束。视频及样例仅用于软件演示，不构成投资建议。

## 源码导读

- [路由与指标计算](app/agent/router.py) 负责识别意图和选择 SQL 模板。可对照 [工具实现](app/agent/tools.py) 审核参数与执行边界。
- [上下文组装](app/agent/context.py) 为系统提示和问题预留空间，依次纳入工具输出、检索片段和历史。按完整内容去重，筛选后再编号，避免两条参数不同的查询被当成同一条。
- [LangGraph 执行图](app/agent/graph.py) 按运行 ID 保存检查点。写工具触发中断，经审批决定恢复。另有 [多角色协作图](app/agent/multi.py)，本片展示的是带审批的主执行图。
- [索引构建](app/ingest/indexer.py) 与 [后台任务](scripts/worker.py) 分别处理分块、向量写入和待补偿任务。评测问题位于 data/eval。

## 部署与模型配置

**完整投研需要自备数据。** 仓库提供[离线回放](demo/README.md)，不含历史源库、个人上传件或密钥。只看演示可以跳过以下步骤。

### 1. 准备本地数据库

安装 Docker 和 Compose。在下载并解压后的项目根目录执行 `cp .env.example .env`（Windows PowerShell 用 `Copy-Item .env.example .env`）。已有 `.env` 时直接编辑。下方示例请替换同名配置，密钥只填在自己的 `.env` 中，切勿提交。 创建挂载目录。

```sh
mkdir -p data/etcd data/minio data/milvus data/source
```

将自己有权使用的 SQLite 源库放到 `data/source/policy.db`。已有数据库也可将 `SOURCE_DIR` 改为其所在目录的绝对路径，`SOURCE_DB` 写容器内路径，例如文件名为 `finance.db` 时填 `/data/source/finance.db`。建议使用独立目录，整个目录将只读挂载到容器。

| 功能 | 需要准备的源数据 | 系统维护的存储 |
|---|---|---|
| 新闻、政策、研报检索 | 对照 [文本映射 SPEC](app/ingest/text_sources.py) 准备表和字段，例如 news 的 id、title、content、publish_time、url | SQLite 保存元数据，Milvus 保存分块向量 |
| 行情计算 | 按 [行情同步表](app/ingest/market_sync.py) 准备 etf_daily、etf_holding 等对应数据 | DuckDB 保存行情表 |

空文件或把任意数据库改名为 policy.db 都无法补齐数据。没有源库时可先用自己的文档测试检索，源库增量采集和行情分析需要另行准备数据。

### 2. 选择文本模型

**方案 A · 云端**　使用自己的 DeepSeek 和百炼账号分别创建密钥。按模板保留模型和地址，确认账户有对应模型的调用权限。

```dotenv
LLM_MODE=cloud
DEEPSEEK_API_KEY=替换为你的DeepSeek密钥
DASHSCOPE_API_KEY=替换为你的百炼密钥
VISION_ENABLED=0
```

**方案 B · 自己的 Ollama**　在运行项目的电脑上安装 [Ollama](https://ollama.com/download) 并启动应用。命令行安装可用 `ollama serve` 启动，服务已运行时跳过。另开终端执行以下命令。

```sh
ollama list
# 已有合适模型可跳过下载
ollama pull qwen3-vl:8b-instruct
curl http://127.0.0.1:11434/api/tags
```

把下面的示例模型名换成你在 `ollama list` 中看到的完整名称（含标签）。

```dotenv
LLM_MODE=local
LLM_LOCAL_BASE_URL=http://host.docker.internal:11434/v1
LLM_LOCAL_API_KEY=ollama
LLM_LOCAL_MODEL=qwen3-vl:8b-instruct
LLM_LOCAL_TIMEOUT=300
AGENT_DEADLINE_MS=300000
LLM_FALLBACK_CLOUD=0
DEEPSEEK_API_KEY=
```

`ollama` 是无鉴权接口的占位值。容器内的 `host.docker.internal` 指向运行 Docker 的电脑。直接用 Python 在本机运行时改用 `127.0.0.1`。若模型在另一台机器，换成你有权访问的服务地址和端口。Linux 上若宿主机能访问但容器连接失败，请检查 Ollama 的监听地址及防火墙，仅允许受信任的网络访问，避免将 11434 端口暴露到公网。

默认使用规则规划。若模型支持结构化 JSON，可加 `AGENT_PLANNER=llm` 使用模型规划。要体验演示中的执行图和写入审批，设置 `AGENT_ENGINE=graph` 和 `AGENT_REQUIRE_APPROVAL=1`。仅希望本地生成时保留 `local`，`auto` 会把复杂任务、长提示或结构化请求交给云端。

### 3. 单独选择向量化与图片解析

- **百炼向量化**　模板默认使用 `text-embedding-v4`，本地生成也要填写自己的 `DASHSCOPE_API_KEY`。文档分块和检索问题会发送到百炼。
- **自己的向量服务**　若要让分块和查询也留在本机，先部署支持批量输入的 OpenAI 兼容向量模型。按下例配置，模型名和输出维度按自己的服务填写。代码用 `dashscope` 选择[兼容请求格式](app/rag/embedder.py)，实际请求发往 `DASHSCOPE_BASE` 下的 `/embeddings`。请使用该服务的密钥，无鉴权时填占位值，切勿将云端密钥发给其他服务。

```dotenv
EMBED_PROVIDER=dashscope
DASHSCOPE_BASE=http://host.docker.internal:11434/v1
DASHSCOPE_API_KEY=ollama
EMBED_MODEL=替换为你已安装的向量模型名
EMBED_DIM=1024
```

上例假设模型输出 1024 维。切换向量模型时请使用新的索引和元数据库，重新入库，避免混用不同模型的向量。`EMBED_PROVIDER=hash` 仅适合流程测试。

- **图片与扫描件**　需要时设置 `VISION_ENABLED=1`、`VISION_API=ollama`、`VISION_BASE_URL=http://host.docker.internal:11434`（不带 `/v1`），并将 `VISION_MODEL` 设为自己安装的视觉模型，例如 `qwen3-vl:8b-instruct`。

### 4. 启动与验证

```sh
docker compose up -d --build
docker compose ps
docker compose exec api python scripts/collect_cli.py --status
docker compose exec api python scripts/sync_market.py --status
curl http://127.0.0.1:8010/readyz
```

打开[投研工作台](http://127.0.0.1:8010/)。修改 .env 后重新执行启动命令。若出现 `vectors_empty`，查看 `docker compose logs --tail=80 worker`，检查源库挂载、数据量和向量配置。若拉取 etcd 或 MinIO 时提示 `manifest unknown`，请先核对 [Compose](docker-compose.yml) 中的 Bitnami 镜像标签在你的镜像源是否可用，构建时还需联网安装依赖。
