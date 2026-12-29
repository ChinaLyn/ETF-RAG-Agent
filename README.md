# ETF 投研 Agent

在同一次研究中核对行情计算与行业证据，查看研报写入前的审批与恢复。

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

## 完整服务

使用 Docker Compose 启动 API、后台 Worker、Milvus、etcd 和 MinIO。镜像构建时按 requirements-graph.txt 联网安装 LangGraph。先创建环境文件和绑定目录。

```sh
cp .env.example .env
mkdir -p data/etcd data/minio data/milvus data/source
```

在 .env 中配置模型服务与嵌入密钥。演示所用执行图对应 AGENT_ENGINE=graph 和 AGENT_REQUIRE_APPROVAL=1。若启用源库采集，把自有、符合项目表结构的 policy.db 放在 data/source 下，或设置 SOURCE_DIR。确认配置后运行 docker compose up -d --build。完整服务入口为 <http://localhost:8010/>。首次构建需要联网。

为保护数据，仓库不含生产数据库、用户上传件、个人配置和历史会话库。新部署不会自动拥有片中的历史语料，复核原案例请用离线回放。
