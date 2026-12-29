# 一次混合投研请求如何执行

以 [515880 案例](../demo/README.md) 为例，用户同时查询近一年收益、最大回撤和光模块行业动态。计算与检索分别保留证据，回答可以逐条回查。

```mermaid
flowchart LR
  U[用户问题] --> P[意图路由与计划]
  P --> S[新闻和研报检索]
  P --> Q[行情 SQL]
  S --> C[上下文与引用]
  Q --> C
  C --> A[回答与运行记录]
  P --> H{写操作审批}
  H -->|同意| W[执行写工具]
  H -->|拒绝| K[跳过并记录]
```

## 如何核对来源

| 存储 | 负责的数据 | 代码入口 |
|---|---|---|
| SQLite | 文档、正文分块、索引状态、运行步骤与引用 | [meta.py](../app/ingest/meta.py) |
| Milvus | 向量及检索过滤字段，用分块 ID 回查正文 | [store.py](../app/rag/store.py) |
| DuckDB | 基金行情、持仓和复权事件等数值数据 | [market_sync.py](../app/ingest/market_sync.py) |

[索引器](../app/ingest/indexer.py) 先记录分块，批量写向量后再标记完成。中断留下的待写入分块可由后台任务补偿。已标记完成但底层向量丢失时，需要另做 ID 对账。

[上下文组装器](../app/agent/context.py) 优先保留工具观测，随后纳入检索结果和对话历史，按字符预算裁剪。资料选定后再分配引用编号。案例中可在 [运行事件](../demo/case/mixed) 找到两条 query_duckdb 结果、检索片段与 context 统计。

## 写操作在哪里暂停

[LangGraph 主执行图](../app/agent/graph.py) 用 run_id 关联检查点。开启审批后，包含写工具的计划在执行前暂停。对照 [暂停事件](../demo/case/write) 和 [恢复事件](../demo/case/reject)，可以看到同一个运行收到拒绝决定，跳过研报写入。录屏中的历史研报属于此前已归档的独立样例。

## 部署边界

[启动步骤](../README.md#完整服务) 默认仅将服务端口绑定在本机。使用自己的语料和模型配置，按实际部署设置 ADMIN_TOKEN 及 HTTP_ALLOWED_LEVELS。向量模型或维度更换时，请使用相匹配的集合并重新索引。
