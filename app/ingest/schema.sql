-- rag-agent 元数据库（SQLite）
-- 与 数据库设计.md 3.x 一致。v0.1 不建 chunks_fts（v0.2 再加）。
-- 注意：SQLite 外键默认关闭，连接时必须 PRAGMA foreign_keys=ON —— 见 app/ingest/meta.py。

-- ── 3.1 文档台账 ────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS documents (
    id            INTEGER PRIMARY KEY,
    doc_key       TEXT NOT NULL,
    origin        TEXT NOT NULL,
    doc_type      TEXT NOT NULL,
    plane         TEXT NOT NULL DEFAULT 'text',
    media         TEXT NOT NULL DEFAULT '',
    source_ref    TEXT NOT NULL DEFAULT '',
    title         TEXT NOT NULL DEFAULT '',
    url           TEXT NOT NULL DEFAULT '',
    published_at  TEXT NOT NULL DEFAULT '',
    content_hash  TEXT NOT NULL DEFAULT '',
    storage_path  TEXT NOT NULL DEFAULT '',
    mime          TEXT NOT NULL DEFAULT '',
    size_bytes    INTEGER NOT NULL DEFAULT 0,
    pages         INTEGER NOT NULL DEFAULT 0,
    has_text_layer INTEGER NOT NULL DEFAULT 0,
    duration_sec  INTEGER NOT NULL DEFAULT 0,
    lang          TEXT NOT NULL DEFAULT 'zh',
    access_level  TEXT NOT NULL DEFAULT 'public',
    modality      TEXT NOT NULL DEFAULT 'text',
    extractor     TEXT NOT NULL DEFAULT '',
    status        TEXT NOT NULL DEFAULT 'pending',
    retry_count   INTEGER NOT NULL DEFAULT 0,
    error         TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at    TEXT NOT NULL DEFAULT (datetime('now')),
    deleted_at    TEXT
);
-- 唯一性只约束未删除的行：软删后可重新导入同一个 doc_key
CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_key ON documents(doc_key) WHERE deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS ix_documents_status ON documents(status);
CREATE INDEX IF NOT EXISTS ix_documents_media  ON documents(media, published_at);
CREATE INDEX IF NOT EXISTS ix_documents_hash   ON documents(content_hash);
CREATE INDEX IF NOT EXISTS ix_documents_access ON documents(access_level);
CREATE INDEX IF NOT EXISTS ix_documents_plane  ON documents(plane, doc_type);
CREATE INDEX IF NOT EXISTS ix_documents_origin ON documents(origin);

-- ── 3.2 块 ─────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS chunks (
    id            TEXT PRIMARY KEY,
    doc_id        INTEGER NOT NULL,
    seq           INTEGER NOT NULL,
    text          TEXT NOT NULL,
    heading       TEXT NOT NULL DEFAULT '',
    title         TEXT NOT NULL DEFAULT '',
    modality      TEXT NOT NULL DEFAULT 'text',
    extractor     TEXT NOT NULL DEFAULT '',
    parent_id     TEXT,
    access_level  TEXT NOT NULL DEFAULT 'public',
    page          INTEGER NOT NULL DEFAULT 0,
    t_start       REAL NOT NULL DEFAULT 0,
    t_end         REAL NOT NULL DEFAULT 0,
    char_len      INTEGER NOT NULL DEFAULT 0,
    token_count   INTEGER NOT NULL DEFAULT 0,
    embed_model   TEXT NOT NULL DEFAULT '',
    embed_dim     INTEGER NOT NULL DEFAULT 0,
    chunk_params  TEXT NOT NULL DEFAULT '',
    updated_at    TEXT NOT NULL DEFAULT (datetime('now')),
    indexed_at    TEXT,
    FOREIGN KEY (doc_id) REFERENCES documents(id),
    FOREIGN KEY (parent_id) REFERENCES chunks(id),
    CONSTRAINT uq_chunks_doc_seq UNIQUE (doc_id, seq)
);
CREATE INDEX IF NOT EXISTS ix_chunks_doc      ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS ix_chunks_model    ON chunks(embed_model);
CREATE INDEX IF NOT EXISTS ix_chunks_parent   ON chunks(parent_id);
CREATE INDEX IF NOT EXISTS ix_chunks_access   ON chunks(access_level);
CREATE INDEX IF NOT EXISTS ix_chunks_modality ON chunks(modality);
-- 补偿任务扫描条件：写 SQLite 成功但没写进 Milvus 的块
CREATE INDEX IF NOT EXISTS ix_chunks_pending  ON chunks(indexed_at) WHERE indexed_at IS NULL;

-- ── 3.4 异步任务（统一） ────────────────────────────────────────
CREATE TABLE IF NOT EXISTS jobs (
    id          INTEGER PRIMARY KEY,
    kind        TEXT NOT NULL,
    ref_id      INTEGER NOT NULL,
    ref_table   TEXT NOT NULL DEFAULT '',
    stage       TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'queued',
    attempt     INTEGER NOT NULL DEFAULT 0,
    priority    INTEGER NOT NULL DEFAULT 0,
    error       TEXT NOT NULL DEFAULT '',
    latency_ms  INTEGER NOT NULL DEFAULT 0,
    -- Day 28：幂等键 / 参数 / 结果 / 退避 / 租约心跳
    idem_key    TEXT NOT NULL DEFAULT '',
    payload     TEXT NOT NULL DEFAULT '{}',
    result      TEXT NOT NULL DEFAULT '',
    run_after   TEXT,
    heartbeat_at TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    started_at  TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_jobs_status ON jobs(kind, status, priority);
CREATE INDEX IF NOT EXISTS ix_jobs_ref    ON jobs(ref_table, ref_id);
-- R-jobs：同一个 ref 只允许有一条未完成任务
CREATE UNIQUE INDEX IF NOT EXISTS uq_jobs_active
    ON jobs(kind, ref_table, ref_id) WHERE status IN ('queued', 'running');

-- ── 3.5 上传原件 ───────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS uploads (
    id          INTEGER PRIMARY KEY,
    doc_id      INTEGER NOT NULL,
    sha256      TEXT NOT NULL,
    filename    TEXT NOT NULL,
    ext         TEXT NOT NULL,
    size_bytes  INTEGER NOT NULL DEFAULT 0,
    path        TEXT NOT NULL,
    uploaded_at TEXT NOT NULL DEFAULT (datetime('now')),
    CONSTRAINT uq_uploads_sha UNIQUE (sha256),
    FOREIGN KEY (doc_id) REFERENCES documents(id)
);

-- ── 3.6 采集游标 ───────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS sources (
    name         TEXT PRIMARY KEY,
    kind         TEXT NOT NULL,
    cursor       TEXT NOT NULL DEFAULT '',
    last_run_at  TEXT,
    interval_min INTEGER NOT NULL DEFAULT 15,
    enabled      INTEGER NOT NULL DEFAULT 1
);

-- ── 3.7 评测集 ─────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS eval_cases (
    id               INTEGER PRIMARY KEY,
    question         TEXT NOT NULL,
    expected_doc_ids TEXT NOT NULL DEFAULT '[]',
    kind             TEXT NOT NULL DEFAULT 'text',
    created_at       TEXT NOT NULL DEFAULT (datetime('now'))
);

-- ── 3.8 会话 ───────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS sessions (
    id         TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL DEFAULT 'local',
    title      TEXT NOT NULL DEFAULT '',
    meta       TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS ix_sessions_user ON sessions(user_id, updated_at);

-- ── 3.9 消息 ───────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY,
    session_id  TEXT NOT NULL,
    role        TEXT NOT NULL,
    content     TEXT NOT NULL DEFAULT '',
    tool_name   TEXT NOT NULL DEFAULT '',
    tool_args   TEXT NOT NULL DEFAULT '{}',
    tool_result TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'ok',
    tokens_in   INTEGER NOT NULL DEFAULT 0,
    tokens_out  INTEGER NOT NULL DEFAULT 0,
    latency_ms  INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (session_id) REFERENCES sessions(id)
);
CREATE INDEX IF NOT EXISTS ix_messages_session ON messages(session_id, id);

-- ── 3.10 对话引用 ──────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS message_citations (
    id          INTEGER PRIMARY KEY,
    message_id  INTEGER NOT NULL,
    kind        TEXT NOT NULL DEFAULT 'text',
    chunk_id    TEXT NOT NULL DEFAULT '',
    doc_id      INTEGER,
    rank        INTEGER NOT NULL DEFAULT 0,
    score       REAL NOT NULL DEFAULT 0,
    source      TEXT NOT NULL DEFAULT 'vector',
    quote       TEXT NOT NULL DEFAULT '',
    used        INTEGER NOT NULL DEFAULT 1,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (message_id) REFERENCES messages(id),
    FOREIGN KEY (doc_id) REFERENCES documents(id)
);
CREATE INDEX IF NOT EXISTS ix_citations_message ON message_citations(message_id, rank);
CREATE INDEX IF NOT EXISTS ix_citations_chunk   ON message_citations(chunk_id);

-- ── 3.11 长对话压缩 ────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS session_context (
    session_id TEXT PRIMARY KEY,
    summary    TEXT NOT NULL DEFAULT '',
    last_compacted_message_id INTEGER NOT NULL DEFAULT 0,
    turns_kept INTEGER NOT NULL DEFAULT 10,
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (session_id) REFERENCES sessions(id)
);

-- ── 3.12 报告 ──────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS reports (
    id               INTEGER PRIMARY KEY,
    session_id       TEXT,
    trigger_message  INTEGER,
    template_id      TEXT NOT NULL,
    template_version INTEGER NOT NULL DEFAULT 1,
    title            TEXT NOT NULL,
    params           TEXT NOT NULL DEFAULT '{}',
    status           TEXT NOT NULL DEFAULT 'draft',
    data_snapshot    TEXT NOT NULL DEFAULT '',
    narrative_md     TEXT NOT NULL DEFAULT '',
    output_path      TEXT NOT NULL DEFAULT '',
    error            TEXT NOT NULL DEFAULT '',
    created_at       TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at      TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions(id)
);
CREATE INDEX IF NOT EXISTS ix_reports_session ON reports(session_id, created_at);
CREATE INDEX IF NOT EXISTS ix_reports_status  ON reports(status);

-- ── 3.13 报告资产 ──────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS report_assets (
    id          INTEGER PRIMARY KEY,
    report_id   INTEGER NOT NULL,
    kind        TEXT NOT NULL,
    seq         INTEGER NOT NULL DEFAULT 0,
    title       TEXT NOT NULL DEFAULT '',
    caption     TEXT NOT NULL DEFAULT '',
    path        TEXT NOT NULL DEFAULT '',
    code        TEXT NOT NULL DEFAULT '',
    output_json TEXT NOT NULL DEFAULT '',
    model_name  TEXT NOT NULL DEFAULT '',
    data_range  TEXT NOT NULL DEFAULT '',
    source      TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'ok',
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (report_id) REFERENCES reports(id)
);
CREATE INDEX IF NOT EXISTS ix_assets_report ON report_assets(report_id, seq);

-- ── 3.14 报告引用 ──────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS report_citations (
    id         INTEGER PRIMARY KEY,
    report_id  INTEGER NOT NULL,
    kind       TEXT NOT NULL,
    chunk_id   TEXT NOT NULL DEFAULT '',
    doc_id     TEXT NOT NULL DEFAULT '',
    page       INTEGER NOT NULL DEFAULT 0,
    asset_id   INTEGER,
    sql_hash   TEXT NOT NULL DEFAULT '',
    quote      TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (report_id) REFERENCES reports(id)
);
CREATE INDEX IF NOT EXISTS ix_citations_report ON report_citations(report_id);

-- ── 3.15 Agent 运行与步骤（Week 1：可回放、可恢复）─────────────────
-- 一次 /agent/run 对应一行 agent_runs；每个 plan / 工具调用 / 回答对应一行 agent_steps。
-- step_key = sha1(kind|name|args)：恢复时用它跳过已完成步骤（幂等重放）。
CREATE TABLE IF NOT EXISTS agent_runs (
    id          TEXT PRIMARY KEY,
    session_id  TEXT,
    question    TEXT NOT NULL,
    planner     TEXT NOT NULL DEFAULT 'rule',
    intent      TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'running',   -- running|awaiting_approval|done|error|timeout|cancelled
    answer      TEXT NOT NULL DEFAULT '',
    error       TEXT NOT NULL DEFAULT '',
    turns       INTEGER NOT NULL DEFAULT 0,
    tokens_in   INTEGER NOT NULL DEFAULT 0,
    tokens_out  INTEGER NOT NULL DEFAULT 0,
    latency_ms  INTEGER NOT NULL DEFAULT 0,
    deadline_ms INTEGER NOT NULL DEFAULT 0,
    meta        TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at  TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions(id)
);
CREATE INDEX IF NOT EXISTS ix_agent_runs_session ON agent_runs(session_id, created_at);
CREATE INDEX IF NOT EXISTS ix_agent_runs_status  ON agent_runs(status, created_at);

CREATE TABLE IF NOT EXISTS agent_steps (
    id          INTEGER PRIMARY KEY,
    run_id      TEXT NOT NULL,
    seq         INTEGER NOT NULL,
    kind        TEXT NOT NULL,             -- plan|tool|observation|replan|answer|error
    name        TEXT NOT NULL DEFAULT '',
    step_key    TEXT NOT NULL DEFAULT '',  -- sha1(kind|name|args)
    args        TEXT NOT NULL DEFAULT '{}',
    result      TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'running',   -- running|ok|error|skipped
    error       TEXT NOT NULL DEFAULT '',
    latency_ms  INTEGER NOT NULL DEFAULT 0,
    tokens_in   INTEGER NOT NULL DEFAULT 0,
    tokens_out  INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at TEXT,
    FOREIGN KEY (run_id) REFERENCES agent_runs(id),
    CONSTRAINT uq_agent_steps_run_seq UNIQUE (run_id, seq)
);
CREATE INDEX IF NOT EXISTS ix_agent_steps_run ON agent_steps(run_id, seq);
CREATE INDEX IF NOT EXISTS ix_agent_steps_key ON agent_steps(run_id, step_key);

-- ── 3.16 Agent 记忆（Week 2）─────────────────────────────────────
-- 写入前先去重/冲突判定：同 key 同值只更新置信度；同 key 不同值默认落
-- conflicted，不覆盖旧记忆；显式 resolve 时才把旧的标 superseded。
CREATE TABLE IF NOT EXISTS memories (
    id            INTEGER PRIMARY KEY,
    scope         TEXT NOT NULL DEFAULT 'session',  -- session|project|user
    scope_id      TEXT NOT NULL DEFAULT '',
    kind          TEXT NOT NULL DEFAULT 'preference', -- preference|fact|project
    key           TEXT NOT NULL,
    value         TEXT NOT NULL,
    source        TEXT NOT NULL DEFAULT 'user',
    confidence    REAL NOT NULL DEFAULT 0.7,
    status        TEXT NOT NULL DEFAULT 'active',   -- active|conflicted|superseded|deleted|expired
    supersedes_id INTEGER,
    expires_at    TEXT,
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at    TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (supersedes_id) REFERENCES memories(id)
);
CREATE INDEX IF NOT EXISTS ix_memories_lookup ON memories(scope, scope_id, key, status);
CREATE INDEX IF NOT EXISTS ix_memories_status ON memories(status, expires_at);

-- ── 3.17 MCP 调用审计（Week 2）──────────────────────────────────
CREATE TABLE IF NOT EXISTS mcp_calls (
    id          INTEGER PRIMARY KEY,
    method      TEXT NOT NULL,
    tool        TEXT NOT NULL DEFAULT '',
    args_digest TEXT NOT NULL DEFAULT '',   -- sha1(args) 前 16 位，不存原文
    ok          INTEGER NOT NULL DEFAULT 1,
    error       TEXT NOT NULL DEFAULT '',
    latency_ms  INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS ix_mcp_calls_tool ON mcp_calls(tool, created_at);

-- ── 3.18 Trace span（Week 4 Day 26）────────────────────────────
-- 与 agent_steps 分工：agent_steps 是业务回放（计划/工具/答案），
-- trace_spans 是跨组件时间线（HTTP/检索/LLM/工具/报告，含 token 与成本）。
-- 一条 trace 的 span 在根 span 结束时一次性写入，forced=1 表示未命中采样
-- 但因错误/慢请求被强制保留。
CREATE TABLE IF NOT EXISTS trace_spans (
    id          INTEGER PRIMARY KEY,
    trace_id    TEXT NOT NULL,
    span_id     TEXT NOT NULL,
    parent_id   TEXT NOT NULL DEFAULT '',
    name        TEXT NOT NULL,
    kind        TEXT NOT NULL DEFAULT 'generic',
    start_ms    INTEGER NOT NULL,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    status      TEXT NOT NULL DEFAULT 'ok',
    tokens_in   INTEGER NOT NULL DEFAULT 0,
    tokens_out  INTEGER NOT NULL DEFAULT 0,
    cost_yuan   REAL NOT NULL DEFAULT 0,
    attrs       TEXT NOT NULL DEFAULT '{}',
    error       TEXT NOT NULL DEFAULT '',
    forced      INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS ix_trace_spans_trace ON trace_spans(trace_id, start_ms);
CREATE INDEX IF NOT EXISTS ix_trace_spans_kind ON trace_spans(kind, start_ms);
CREATE INDEX IF NOT EXISTS ix_trace_spans_start ON trace_spans(start_ms);

-- ── 汇总视图 ───────────────────────────────────────────────────
CREATE VIEW IF NOT EXISTS v_source_stats AS
SELECT origin, doc_type, plane,
       COUNT(*) AS docs,
       MIN(published_at) AS earliest,
       MAX(published_at) AS latest
FROM documents
WHERE deleted_at IS NULL
GROUP BY origin, doc_type, plane;

CREATE VIEW IF NOT EXISTS v_modality_stats AS
SELECT d.plane, d.doc_type, c.modality, c.extractor,
       COUNT(*) AS chunks, SUM(c.token_count) AS tokens
FROM chunks c JOIN documents d ON d.id = c.doc_id
GROUP BY d.plane, d.doc_type, c.modality, c.extractor;

CREATE VIEW IF NOT EXISTS v_plane_stats AS
SELECT plane, doc_type, COUNT(*) AS docs, SUM(pages) AS pages
FROM documents WHERE deleted_at IS NULL
GROUP BY plane, doc_type;