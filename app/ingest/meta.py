"""SQLite 元数据库：连接、建表、CRUD。

**所有 SQL 只出现在这个文件里** —— 日后迁 Postgres 只改这里（设计文档第 7 节）。
业务代码不拼 SQL，只调这里的函数。

三条必须遵守的 PRAGMA（设计文档 6.2 / 漏洞 4）：
  * foreign_keys=ON   —— SQLite 默认关闭，漏了所有外键静默失效
  * journal_mode=WAL  —— api 读、worker 写并发
  * busy_timeout      —— 写冲突时等待而不是立刻报 database is locked
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from app.config import settings

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def content_hash(text: str) -> str:
    """正文指纹，用于跨源去重（R5）。"""
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()


def _db_path() -> Path:
    p = Path(settings.meta_db)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@contextmanager
def conn() -> Iterator[sqlite3.Connection]:
    """一次事务。异常回滚，否则提交。"""
    c = sqlite3.connect(_db_path(), timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    c.execute("PRAGMA busy_timeout=10000")
    c.execute("PRAGMA journal_mode=WAL")
    try:
        yield c
        c.commit()
    except Exception:
        c.rollback()
        raise
    finally:
        c.close()


def init_db() -> None:
    """幂等建表（schema.sql 全部 IF NOT EXISTS）。

    FTS 单独建：老版本 SQLite 没有 trigram 时降级为 LIKE 检索，而不是整个库
    建不起来。外部内容表建好后需要 rebuild 一次才能索引历史块，用 user_version
    标记，只重建一次（之后的增量由触发器维护）。
    """
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with conn() as c:
        c.executescript(sql)
        _migrate_jobs(c)
        _init_fts(c)


# Day 28：jobs 加列不重建表。老库 executescript 不会给已有表加列，
# 而新列上的唯一索引又必须在加列之后再建，所以放这里。
_JOB_COLUMNS = {
    "idem_key": "TEXT NOT NULL DEFAULT ''",
    "payload": "TEXT NOT NULL DEFAULT '{}'",
    "result": "TEXT NOT NULL DEFAULT ''",
    "run_after": "TEXT",
    "heartbeat_at": "TEXT",
}


def _migrate_jobs(c: sqlite3.Connection) -> None:
    cols = {r[1] for r in c.execute("pragma table_info(jobs)")}
    for name, ddl in _JOB_COLUMNS.items():
        if name not in cols:
            c.execute(f"alter table jobs add column {name} {ddl}")
    c.execute("create unique index if not exists uq_jobs_idem "
              "on jobs(idem_key) where idem_key <> ''")
    c.execute("create index if not exists ix_jobs_ready "
              "on jobs(kind, status, run_after, priority, id)")


_FTS_DDL = [
    """CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
           text, title, heading,
           content='chunks', content_rowid='rowid',
           tokenize='trigram')""",
    """CREATE TRIGGER IF NOT EXISTS trg_chunks_fts_ai AFTER INSERT ON chunks BEGIN
           INSERT INTO chunks_fts(rowid, text, title, heading)
           VALUES (new.rowid, new.text, new.title, new.heading);
       END""",
    """CREATE TRIGGER IF NOT EXISTS trg_chunks_fts_ad AFTER DELETE ON chunks BEGIN
           INSERT INTO chunks_fts(chunks_fts, rowid, text, title, heading)
           VALUES ('delete', old.rowid, old.text, old.title, old.heading);
       END""",
    """CREATE TRIGGER IF NOT EXISTS trg_chunks_fts_au
       AFTER UPDATE OF text, title, heading ON chunks BEGIN
           INSERT INTO chunks_fts(chunks_fts, rowid, text, title, heading)
           VALUES ('delete', old.rowid, old.text, old.title, old.heading);
           INSERT INTO chunks_fts(rowid, text, title, heading)
           VALUES (new.rowid, new.text, new.title, new.heading);
       END""",
]
_FTS_VERSION = 1


def _init_fts(c: sqlite3.Connection) -> None:
    existed = bool(c.execute(
        "select 1 from sqlite_master where type='table' and name='chunks_fts'").fetchone())
    try:
        for ddl in _FTS_DDL:
            c.execute(ddl)
    except sqlite3.OperationalError:
        return                    # 无 FTS5/trigram：search_chunks_fts 回退 LIKE
    version = c.execute("pragma user_version").fetchone()[0]
    if not existed or version < _FTS_VERSION:
        c.execute("insert into chunks_fts(chunks_fts) values('rebuild')")
        c.execute(f"pragma user_version={_FTS_VERSION}")


# ── documents ──────────────────────────────────────────────────────────
def find_document(doc_id: int) -> dict | None:
    with conn() as c:
        r = c.execute("select * from documents where id=? and deleted_at is null", (doc_id,)).fetchone()
    return dict(r) if r else None


def find_by_hash(chash: str) -> dict | None:
    """R5：同一正文被转载时，复用已有文档而不是新建。"""
    if not chash:
        return None
    with conn() as c:
        r = c.execute(
            "select * from documents where content_hash=? and deleted_at is null order by id limit 1",
            (chash,)).fetchone()
    return dict(r) if r else None


def find_by_key(doc_key: str) -> dict | None:
    with conn() as c:
        r = c.execute(
            "select * from documents where doc_key=? and deleted_at is null", (doc_key,)).fetchone()
    return dict(r) if r else None


def create_document(**kw: Any) -> int:
    kw.setdefault("content_hash", content_hash(kw.get("text", "")) if kw.get("text") else "")
    kw.pop("text", None)          # documents 不存正文
    cols = ", ".join(kw)
    ph = ", ".join("?" * len(kw))
    with conn() as c:
        cur = c.execute(f"insert into documents ({cols}) values ({ph})", tuple(kw.values()))
        return int(cur.lastrowid)


def update_document(doc_id: int, **kw: Any) -> None:
    if not kw:
        return
    kw.pop("text", None)
    sets = ", ".join(f"{k}=?" for k in kw)
    with conn() as c:
        c.execute(f"update documents set {sets}, updated_at=datetime('now') where id=?",
                  (*kw.values(), doc_id))


def set_document_status(doc_id: int, status: str, *, error: str = "", retry: int | None = None) -> None:
    """R1：job 进入终态时回写快照，和 jobs 同事务由调用方保证。"""
    with conn() as c:
        if retry is None:
            c.execute("update documents set status=?, error=?, updated_at=datetime('now') where id=?",
                      (status, error[:2000], doc_id))
        else:
            c.execute(
                "update documents set status=?, error=?, retry_count=?, updated_at=datetime('now') where id=?",
                (status, error[:2000], retry, doc_id))


def soft_delete_document(doc_id: int) -> None:
    """R3：软删文档，同事务清掉它的块。

    块必须一起删：`chunk_id = sha1(doc_key|seq|text)` 只由 doc_key 决定，
    文档软删后同名 doc_key 重新导入（如重传同一文件）会算出相同 chunk_id，
    旧块不删就会撞 `chunks.id` 主键。Milvus 向量由调用方先删（见 purge_document）。
    """
    with conn() as c:
        c.execute("delete from chunks where doc_id=?", (doc_id,))
        c.execute("update documents set deleted_at=datetime('now'), updated_at=datetime('now') where id=?",
                  (doc_id,))


def iter_indexed_documents(limit: int = 500, after_id: int = 0) -> list[dict]:
    """批量重建时按 id 游标翻页，避免一次性载入全部台账。"""
    with conn() as c:
        rows = c.execute(
            "select * from documents where deleted_at is null and id>? order by id limit ?",
            (after_id, limit)).fetchall()
    return [dict(r) for r in rows]


# ── chunks ─────────────────────────────────────────────────────────────
def replace_chunks(doc_id: int, chunks: list[dict]) -> list[str]:
    """删旧插新。

    内容更新时 `chunk_id = sha1(doc_key|seq|text)` 会变，而 `uq_chunks_doc_seq`
    不允许同 seq 直接换 id，所以必须先删后插（漏洞 2 的修法）。
    旧向量不在这里删：等新向量写成功后由 indexer._purge_stale 处理。
    """
    ids = [c["id"] for c in chunks]
    cols = ("id", "doc_id", "seq", "text", "heading", "title", "modality", "extractor",
            "parent_id", "access_level", "page", "char_len", "token_count",
            "embed_model", "embed_dim", "chunk_params")
    rows = [tuple(c.get(k) for k in cols) for c in chunks]
    with conn() as c:
        c.execute("delete from chunks where doc_id=?", (doc_id,))
        if rows:
            ph = ", ".join("?" * len(cols))
            c.executemany(f"insert into chunks ({', '.join(cols)}) values ({ph})", rows)
    return ids


def chunk_ids_of_doc(doc_id: int) -> list[str]:
    with conn() as c:
        return [r[0] for r in c.execute("select id from chunks where doc_id=?", (doc_id,))]


def chunks_of_doc(doc_id: int) -> list[dict]:
    """重建索引时用：正文只存在这里，不重新解析原始文件。"""
    with conn() as c:
        rows = c.execute(
            "select * from chunks where doc_id=? order by seq", (doc_id,)).fetchall()
    return [dict(r) for r in rows]


def count_documents() -> int:
    with conn() as c:
        return int(c.execute(
            "select count(*) n from documents where deleted_at is null").fetchone()["n"])


def pending_count_of_doc(doc_id: int) -> int:
    """该文档还剩多少块没进 Milvus；归零才能把文档标成 indexed。"""
    with conn() as c:
        return int(c.execute(
            "select count(*) n from chunks where doc_id=? and indexed_at is null",
            (doc_id,)).fetchone()["n"])


def count_chunks_of_doc(doc_id: int) -> int:
    with conn() as c:
        return int(c.execute(
            "select count(*) n from chunks where doc_id=?", (doc_id,)).fetchone()["n"])


def count_chunks() -> dict:
    with conn() as c:
        total = int(c.execute("select count(*) n from chunks").fetchone()["n"])
        pending = int(c.execute(
            "select count(*) n from chunks where indexed_at is null").fetchone()["n"])
    return {"total": total, "pending": pending}


def mark_indexed(chunk_ids: list[str], model: str, dim: int) -> None:
    """R2 的最后一步：Milvus 写成功后回填，indexed_at 非空即已入向量库。"""
    if not chunk_ids:
        return
    with conn() as c:
        c.executemany(
            "update chunks set indexed_at=datetime('now'), embed_model=?, embed_dim=? where id=?",
            [(model, dim, cid) for cid in chunk_ids])


def get_chunks(chunk_ids: list[str]) -> dict[str, dict]:
    """检索命中后回表取正文（Milvus 不存 text）。"""
    if not chunk_ids:
        return {}
    ph = ", ".join("?" * len(chunk_ids))
    with conn() as c:
        rows = c.execute(
            f"""select c.*, d.doc_type, d.source_ref, d.url, d.published_at, d.media
                from chunks c join documents d on d.id=c.doc_id
                where c.id in ({ph}) and d.deleted_at is null""",
            chunk_ids).fetchall()
    return {r["id"]: dict(r) for r in rows}


# ── 全文检索（chunks_fts，v0.2）────────────────────────────────────
# trigram 不靠分词，中文可直接用；短于 3 字的关键词 trigram 命中不了，
# 用 LIKE 回退补位。两路结果按「FTS 优先、LIKE 补位」合并，去重按 chunk_id。
_QUERY_STOP = ("最近", "有什么", "有哪些", "怎么样", "怎么", "如何", "为什么",
               "请问", "帮我", "一下", "相关", "情况", "消息", "新闻", "动态",
               "进展", "是什么", "有什么影响", "如何看", "看一下")


def _query_terms(q: str) -> tuple[list[str], str]:
    """返回 (可用于 FTS 的词组, LIKE 回退词)。词组只取 >=3 字的，trigram 才能命中。"""
    clean = re.sub(r"[\s，。！？、,.!?;；:：\"'“”‘’（）()\[\]【】]+", " ", q or "")
    for w in _QUERY_STOP:
        clean = clean.replace(w, " ")
    terms = []
    for tok in clean.split():
        has_cn = bool(re.search(r"[\u4e00-\u9fff]", tok))
        ok = (has_cn and len(tok) >= 3) or (not has_cn and re.fullmatch(r"[A-Za-z0-9_.\-]{3,}", tok))
        if ok:
            terms.append(tok[:40].replace('"', '""'))
    like = max((t for t in clean.split() if len(t) >= 2), key=len, default="")
    if not like:
        like = (q or "").strip()[:30]
    return terms[:4], like


def _fts_rows(match: str, top_k: int, access_levels: list[str] | None) -> list[dict]:
    levels, args = "", []
    if access_levels:
        ph = ", ".join("?" * len(access_levels))
        levels = f" and c.access_level in ({ph})"
        args = list(access_levels)
    sql = f"""select c.id, c.doc_id, c.title, c.text, c.page, c.modality,
                      c.access_level, d.doc_type, d.published_at, d.source_ref, d.url,
                      bm25(chunks_fts, 1.0, 2.0, 1.0) as bm
               from chunks_fts
               join chunks c on c.rowid = chunks_fts.rowid
               join documents d on d.id = c.doc_id
               where chunks_fts match ? and d.deleted_at is null{levels}
               order by bm limit ?"""
    with conn() as c:
        rows = c.execute(sql, [match, *args, int(top_k)]).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["score"] = -float(d.pop("bm") or 0.0)
        out.append(d)
    return out


def _like_rows(term: str, top_k: int, access_levels: list[str] | None,
               skip: set[str]) -> list[dict]:
    levels, args = "", []
    if access_levels:
        ph = ", ".join("?" * len(access_levels))
        levels = f" and c.access_level in ({ph})"
        args = list(access_levels)
    sql = f"""select c.id, c.doc_id, c.title, c.text, c.page, c.modality,
                      c.access_level, d.doc_type, d.published_at, d.source_ref, d.url
               from chunks c join documents d on d.id = c.doc_id
               where (c.text like ? or c.title like ?) and d.deleted_at is null{levels}
               order by c.id limit ?"""
    pat = f"%{term}%"
    with conn() as c:
        rows = c.execute(sql, [pat, pat, *args, int(top_k) + len(skip)]).fetchall()
    out = []
    for r in rows:
        if r["id"] in skip:
            continue
        d = dict(r)
        d["score"] = 0.0
        out.append(d)
        if len(out) >= top_k:
            break
    return out


def search_chunks_fts(query: str, top_k: int = 10,
                      access_levels: list[str] | None = None) -> list[dict]:
    """关键词召回。返回含正文的行（回表已在 SQL 里完成，不再查两次）。"""
    q = (query or "").strip()
    if not q:
        return []
    terms, like = _query_terms(q)
    rows: list[dict] = []
    if terms:
        match = " OR ".join(f'"{t}"' for t in terms)
        try:
            rows = _fts_rows(match, top_k, access_levels)
        except sqlite3.OperationalError:
            rows = []            # FTS 未建（老库）或语法不兼容，走 LIKE
    if len(rows) < max(top_k // 2, 3) and like:
        seen = {r["id"] for r in rows}
        rows += _like_rows(like, top_k - len(rows), access_levels, seen)
    return rows[:top_k]


def pending_chunks(limit: int = 200) -> list[dict]:
    """R2 的补偿扫描：写进 SQLite 但还没进 Milvus 的块。"""
    with conn() as c:
        rows = c.execute(
            "select * from chunks where indexed_at is null order by doc_id, seq limit ?",
            (limit,)).fetchall()
    return [dict(r) for r in rows]


# ── jobs ───────────────────────────────────────────────────────────────
def enqueue_job(kind: str, ref_id: int, ref_table: str = "documents",
                stage: str = "", priority: int = 0, *,
                payload: dict | None = None, idem_key: str = "") -> int | None:
    """入队。两种幂等：

    * `idem_key`：同一业务请求永远指向同一条任务（重试/重放不会新建）；
    * 无 key：同一 ref 已有未完成任务时返回 None（`uq_jobs_active` 兜底并发）。
    """
    body = json.dumps(payload or {}, ensure_ascii=False)
    with conn() as c:
        if idem_key:
            try:
                cur = c.execute(
                    "insert into jobs (kind, ref_id, ref_table, stage, priority, payload,"
                    " idem_key) values (?,?,?,?,?,?,?)",
                    (kind, ref_id, ref_table, stage, priority, body, idem_key))
                return int(cur.lastrowid)
            except sqlite3.IntegrityError:
                row = c.execute("select id from jobs where idem_key=?",
                                (idem_key,)).fetchone()
                return int(row["id"]) if row else None
        exists = c.execute(
            """select id from jobs where kind=? and ref_table=? and ref_id=?
               and status in ('queued','running')""",
            (kind, ref_table, ref_id)).fetchone()
        if exists:
            return None
        try:
            cur = c.execute(
                "insert into jobs (kind, ref_id, ref_table, stage, priority, payload)"
                " values (?,?,?,?,?,?)",
                (kind, ref_id, ref_table, stage, priority, body))
            return int(cur.lastrowid)
        except sqlite3.IntegrityError:      # 并发入队撞唯一索引：按已存在处理
            return None


def find_active_job(kind: str, ref_table: str, ref_id: int) -> dict | None:
    with conn() as c:
        r = c.execute(
            """select * from jobs where kind=? and ref_table=? and ref_id=?
               and status in ('queued','running') order by id desc limit 1""",
            (kind, ref_table, ref_id)).fetchone()
    return dict(r) if r else None


def claim_job(kind: str) -> dict | None:
    """取一条到期的 queued 任务并置为 running（BEGIN IMMEDIATE 防抢）。

    `run_after` 未到期的任务（失败退避）本轮跳过；claim 同时刷新租约心跳。
    """
    with conn() as c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute(
            """select * from jobs
               where kind=? and status='queued'
                 and (run_after is null or run_after <= datetime('now'))
               order by priority, id limit 1""",
            (kind,)).fetchone()
        if not row:
            return None
        c.execute(
            """update jobs set status='running', started_at=datetime('now'),
                   heartbeat_at=datetime('now'), attempt=attempt+1, run_after=null
               where id=?""", (row["id"],))
        return dict(row)


def heartbeat_job(job_id: int) -> None:
    """长任务执行期间续租；租约过期的 running 会被 reap 重排。"""
    with conn() as c:
        c.execute("update jobs set heartbeat_at=datetime('now')"
                  " where id=? and status='running'", (job_id,))


def finish_job(job_id: int, status: str, *, error: str = "", latency_ms: int = 0,
               result: dict | None = None) -> None:
    body = json.dumps(result or {}, ensure_ascii=False)[:4000]
    with conn() as c:
        c.execute(
            """update jobs set status=?, error=?, latency_ms=?, result=?,
                   finished_at=case when ? in ('done','failed')
                                    then datetime('now') else null end
               where id=?""",
            (status, error[:2000], latency_ms, body, status, job_id))


def retry_job(job_id: int, max_attempt: int = 3, delay_s: int = 0) -> bool:
    """失败重试：未超上限就回到 queued 并退避，否则保持原状交给 fail_job 判死。"""
    with conn() as c:
        row = c.execute("select attempt from jobs where id=?", (job_id,)).fetchone()
        if not row or row["attempt"] >= max_attempt:
            return False
        c.execute(
            """update jobs set status='queued', started_at=null, finished_at=null,
                   heartbeat_at=null, run_after=datetime('now', ?) where id=?""",
            (f"+{max(0, int(delay_s))} seconds", job_id))
        return True


def fail_job(job_id: int, error: str, *, max_attempt: int = 3, delay_s: int = 0,
             latency_ms: int = 0) -> str:
    """失败落账：未超上限回 queued（带退避），超限进 failed（死信）。返回新状态。"""
    if retry_job(job_id, max_attempt, delay_s):
        with conn() as c:
            c.execute("update jobs set error=? where id=?", (error[:2000], job_id))
        return "queued"
    finish_job(job_id, "failed", error=error, latency_ms=latency_ms)
    return "failed"


def job_stats() -> dict:
    with conn() as c:
        rows = c.execute("select status, count(*) n from jobs group by status").fetchall()
    return {r["status"]: r["n"] for r in rows}


def list_jobs(kind: str = "", status: str = "", limit: int = 20) -> list[dict]:
    sql = "select * from jobs where 1=1"
    args: list[Any] = []
    if kind:
        sql += " and kind=?"
        args.append(kind)
    if status:
        sql += " and status=?"
        args.append(status)
    sql += " order by id desc limit ?"
    args.append(max(1, int(limit)))
    with conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def get_job(job_id: int) -> dict | None:
    with conn() as c:
        r = c.execute("select * from jobs where id=?", (job_id,)).fetchone()
    return dict(r) if r else None


def requeue_job(job_id: int, *, reset_attempt: bool = False) -> bool:
    """人工重投死信。只接受 failed，避免把正在跑的任务抢回来。"""
    with conn() as c:
        row = c.execute("select status from jobs where id=?", (job_id,)).fetchone()
        if not row or row["status"] != "failed":
            return False
        c.execute(
            """update jobs set status='queued', error='', started_at=null,
                   finished_at=null, heartbeat_at=null, run_after=null,
                   attempt=case when ? then 0 else attempt end where id=?""",
            (1 if reset_attempt else 0, job_id))
        return True


def reap_stale_jobs(lease_seconds: int = 90, max_attempt: int = 3) -> dict:
    """回收租约过期的 running 任务：还能重试就重排，超过上限进死信。

    worker 被 kill -9 时不会走到 except；心跳停在最后一次续租的时间。
    按租约而不是固定 90 分钟判断，重启后几十秒内就能恢复。
    """
    with conn() as c:
        rows = c.execute(
            """select id, attempt from jobs where status='running'
               and coalesce(heartbeat_at, started_at, created_at)
                   < datetime('now', ?)""",
            (f"-{max(0, int(lease_seconds))} seconds",)).fetchall()
        requeued = dead = 0
        for r in rows:
            if int(r["attempt"] or 0) < max_attempt:
                c.execute(
                    """update jobs set status='queued', started_at=null,
                           finished_at=null, heartbeat_at=null, run_after=null,
                           error='stale: 租约到期，已重新排队' where id=?""", (r["id"],))
                requeued += 1
            else:
                c.execute(
                    """update jobs set status='failed', heartbeat_at=null,
                           finished_at=datetime('now'),
                           error='dead: 租约到期且超过最大尝试次数' where id=?""",
                    (r["id"],))
                dead += 1
    return {"requeued": requeued, "dead": dead}


# ── 上传原件 ───────────────────────────────────────────────────────────
def find_upload(sha256: str) -> dict | None:
    """同一份文件重复上传时直接复用已有文档，不重复解析、不重复向量化。"""
    with conn() as c:
        r = c.execute("select * from uploads where sha256=?", (sha256,)).fetchone()
    return dict(r) if r else None


def add_upload(doc_id: int, sha256: str, filename: str, ext: str,
               size_bytes: int, path: str) -> int:
    """同 sha256 重复出现时改挂到新文档上。

    删掉一篇上传件后再传同一个文件：旧 uploads 行还在（sha256 唯一），
    直接 insert 会撞约束 500 —— 所以走 upsert，把 doc_id 指向新台账。
    """
    with conn() as c:
        c.execute(
            """insert into uploads (doc_id, sha256, filename, ext, size_bytes, path)
               values (?,?,?,?,?,?)
               on conflict(sha256) do update set
                 doc_id=excluded.doc_id, filename=excluded.filename,
                 ext=excluded.ext, size_bytes=excluded.size_bytes,
                 path=excluded.path, uploaded_at=datetime('now')""",
            (doc_id, sha256, filename, ext, size_bytes, path))
        row = c.execute("select id from uploads where sha256=?", (sha256,)).fetchone()
        return int(row["id"])


def uploads_of_doc(doc_id: int) -> list[dict]:
    with conn() as c:
        rows = c.execute("select * from uploads where doc_id=?", (doc_id,)).fetchall()
    return [dict(r) for r in rows]


# ── 采集游标 ───────────────────────────────────────────────────────────
def ensure_source(name: str, kind: str, interval_min: int = 15) -> None:
    with conn() as c:
        c.execute(
            "insert or ignore into sources (name, kind, interval_min) values (?,?,?)",
            (name, kind, interval_min))


def list_sources(only_enabled: bool = True) -> list[dict]:
    sql = "select * from sources"
    if only_enabled:
        sql += " where enabled=1"
    with conn() as c:
        rows = c.execute(sql + " order by name").fetchall()
    return [dict(r) for r in rows]


def set_cursor(name: str, cursor: str) -> None:
    """游标只在整批入库成功后才前移；失败就停住，下次重试同一批（不丢数据）。"""
    with conn() as c:
        c.execute(
            "update sources set cursor=?, last_run_at=datetime('now') where name=?",
            (cursor, name))


def touch_source(name: str) -> None:
    with conn() as c:
        c.execute("update sources set last_run_at=datetime('now') where name=?", (name,))


# 会话与引用 ────────────────────────────────────────────────────────────
def ensure_session(session_id: str, user_id: str = "local") -> None:
    with conn() as c:
        c.execute("insert or ignore into sessions (id, user_id) values (?,?)", (session_id, user_id))


def add_message(session_id: str, role: str, content: str, *, tool_name: str = "",
                tool_args: dict | None = None, tool_result: str = "", status: str = "ok",
                tokens_in: int = 0, tokens_out: int = 0, latency_ms: int = 0,
                citations: list[dict] | None = None) -> int:
    """写一条消息；带 citations 时**同一个事务**里写引用（R7）。"""
    with conn() as c:
        cur = c.execute(
            """insert into messages (session_id, role, content, tool_name, tool_args, tool_result,
                                     status, tokens_in, tokens_out, latency_ms)
               values (?,?,?,?,?,?,?,?,?,?)""",
            (session_id, role, content, tool_name,
             json.dumps(tool_args or {}, ensure_ascii=False), tool_result,
             status, tokens_in, tokens_out, latency_ms))
        mid = int(cur.lastrowid)
        if citations:
            c.executemany(
                """insert into message_citations
                   (message_id, kind, chunk_id, doc_id, rank, score, source, quote, used)
                   values (?,?,?,?,?,?,?,?,?)""",
                [(mid, it.get("kind", "text"), it.get("chunk_id", ""), it.get("doc_id"),
                  int(it.get("rank", 0)), float(it.get("score", 0.0)),
                  it.get("source", "vector"), it.get("quote", ""),
                  1 if it.get("used", True) else 0) for it in citations])
        c.execute("update sessions set updated_at=datetime('now') where id=?", (session_id,))
        return mid


def add_citations(message_id: int, items: list[dict]) -> int:
    """R7：引用必须与 messages 同一条业务事务写入（调用方把两者放在同一个 conn 里更稳）。"""
    if not items:
        return 0
    rows = [(message_id, it.get("kind", "text"), it.get("chunk_id", ""), it.get("doc_id"),
             int(it.get("rank", 0)), float(it.get("score", 0.0)), it.get("source", "vector"),
             it.get("quote", ""), 1 if it.get("used", True) else 0) for it in items]
    with conn() as c:
        c.executemany(
            """insert into message_citations
               (message_id, kind, chunk_id, doc_id, rank, score, source, quote, used)
               values (?,?,?,?,?,?,?,?,?)""", rows)
    return len(rows)


def citations_of_message(message_id: int) -> list[dict]:
    with conn() as c:
        rows = c.execute(
            "select * from message_citations where message_id=? order by rank", (message_id,)).fetchall()
    return [dict(r) for r in rows]


def recent_messages(session_id: str, limit: int = 20) -> list[dict]:
    with conn() as c:
        rows = c.execute(
            "select * from messages where session_id=? order by id desc limit ?",
            (session_id, limit)).fetchall()
    return [dict(r) for r in reversed(rows)]


def list_messages_after(session_id: str, after_id: int = 0, limit: int = 200) -> list[dict]:
    with conn() as c:
        rows = c.execute(
            "select * from messages where session_id=? and id>? order by id asc limit ?",
            (session_id, int(after_id), int(limit))).fetchall()
    return [dict(r) for r in rows]


def get_session_context(session_id: str) -> dict | None:
    with conn() as c:
        r = c.execute("select * from session_context where session_id=?",
                      (session_id,)).fetchone()
    return dict(r) if r else None


def upsert_session_context(session_id: str, summary: str,
                           last_compacted_message_id: int,
                           turns_kept: int = 6) -> None:
    with conn() as c:
        c.execute(
            """insert into session_context
               (session_id, summary, last_compacted_message_id, turns_kept, updated_at)
               values (?,?,?,?,datetime('now'))
               on conflict(session_id) do update set
                 summary=excluded.summary,
                 last_compacted_message_id=excluded.last_compacted_message_id,
                 turns_kept=excluded.turns_kept,
                 updated_at=datetime('now')""",
            (session_id, summary[:4000], int(last_compacted_message_id), int(turns_kept)))


def list_documents(status: str = "", limit: int = 50, offset: int = 0) -> list[dict]:
    sql = "select * from documents where deleted_at is null"
    args: list[Any] = []
    if status:
        sql += " and status=?"
        args.append(status)
    sql += " order by id desc limit ? offset ?"
    args += [limit, offset]
    with conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


# ── Agent 运行与步骤 ────────────────────────────────────────────────────
def create_agent_run(run_id: str, question: str, *, session_id: str | None = None,
                     planner: str = "rule", deadline_ms: int = 0,
                     meta_extra: dict | None = None) -> None:
    with conn() as c:
        c.execute(
            """insert into agent_runs (id, session_id, question, planner, deadline_ms, meta)
               values (?,?,?,?,?,?)""",
            (run_id, session_id, question, planner, deadline_ms,
             json.dumps(meta_extra or {}, ensure_ascii=False)))


_RUN_FIELDS = {"intent", "status", "answer", "error", "turns", "tokens_in",
               "tokens_out", "latency_ms", "deadline_ms", "meta"}


def update_agent_run(run_id: str, **kw: Any) -> None:
    """只允许白名单列：kwargs 将来接外部输入时也不会被拼进任意列名。"""
    fields = {k: v for k, v in kw.items() if k in _RUN_FIELDS}
    if not fields:
        return
    if "meta" in fields and not isinstance(fields["meta"], str):
        fields["meta"] = json.dumps(fields["meta"], ensure_ascii=False)
    sets = ", ".join(f"{k}=?" for k in fields)
    with conn() as c:
        c.execute(f"update agent_runs set {sets}, updated_at=datetime('now') where id=?",
                  (*fields.values(), run_id))


def finish_agent_run(run_id: str, status: str, *, answer: str = "", error: str = "",
                     turns: int = 0, tokens_in: int = 0, tokens_out: int = 0,
                     latency_ms: int = 0) -> None:
    with conn() as c:
        c.execute(
            """update agent_runs set status=?, answer=?, error=?, turns=?, tokens_in=?,
                      tokens_out=?, latency_ms=?, updated_at=datetime('now'),
                      finished_at=datetime('now')
               where id=?""",
            (status, answer, error[:2000], turns, tokens_in, tokens_out, latency_ms, run_id))


def get_agent_run(run_id: str) -> dict | None:
    with conn() as c:
        r = c.execute("select * from agent_runs where id=?", (run_id,)).fetchone()
    return dict(r) if r else None


def list_agent_runs(limit: int = 20, status: str = "",
                    session_id: str = "") -> list[dict]:
    sql = "select * from agent_runs"
    where: list[str] = []
    args: list[Any] = []
    if status:
        where.append("status=?")
        args.append(status)
    if session_id:
        where.append("session_id=?")
        args.append(session_id)
    if where:
        sql += " where " + " and ".join(where)
    sql += " order by created_at desc, id desc limit ?"
    args.append(limit)
    with conn() as c:
        rows = c.execute(sql, args).fetchall()
    return [dict(r) for r in rows]


def start_agent_step(run_id: str, seq: int, kind: str, name: str = "",
                     args: dict | None = None, step_key: str = "") -> int:
    with conn() as c:
        cur = c.execute(
            """insert into agent_steps (run_id, seq, kind, name, step_key, args, status)
               values (?,?,?,?,?,?,'running')""",
            (run_id, seq, kind, name, step_key,
             json.dumps(args or {}, ensure_ascii=False)))
        return int(cur.lastrowid)


def finish_agent_step(step_id: int, *, status: str = "ok", result: str = "",
                      error: str = "", latency_ms: int = 0,
                      tokens_in: int = 0, tokens_out: int = 0) -> None:
    with conn() as c:
        c.execute(
            """update agent_steps set status=?, result=?, error=?, latency_ms=?,
                      tokens_in=?, tokens_out=?, finished_at=datetime('now')
               where id=?""",
            (status, result[:20000], error[:2000], latency_ms, tokens_in, tokens_out, step_id))


def list_agent_steps(run_id: str) -> list[dict]:
    with conn() as c:
        rows = c.execute(
            "select * from agent_steps where run_id=? order by seq", (run_id,)).fetchall()
    return [dict(r) for r in rows]


def completed_steps(run_id: str) -> dict[str, str]:
    """恢复用：step_key -> result（只取成功的工具步骤，预算/计划步骤还要重算）。"""
    with conn() as c:
        rows = c.execute(
            """select step_key, result from agent_steps
               where run_id=? and kind='tool' and status='ok' and step_key!=''""",
            (run_id,)).fetchall()
    return {r["step_key"]: r["result"] for r in rows}


def cancel_agent_run(run_id: str) -> bool:
    """取消只能作用于未结束的运行（含等待审批）；已完成的不覆盖，避免抹掉结果。"""
    with conn() as c:
        cur = c.execute(
            """update agent_runs set status='cancelled', updated_at=datetime('now'),
                      finished_at=coalesce(finished_at, datetime('now'))
               where id=? and status in ('running','awaiting_approval')""", (run_id,))
        return bool(cur.rowcount)


def stale_agent_run_ids(minutes: int = 30) -> list[str]:
    """即将被 reap 的 run id（先查后改：顺带删对应 LangGraph checkpoint 用）。"""
    with conn() as c:
        rows = c.execute(
            """select id from agent_runs where status='running'
               and updated_at < datetime('now', ?)""",
            (f"-{int(minutes)} minutes",)).fetchall()
    return [r["id"] for r in rows]


def reap_stale_agent_runs(minutes: int = 30) -> int:
    """进程被 kill 时留下的 running 行，超时后标记失败，否则永远无法恢复/对账。

    只收 running：awaiting_approval（等待人工审批）是有意挂起，不算 stale。
    """
    with conn() as c:
        cur = c.execute(
            """update agent_runs set status='timeout', error='stale: 进程退出时仍在 running',
                      updated_at=datetime('now'), finished_at=datetime('now')
               where status='running' and updated_at < datetime('now', ?)""",
            (f"-{int(minutes)} minutes",))
        return int(cur.rowcount or 0)


def agent_run_stats() -> dict:
    with conn() as c:
        rows = c.execute("select status, count(*) n from agent_runs group by status").fetchall()
        steps = c.execute("select count(*) n from agent_steps").fetchone()["n"]
        tools = c.execute(
            """select name, count(*) n,
                      sum(case when status='ok' then 1 else 0 end) ok
               from agent_steps where kind='tool' group by name order by n desc""").fetchall()
    return {"runs": {r["status"]: r["n"] for r in rows}, "steps": steps,
            "tools": {r["name"]: {"calls": r["n"], "ok": int(r["ok"] or 0)} for r in tools}}


# ── 报告草稿（generate_report 工具只建草稿 + 入队，不在请求里跑建模）────────
def create_report_draft(template_id: str, title: str, params: dict,
                        *, session_id: str | None = None,
                        output_path: str = "", version: int = 1) -> int:
    with conn() as c:
        cur = c.execute(
            """insert into reports (session_id, template_id, template_version, title, params,
                                     status, output_path)
               values (?,?,?,?,?,'draft',?)""",
            (session_id, template_id, version, title,
             json.dumps(params, ensure_ascii=False), output_path))
        return int(cur.lastrowid)


def get_report(report_id: int) -> dict | None:
    with conn() as c:
        r = c.execute("select * from reports where id=?", (report_id,)).fetchone()
    return dict(r) if r else None


def update_report_status(report_id: int, status: str, *,
                         error: str = "", output_path: str = "") -> None:
    """worker 推进报告状态：draft → running → done / error（Day 28）。"""
    with conn() as c:
        c.execute(
            """update reports set status=?, error=?,
                   output_path=case when ? <> '' then ? else output_path end,
                   finished_at=case when ? in ('done','error')
                                    then datetime('now') else finished_at end
               where id=?""",
            (status, error[:2000], output_path, output_path, status, report_id))


def list_reports(limit: int = 50) -> list[dict]:
    """报告库列表：带图表/引用计数，按 id 倒序。"""
    with conn() as c:
        rows = c.execute(
            """select r.*,
                      (select count(*) from report_assets a where a.report_id=r.id) n_assets,
                      (select count(*) from report_citations rc where rc.report_id=r.id) n_citations
               from reports r order by r.id desc limit ?""", (limit,)).fetchall()
    return [dict(r) for r in rows]


def report_assets(report_id: int) -> list[dict]:
    with conn() as c:
        rows = c.execute("select * from report_assets where report_id=? order by id",
                         (report_id,)).fetchall()
    return [dict(r) for r in rows]


def report_citations(report_id: int) -> list[dict]:
    with conn() as c:
        rows = c.execute("select * from report_citations where report_id=? order by id",
                         (report_id,)).fetchall()
    return [dict(r) for r in rows]


# ── 统计 ───────────────────────────────────────────────────────────────
def stats() -> dict:
    with conn() as c:
        docs = c.execute("select count(*) n from documents where deleted_at is null").fetchone()["n"]
        dup = c.execute("select count(*) n from documents where status='duplicate'").fetchone()["n"]
        chunks = c.execute("select count(*) n from chunks").fetchone()["n"]
        pending = c.execute("select count(*) n from chunks where indexed_at is null").fetchone()["n"]
        cites = c.execute("select count(*) n from message_citations").fetchone()["n"]
        by_status = {r["status"]: r["n"] for r in c.execute(
            "select status, count(*) n from documents where deleted_at is null group by status")}
        sources = [dict(r) for r in c.execute(
            "select name, cursor, last_run_at, enabled from sources order by name")]
    return {"docs": docs, "duplicate_docs": dup, "chunks": chunks,
            "pending_vectors": pending, "citations": cites,
            "docs_by_status": by_status, "jobs": job_stats(), "sources": sources}


# ── Memory（Week 2）：写入前去重与冲突判定 ───────────────────────────────
def add_memory(scope: str, scope_id: str, key: str, value: str, *, kind: str = "preference",
               source: str = "user", confidence: float = 0.7, ttl_days: int = 0,
               resolve_conflict: bool = False) -> dict:
    """同 key 同值 → 只更新置信度；同 key 不同值 → 默认落 conflicted，不覆盖旧值。

    resolve_conflict=True 时才把旧记忆标 superseded，并把新值置为 active。
    返回值里的 status 是本次写入后的状态：existing / conflicted / active。
    """
    key, value = (key or "").strip()[:64], (value or "").strip()[:2000]
    if not key or not value:
        raise ValueError("记忆的 key 与 value 不能为空")
    expires = f"datetime('now', '+{int(ttl_days)} days')" if ttl_days else "NULL"
    with conn() as c:
        row = c.execute(
            """select * from memories where scope=? and scope_id=? and key=?
               and status in ('active','conflicted') order by id desc limit 1""",
            (scope, scope_id, key)).fetchone()
        if row and row["value"].strip() == value:
            c.execute(
                """update memories set confidence=max(confidence, ?), status='active',
                          updated_at=datetime('now') where id=?""",
                (float(confidence), row["id"]))
            return {"id": row["id"], "status": "existing", "key": key}
        status = "conflicted" if (row and not resolve_conflict) else "active"
        if row and resolve_conflict:
            c.execute("update memories set status='superseded', updated_at=datetime('now')"
                      " where id=?", (row["id"],))
        cur = c.execute(
            f"""insert into memories (scope, scope_id, kind, key, value, source,
                                      confidence, status, supersedes_id, expires_at)
                values (?,?,?,?,?,?,?,?,?,{expires})""",
            (scope, scope_id, kind, key, value, source, float(confidence), status,
             row["id"] if row else None))
        return {"id": int(cur.lastrowid), "status": status, "key": key,
                "conflict_with": row["id"] if (row and status == "conflicted") else None}


def list_memories(scope: str = "", scope_id: str = "", *, status: str = "active",
                  limit: int = 50) -> list[dict]:
    sql, args = "select * from memories where 1=1", []
    if scope:
        sql += " and scope=?"
        args.append(scope)
    if scope_id:
        sql += " and scope_id=?"
        args.append(scope_id)
    if status:
        sql += " and status=?"
        args.append(status)
    sql += " order by updated_at desc, id desc limit ?"
    args.append(int(limit))
    with conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def get_memory(memory_id: int) -> dict | None:
    with conn() as c:
        r = c.execute("select * from memories where id=?", (int(memory_id),)).fetchone()
    return dict(r) if r else None


def delete_memory(memory_id: int) -> bool:
    """软删：保留行用于审计，但不再参与任何读取。"""
    with conn() as c:
        cur = c.execute("update memories set status='deleted', updated_at=datetime('now')"
                        " where id=? and status!='deleted'", (int(memory_id),))
        return bool(cur.rowcount)


def resolve_memory(memory_id: int, keep: bool = True) -> bool:
    """冲突裁决：keep=True 保留这条并废止它想要替代的旧条；否则废止这条。"""
    with conn() as c:
        row = c.execute("select * from memories where id=?", (int(memory_id),)).fetchone()
        if not row or row["status"] not in ("active", "conflicted"):
            return False
        if keep:
            if row["supersedes_id"]:
                c.execute("""update memories set status='superseded', updated_at=datetime('now')
                             where id=? and status in ('active','conflicted')""",
                          (row["supersedes_id"],))
            c.execute("update memories set status='active', updated_at=datetime('now')"
                      " where id=?", (int(memory_id),))
        else:
            c.execute("update memories set status='superseded', updated_at=datetime('now')"
                      " where id=?", (int(memory_id),))
        return True


def expire_memories() -> int:
    with conn() as c:
        cur = c.execute(
            """update memories set status='expired', updated_at=datetime('now')
               where status='active' and expires_at is not null
                 and datetime(expires_at) <= datetime('now')""")
        return int(cur.rowcount or 0)


def memory_stats() -> dict:
    with conn() as c:
        rows = c.execute("select status, count(*) n from memories group by status").fetchall()
    return {r["status"]: r["n"] for r in rows}


# ── MCP 审计（Week 2）─────────────────────────────────────────────
def log_mcp_call(method: str, tool: str = "", args: Any = None, *, ok: bool = True,
                 error: str = "", latency_ms: int = 0) -> None:
    """只存参数摘要，不落原文：审计要能追溯「谁调了什么」，但不应成为数据泄露面。"""
    raw = json.dumps(args, ensure_ascii=False, sort_keys=True, default=str) if args is not None else ""
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16] if raw else ""
    with conn() as c:
        c.execute(
            """insert into mcp_calls (method, tool, args_digest, ok, error, latency_ms)
               values (?,?,?,?,?,?)""",
            (method, tool, digest, 1 if ok else 0, (error or "")[:1000], int(latency_ms)))


def mcp_stats(limit: int = 10) -> dict:
    with conn() as c:
        total = c.execute("select count(*) n from mcp_calls").fetchone()["n"]
        bad = c.execute("select count(*) n from mcp_calls where ok=0").fetchone()["n"]
        by_tool = [dict(r) for r in c.execute(
            """select tool, count(*) n, sum(case when ok=0 then 1 else 0 end) failed
               from mcp_calls group by tool order by n desc limit ?""", (int(limit),))]
    return {"calls": total, "failed": bad, "by_tool": by_tool}


# ── Trace span（Week 4 Day 26）────────────────────────────────────
_TRACE_COLUMNS = ("trace_id", "span_id", "parent_id", "name", "kind", "start_ms",
                  "duration_ms", "status", "tokens_in", "tokens_out", "cost_yuan",
                  "attrs", "error", "forced")


def insert_trace_spans(trace_id: str, spans: list[dict]) -> None:
    """一次性写入一条 trace 的全部 span；tracing 侧已做异常吞掉。"""
    if not spans:
        return
    rows = []
    for s in spans:
        row = dict(s)
        row["trace_id"] = trace_id
        attrs = row.get("attrs") or {}
        row["attrs"] = (json.dumps(attrs, ensure_ascii=False, default=str)
                        if not isinstance(attrs, str) else attrs)[:8000]
        rows.append(tuple(row.get(k, 0 if k in ("start_ms", "duration_ms", "tokens_in",
                                                "tokens_out", "forced") else "")
                          for k in _TRACE_COLUMNS))
    cols = ", ".join(_TRACE_COLUMNS)
    marks = ", ".join("?" for _ in _TRACE_COLUMNS)
    with conn() as c:
        c.executemany(f"insert into trace_spans ({cols}) values ({marks})", rows)


def list_traces(limit: int = 20, status: str = "", min_ms: int = 0) -> list[dict]:
    """按 trace 聚合：根 span 名称 + 总耗时 + span 数 + token/成本 + 错误数。"""
    sql = """
        select a.trace_id, a.started_ms, a.duration_ms, a.spans,
               a.tokens_in, a.tokens_out, a.cost_yuan, a.errors, a.forced,
               r.name root_name, r.kind root_kind, r.status root_status,
               r.attrs root_attrs
        from (
            select trace_id, min(start_ms) started_ms,
                   max(start_ms + duration_ms) - min(start_ms) duration_ms,
                   count(*) spans, sum(tokens_in) tokens_in, sum(tokens_out) tokens_out,
                   round(sum(cost_yuan), 6) cost_yuan,
                   sum(case when status='error' then 1 else 0 end) errors,
                   max(forced) forced
            from trace_spans group by trace_id
        ) a
        join trace_spans r on r.trace_id = a.trace_id and r.parent_id = ''
        where a.duration_ms >= ?
    """
    args: list[Any] = [int(min_ms)]
    if status == "error":
        sql += " and a.errors > 0"
    elif status == "ok":
        sql += " and a.errors = 0"
    sql += " order by a.started_ms desc limit ?"
    args.append(int(limit))
    with conn() as c:
        rows = [dict(r) for r in c.execute(sql, args)]
    for r in rows:
        r["root_attrs"] = _parse_attrs(r.get("root_attrs"))
    return rows


def get_trace(trace_id: str) -> dict | None:
    """单条 trace 的完整时间线：offset/depth 直接给 waterfall 面板用。"""
    with conn() as c:
        rows = [dict(r) for r in c.execute(
            "select * from trace_spans where trace_id=? order by start_ms, id",
            (trace_id,))]
    if not rows:
        return None
    by_id = {r["span_id"]: r for r in rows}

    def depth(r: dict) -> int:
        d, pid, seen = 0, r["parent_id"], set()
        while pid and pid in by_id and pid not in seen:
            seen.add(pid)
            d += 1
            pid = by_id[pid]["parent_id"]
        return d

    started = min(r["start_ms"] for r in rows)
    for r in rows:
        r["attrs"] = _parse_attrs(r.get("attrs"))
        r["depth"] = depth(r)
        r["offset_ms"] = r["start_ms"] - started
        r["cost_yuan"] = round(r["cost_yuan"] or 0, 6)
    duration = max(r["offset_ms"] + r["duration_ms"] for r in rows)
    # 慢点只在子 span 里找：根 span 必然覆盖全部耗时，列它无法定位到具体组件
    children = [r for r in rows if r["parent_id"]] or rows
    slowest = sorted(children, key=lambda r: r["duration_ms"], reverse=True)[:3]
    run_id = next((r["attrs"].get("run_id") for r in rows
                   if r["attrs"].get("run_id")), "")
    session_id = next((r["attrs"].get("session_id") for r in rows
                       if r["attrs"].get("session_id")), "")
    return {
        "trace_id": trace_id, "started_ms": started, "duration_ms": duration,
        "tokens_in": sum(r["tokens_in"] for r in rows),
        "tokens_out": sum(r["tokens_out"] for r in rows),
        "cost_yuan": round(sum(r["cost_yuan"] for r in rows), 6),
        "errors": sum(1 for r in rows if r["status"] == "error"),
        "forced": max(int(r["forced"] or 0) for r in rows),
        "spans": rows,
        "slowest": [{k: s[k] for k in ("name", "kind", "duration_ms", "status")}
                    for s in slowest],
        "replay": {"run_id": run_id, "session_id": session_id,
                   "agent_url": f"/agent/runs/{run_id}" if run_id else ""},
    }


def trace_stats() -> dict:
    """采样/成本概览：给面板顶部和 Day 29 的 eval gate 旁边做参考。"""
    with conn() as c:
        row = c.execute(
            """select count(distinct trace_id) traces, count(*) spans,
                      sum(case when forced=1 then 1 else 0 end) forced_spans,
                      sum(case when status='error' then 1 else 0 end) errors,
                      round(sum(cost_yuan), 6) cost_yuan
               from trace_spans""").fetchone()
    return dict(row)


def _parse_attrs(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        data = json.loads(raw or "{}")
    except (json.JSONDecodeError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}