"""上传入库：原件落盘 → 台账 → 入队 → 抽正文 → 切块向量化。

为什么不在上传请求里直接抽文本并索引：
PDF 解析 + embedding 可能十几秒，放在 HTTP 里会超时，且失败无法重试。
所以 `/upload` 只做「落盘 + 台账 + 入队」三步（毫秒级），
真正的抽取与索引交给 worker，失败自动重试，进度能在 `documents.status` 看到。
"""
from __future__ import annotations

import hashlib
import mimetypes
from pathlib import Path

from app.config import settings
from app.extract.text import UnsupportedFile, extract, media_of
from app.ingest import indexer, meta, yanxiang
from app.schema import Document

MAX_BYTES = 50 * 1024 * 1024      # 50MB，超过直接拒，避免磁盘被一个请求打满


class UploadTooLarge(RuntimeError):
    pass


def _upload_root() -> Path:
    p = Path(settings.data_dir) / "raw" / "uploads"
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_filename(name: str) -> str:
    """只留 basename：挡掉 ../、绝对路径与 Windows 反斜杠，去掉不可打印字符。

    存储名实际用 sha（见 save），本函数保护的是 source_ref/title 等元数据，
    避免路径穿越字符串进入台账/日志。
    """
    raw = "".join(ch for ch in (name or "") if ch.isprintable()).replace("\\", "/")
    base = Path(raw).name.strip()
    return "upload" if base in ("", ".", "..") else base


def save(filename: str, data: bytes, *, access_level: str = "public") -> dict:
    """落盘并建台账。同 sha256 的文件重复上传直接复用，不产生第二份拷贝。"""
    if len(data) > MAX_BYTES:
        raise UploadTooLarge(f"文件 {len(data)/1048576:.1f}MB 超过上限 {MAX_BYTES//1048576}MB")
    if not data:
        raise UploadTooLarge("空文件")

    sha = hashlib.sha256(data).hexdigest()
    old = meta.find_upload(sha)
    if old and meta.find_document(int(old["doc_id"])):
        return {"doc_id": int(old["doc_id"]), "sha256": sha, "deduped": True, "job": None}

    name = safe_filename(filename)
    ext = Path(name).suffix.lower()
    dest = _upload_root() / sha[:2] / f"{sha}{ext}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(dest)          # 原子落地，避免半写文件被抽取

    doc_key = f"upload:{sha}"
    # 文件名是研享 report_id 时自动关联标题/发布日期/详情页（清单缺失则跳过）
    xmeta = yanxiang.meta_for(name)
    doc_id = meta.create_document(
        doc_key=doc_key, origin="upload", doc_type=(ext.lstrip(".") or "bin"),
        plane="file", media=media_of(ext), source_ref=name,
        title=xmeta.get("title") or Path(name).stem,
        url=xmeta.get("url", ""),
        published_at=xmeta.get("published_at", ""),
        content_hash=meta.content_hash(name),
        storage_path=str(dest), mime=mimetypes.guess_type(name)[0] or "",
        size_bytes=len(data), access_level=access_level, status="pending",
    )
    meta.add_upload(doc_id, sha, name, ext, len(data), str(dest))
    job_id = meta.enqueue_job("extract", doc_id)
    return {"doc_id": doc_id, "sha256": sha, "deduped": False,
            "path": str(dest), "job": job_id}


def process_extract(doc_id: int) -> dict:
    """worker 侧的 extract 任务：抽正文 → 交给 indexer 走统一入库流程。"""
    doc = meta.find_document(doc_id)
    if not doc:
        return {"doc_id": doc_id, "status": "gone"}
    ups = meta.uploads_of_doc(doc_id)
    if not ups:
        meta.set_document_status(doc_id, "failed", error="台账里没有原件记录")
        return {"doc_id": doc_id, "status": "failed", "error": "no upload row"}

    up = ups[0]
    meta.set_document_status(doc_id, "extracting")
    try:
        text, info = extract(up["path"], up["ext"])
    except UnsupportedFile as e:
        meta.set_document_status(doc_id, "failed", error=str(e))
        raise
    except Exception as e:
        # 解析报错（PDF 损坏 / 编码错误）也要落状态，否则永远卡在 extracting
        meta.set_document_status(doc_id, "failed", error=f"{type(e).__name__}: {e}")
        raise

    meta.update_document(doc_id, pages=int(info.get("pages") or 0),
                         media=info.get("media") or "text",
                         extractor=info.get("extractor") or "",
                         has_text_layer=1 if text.strip() else 0)

    d = Document(title=doc["title"] or Path(up["filename"]).stem, text=text,
                 source="upload", doc_type=doc["doc_type"], media=info.get("media") or "text",
                 extractor=info.get("extractor") or "",
                 access_level=doc["access_level"] or "public",
                 key=doc["doc_key"])
    return indexer.ingest_document(
        d, origin="upload", source_ref=up["filename"], storage_path=up["path"],
        mime=doc["mime"] or "", size_bytes=int(doc["size_bytes"] or 0),
        pages=int(info.get("pages") or 0))