"""文本抽取：把上传的原件变成「可切块的正文」。

| 类型 | 抽取器 | 说明 |
|---|---|---|
| txt / md / json / csv / log | plain | 直接解码，自动试 utf-8 / gbk |
| html / htm | plain | 去标签 |
| pdf | pypdf (+ vlm) | 优先文本层；无文本层的扫描页在 VISION_ENABLED=1 时渲染读图 |
| png / jpg / webp | vlm | VISION_ENABLED=1 时走本地 qwen3-vl 或百炼 qwen-vl |

音视频的 ASR 仍未支持，遇到就给明确提示，而不是硬塞个空字符串。
扫描 PDF 的渲染依赖 pymupdf，只在真的需要读图时导入。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from app.config import settings
from app.extract import vlm

PLAIN_EXT = {".txt", ".md", ".markdown", ".log", ".csv", ".tsv",
             ".json", ".jsonl", ".yaml", ".yml", ".xml"}
HTML_EXT = {".html", ".htm"}
PDF_EXT = {".pdf"}
MEDIA_EXT = {".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image",
             ".mp3": "audio", ".wav": "audio", ".m4a": "audio",
             ".mp4": "video", ".mov": "video"}

_TAG = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.S | re.I)
_TAG2 = re.compile(r"<[^>]+>")
_WS = re.compile(r"[ \t\u00a0]+")


class UnsupportedFile(RuntimeError):
    """格式不支持或抽不出文本 —— 调用方应把文档标成 failed 并保留原因。"""


def decode_bytes(data: bytes) -> str:
    for enc in ("utf-8", "gb18030", "utf-16"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", "ignore")


def media_of(ext: str) -> str:
    if ext in PDF_EXT:
        return "pdf"
    if ext in MEDIA_EXT:
        return MEDIA_EXT[ext]
    return "text"


def extractor_of(ext: str) -> str:
    if ext in PDF_EXT:
        return "pypdf"
    if ext in PLAIN_EXT or ext in HTML_EXT:
        return "plain"
    return ""


def _clean_html(raw: str) -> str:
    raw = _TAG.sub(" ", raw)
    raw = _TAG2.sub("\n", raw)
    lines = [_WS.sub(" ", ln).strip() for ln in raw.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _pdf_page_texts(path: Path) -> list[str]:
    try:
        from pypdf import PdfReader
    except ImportError as e:                                  # pragma: no cover
        raise UnsupportedFile("缺少 pypdf 依赖：pip install pypdf") from e
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return pages


def _render_pdf_pages(path: Path, page_numbers: list[int]) -> list[tuple[int, bytes]]:
    """用 pymupdf 把指定页渲染成 PNG；只在扫描页需要读图时调用。"""
    try:
        import fitz                                            # pymupdf
    except ImportError as e:                                  # pragma: no cover
        raise UnsupportedFile("缺少 pymupdf 依赖：pip install pymupdf") from e
    doc = fitz.open(str(path))
    try:
        return [(n, doc[n - 1].get_pixmap(dpi=settings.vision_dpi).tobytes("png"))
                for n in page_numbers]
    finally:
        doc.close()


def _extract_pdf(path: Path) -> tuple[str, dict]:
    raw = _pdf_page_texts(path)
    total = len(raw)
    filled = {i: t.strip() for i, t in enumerate(raw, 1) if t.strip()}
    missing = [i for i in range(1, total + 1) if i not in filled]
    extractor = "pypdf"

    if missing and settings.vision_enabled:
        todo = missing[:settings.vision_max_pages]
        for n, png in _render_pdf_pages(path, todo):
            try:
                filled[n] = vlm.describe_image_bytes(png, "image/png").strip()
            except vlm.VLMError as e:
                raise UnsupportedFile(f"第{n}页视觉抽取失败：{e}") from e
        extractor = "pypdf+vlm" if any(t.strip() for t in raw) else "vlm"

    if not filled:
        if settings.vision_enabled:
            raise UnsupportedFile(
                "PDF 没有文本层，视觉抽取也未读到内容；请检查扫描清晰度或换 VLM 模型")
        raise UnsupportedFile(
            "PDF 没有文本层（扫描件）；设置 VISION_ENABLED=1 可用 qwen3-vl 读图入库")

    body = "\n\n".join(f"## 第{i}页\n{filled[i]}" for i in sorted(filled))
    skipped = missing[settings.vision_max_pages:] if missing else []
    if skipped:
        body += (f"\n\n> 注：第 {skipped[0]} 页起超过 VISION_MAX_PAGES="
                 f"{settings.vision_max_pages}，未做视觉抽取。")
    return body, {"pages": total, "media": "pdf", "extractor": extractor}


def extract(path: str | Path, ext: str | None = None) -> tuple[str, dict]:
    """返回 (正文, 元信息)。元信息含 pages / media / extractor，直接喂给 documents。"""
    p = Path(path)
    ext = (ext or p.suffix).lower()
    media = media_of(ext)

    if media == "image":
        if not settings.vision_enabled:
            raise UnsupportedFile(
                f"{ext} 需要视觉模型读图；设置 VISION_ENABLED=1（本地 qwen3-vl 或百炼 qwen-vl）")
        try:
            text = vlm.describe_image(p).strip()
        except vlm.VLMError as e:
            raise UnsupportedFile(f"图片视觉抽取失败：{e}") from e
        if not text:
            raise UnsupportedFile(f"{ext} 视觉抽取没有读到文字")
        return text, {"pages": 1, "media": "image",
                      "extractor": f"vlm:{settings.vision_model}"}
    if media in ("audio", "video"):
        raise UnsupportedFile(f"{ext} 需要 ASR（规划中），现在不能入库")
    if ext in PDF_EXT:
        return _extract_pdf(p)

    raw = decode_bytes(p.read_bytes())
    if ext in HTML_EXT:
        raw = _clean_html(raw)
    elif ext in (".json", ".jsonl"):
        try:
            obj = json.loads(raw) if ext == ".json" else [
                json.loads(ln) for ln in raw.splitlines() if ln.strip()]
            raw = json.dumps(obj, ensure_ascii=False, indent=2)
        except Exception:
            pass                                              # 解析不了就按纯文本用
    elif ext in (".csv", ".tsv"):
        raw = raw.replace("\t", " | ")

    text = raw.strip()
    if not text:
        raise UnsupportedFile(f"{ext} 文件是空的")
    return text, {"pages": 0, "media": "text", "extractor": extractor_of(ext) or "plain"}