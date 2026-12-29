"""切块：先按标题层级切段，再按长度预算合并/拆分。

为什么自己写：通用 splitter 不认识「### 小节」这种结构，
切完会丢上下文；这里把标题保留在每块开头，检索时更准。

产出的 Chunk 只带「内容 + 出处」，不含数据库 id —— 落库与向量化由
`app/ingest/indexer.py` 统一编排，切块不碰存储。
"""
from __future__ import annotations

import re

from app.schema import Chunk, Document

_HEAD = re.compile(r"^(#{1,6})\s+(.*)$")
_PAGE_HEAD = re.compile(r"^第\s*(\d+)\s*页$")
_SENT = re.compile(r"[^。！？；\n]+[。！？；]?")


def _rough_tokens(text: str) -> int:
    """粗估 token：中文 1 字≈1 token，英文 4 字符≈1 token。"""
    cn = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = len(text) - cn
    return cn + (other + 3) // 4


def rough_tokens(text: str) -> int:
    """对外暴露，indexer 落库时要写 token_count。"""
    return _rough_tokens(text)


def _split_long(para: str, max_tokens: int) -> list[str]:
    """单段超过预算时按句子再切 —— 否则一行长新闻会生成几千 token 的块。"""
    if _rough_tokens(para) <= max_tokens:
        return [para]
    out, buf, n = [], [], 0
    for sent in _SENT.findall(para):
        t = _rough_tokens(sent)
        if n + t > max_tokens and buf:
            out.append("".join(buf))
            buf, n = [], 0
        buf.append(sent)
        n += t
    if buf:
        out.append("".join(buf))
    # 兜底：整段没有句末标点（如表格串）时，按字数硬切
    if not out:
        step = max(max_tokens * 2, 200)
        out = [para[i:i + step] for i in range(0, len(para), step)]
    return out


def split_document(doc: Document, max_tokens: int = 800, overlap: int = 100,
                   min_chars: int = 40, *, modality: str = "text",
                   extractor: str = "") -> list[Chunk]:
    sections = _split_sections(doc.text)
    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_tokens = 0
    heading = ""
    page = 0                     # PDF 抽取会用「## 第N页」分节，页码落进 chunk.page

    def flush(keep_tail: bool = True) -> None:
        """清空缓冲区；默认把尾部 overlap 字剪到下一块开头，避免切断句子语义。"""
        nonlocal buf, buf_tokens
        body = "\n".join(buf).strip()
        tail = ""
        if len(body) >= min_chars:
            prefix = f"【{doc.title}】{heading}\n" if heading else f"【{doc.title}】\n"
            chunks.append(Chunk(
                seq=len(chunks), text=prefix + body, doc_key=doc.doc_key,
                heading=heading, title=doc.title, modality=modality,
                extractor=extractor, page=page,
                access_level=doc.access_level, meta=dict(doc.meta),
            ))
            if keep_tail and overlap and len(body) > overlap * 2:
                tail = body[-overlap:]
        buf = [tail] if tail else []
        buf_tokens = _rough_tokens(tail) if tail else 0

    for head, para in sections:
        if head:
            # 换节不保留重叠，避免上下节内容互相污染
            flush(keep_tail=False)
            heading = head
            m = _PAGE_HEAD.match(head.strip())
            page = int(m.group(1)) if m else 0
        for piece in _split_long(para, max_tokens):
            piece_tokens = _rough_tokens(piece)
            if buf_tokens + piece_tokens > max_tokens and buf:
                flush()
            buf.append(piece)
            buf_tokens += piece_tokens

    body = "\n".join(buf).strip()
    if len(body) >= min_chars:
        prefix = f"【{doc.title}】{heading}\n" if heading else f"【{doc.title}】\n"
        chunks.append(Chunk(
            seq=len(chunks), text=prefix + body, doc_key=doc.doc_key,
            heading=heading, title=doc.title, modality=modality,
            extractor=extractor, page=page,
            access_level=doc.access_level, meta=dict(doc.meta),
        ))

    if not chunks and doc.text.strip():
        chunks.append(Chunk(
            seq=0, text=f"【{doc.title}】\n{doc.text.strip()}", doc_key=doc.doc_key,
            title=doc.title, modality=modality, extractor=extractor, page=page,
            access_level=doc.access_level, meta=dict(doc.meta),
        ))
    return chunks


def _split_sections(text: str) -> list[tuple[str, str]]:
    """返回 [(最近标题, 段落)]。标题行本身不进正文。"""
    out, cur_head, buf = [], "", []
    for line in text.splitlines():
        m = _HEAD.match(line.strip())
        if m:
            if buf:
                out.append((cur_head, "\n".join(buf).strip()))
                buf = []
            cur_head = m.group(2).strip()
            continue
        if line.strip():
            buf.append(line)
        elif buf:
            out.append((cur_head, "\n".join(buf).strip()))
            buf = []
    if buf:
        out.append((cur_head, "\n".join(buf).strip()))
    return [(h, p) for h, p in out if p]