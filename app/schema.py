"""数据结构：三类数据源最终都归一成 Document。

**两个 ID 必须分清**（数据库设计.md R6）：

* `doc_key`  —— 内容指纹 `sha1(source|title|正文前200字)`，`documents.doc_key` 用它，
               与自增主键无关，所以「同一篇新闻换个来源再导一次」能被识别出来。
* `doc_id`   —— SQLite `documents.id` 的字符串形式，落库后才存在，`chunks.doc_id` 外键指向它。

`chunk_id` 刻意用 `doc_key` 而非 `doc_id` 生成：内容不变时重导（哪怕换了行号）
chunk_id 也不变，Milvus 的 upsert 天然幂等，不会留重复向量。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, asdict
from typing import Any


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()


@dataclass
class Document:
    title: str
    text: str
    source: str                      # news | stock_news | policy_event | upload
    published_at: str = ""
    url: str = ""
    # doc_type 缺省等于 source；上传件里是 pdf/md/xlsx 等
    doc_type: str = ""
    media: str = "text"              # text | pdf | image | audio | video
    extractor: str = ""             # plain | pypdf | vlm:<model> …（由抽取层写真）
    access_level: str = "public"     # public | internal | private
    # 外部指定 doc_key（上传件用 sha256，因为抽取正文前还没有正文可哈希）
    key: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def doc_key(self) -> str:
        return self.key or sha1(f"{self.source}|{self.title}|{self.text[:200]}")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["doc_key"] = self.doc_key
        return d


@dataclass
class Chunk:
    seq: int
    text: str
    doc_key: str
    doc_id: str = ""                 # documents.id 字符串，落库时由 indexer 填
    heading: str = ""
    title: str = ""
    modality: str = "text"           # text | ocr | vlm | asr | table | figure
    extractor: str = ""              # pypdf | rapidocr | qwen-vl | paraformer | plain
    page: int = 0
    parent_id: str = ""
    access_level: str = "public"
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        return sha1(f"{self.doc_key}|{self.seq}|{self.text[:120]}")


@dataclass
class Hit:
    """一条召回结果。`text` 可能为空 —— Milvus 不存正文，由 retriever 回表补。"""

    chunk_id: str
    doc_id: str
    text: str
    score: float
    source: str = ""
    title: str = ""
    meta: dict[str, Any] = field(default_factory=dict)