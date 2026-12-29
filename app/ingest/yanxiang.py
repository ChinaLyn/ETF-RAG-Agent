"""研享下载清单反查：文件名即 report_id 时，自动补齐标题/日期/详情页。

清单由 `scripts/yanxiang_csv.py` 生成（`data/eval/yanxiang_download.csv`）。
上传件按 `<report_id>.pdf` 命名（如 `3YOBAFZ60CLDXMXB.pdf`）即可自动关联；
清单不存在或未命中时返回空 dict，不影响正常上传。
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

from app.config import settings

_CACHE: tuple[float, dict[str, dict]] | None = None
_ID = re.compile(r"[A-Za-z0-9]{16}")


def _csv_path() -> Path:
    return Path(settings.data_dir) / "eval" / "yanxiang_download.csv"


def _index() -> dict[str, dict]:
    """按 mtime 缓存：清单重新生成后自动失效，不用重启进程。"""
    global _CACHE
    path = _csv_path()
    if not path.exists():
        return {}
    mtime = path.stat().st_mtime
    if _CACHE is None or _CACHE[0] != mtime:
        rows: dict[str, dict] = {}
        with path.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("report_id"):
                    rows[r["report_id"]] = r
        _CACHE = (mtime, rows)
    return _CACHE[1]


def _tidy(s: str) -> str:
    """源站排版会在中文间插空格（如「智 谱」），清掉；英文单词间空格保留。"""
    return re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", s)


def _report_id(stem: str) -> str | None:
    """支持两种命名：`<report_id>.pdf` 或 `日期_机构_标题_<report_id>.pdf`。"""
    if _ID.fullmatch(stem):
        return stem
    tail = stem[-16:]
    return tail if _ID.fullmatch(tail) else None


def meta_for(filename: str) -> dict:
    """文件名含清单里的 report_id 时返回 {title, published_at, url}，否则 {}。"""
    rid = _report_id(Path(filename or "").stem)
    if not rid:
        return {}
    row = _index().get(rid)
    if not row:
        return {}
    return {
        "title": _tidy((row.get("title") or "").strip()) or stem,
        "published_at": (row.get("published_at") or "").strip(),
        "url": (row.get("url") or "").strip(),
    }
