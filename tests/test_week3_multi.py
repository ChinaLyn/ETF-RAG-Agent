"""回归：Multi-Agent handoff 图（检索员 → 分析师 → 写手）。

五个用例：
1. 正常链路：queries 清洗去编号、hits 统一编号、大纲解析、引用回收、
   材料正文（真实工具的 `snippet` 键）透传到分析师/写手；
2. 分析师输出非法 JSON：降级为按材料生成大纲，链路不崩；
3. 分析师输出 `{"sections": 3}`（类型错）：同样降级，不让 TypeError 逃逸；
4. 引用过滤：越界编号 [9] 丢弃，rank 按出现顺序重排；
5. 引用形态：全角括号【2】/［1］/留白 [ 1 ] 也能回收。

容器内直接跑（无 pytest）：

    docker compose exec -e PYTHONPATH=/app api python tests/test_week3_multi.py
"""
from __future__ import annotations

import sys

from app.agent import multi

HITS = [
    # 字段用真实 search_docs 契约（正文键是 `snippet`，不是 `text`）
    {"chunk_id": "c1", "doc_id": "101", "title": "标题一", "snippet": "材料一", "score": 0.5},
    {"chunk_id": "c2", "doc_id": "102", "title": "标题二", "snippet": "材料二", "score": 0.4},
]

GOOD_OUTLINE = ('{"sections":[{"title":"进展","points":["放量"]},'
                '{"title":"技术","points":["硅光"]},{"title":"风险","points":["物料"]}]}')

DEFAULT_QUERIES = "1. 1.6T 光模块 出货\n2、1.6T 硅光 路线\n- 光模块 上游 瓶颈"


class FakeLLM:
    """按调用顺序返回：检索词 → 大纲 → 简报。"""

    def __init__(self, outline: str = GOOD_OUTLINE, answer: str = "进展[1]。风险[2]。",
                 queries: str = DEFAULT_QUERIES) -> None:
        self.calls: list[dict] = []
        self._outline = outline
        self._answer = answer
        self._queries = queries

    def __call__(self, messages: list[dict], response_format: dict | None = None):
        self.calls.append({"messages": messages, "format": response_format})
        n = len(self.calls)
        if n == 1:
            return (self._queries,
                    {"prompt_tokens": 10, "completion_tokens": 5})
        if n == 2:
            return self._outline, {"prompt_tokens": 100, "completion_tokens": 50}
        return self._answer, {"prompt_tokens": 200, "completion_tokens": 80}


def fake_search(query: str, top_k: int) -> list[dict]:
    return list(HITS)


def test_happy_path() -> None:
    llm = FakeLLM()
    r = multi.run("1.6T 光模块", llm_fn=llm, search_fn=fake_search)
    # 行首编号/项目符号被剥离，但 "1.6T" 的小数点不能被误伤
    assert r["queries"] == ["1.6T 光模块 出货", "1.6T 硅光 路线", "光模块 上游 瓶颈"], r["queries"]
    assert r["hits"] == 2, "三条 query 命中同一批材料，去重后应为 2"
    assert [s["title"] for s in r["outline"]["sections"]] == ["进展", "技术", "风险"]
    assert [c["chunk_id"] for c in r["citations"]] == ["c1", "c2"], r["citations"]
    assert r["usage"] == {"calls": 3, "tokens_in": 310, "tokens_out": 135}, r["usage"]
    assert r["answer"] == "进展[1]。风险[2]。"
    # `snippet` 正文必须透传到分析师/写手的 user 消息与引用 quote
    assert "材料一" in llm.calls[1]["messages"][-1]["content"], "analyze 未拿到材料正文"
    assert "材料二" in llm.calls[2]["messages"][-1]["content"], "write 未拿到材料正文"
    assert r["citations"][0]["quote"] == "材料一", r["citations"][0]
    print("PASS happy_path")


def test_bad_outline_falls_back() -> None:
    r = multi.run("1.6T 光模块", llm_fn=FakeLLM(outline="这不是 JSON"),
                  search_fn=fake_search)
    titles = [s["title"] for s in r["outline"]["sections"]]
    assert titles and len(titles) <= 3, titles
    assert r["hits"] == 2
    print("PASS bad_outline_falls_back")


def test_outline_wrong_type_falls_back() -> None:
    """sections 为非可迭代真值（int/bool）时不得抛 TypeError。"""
    r = multi.run("1.6T 光模块", llm_fn=FakeLLM(outline='{"sections": 3}'),
                  search_fn=fake_search)
    titles = [s["title"] for s in r["outline"]["sections"]]
    assert titles == ["标题一", "标题二"], titles
    assert r["outline"]["sections"][0]["points"] == ["材料一"]
    print("PASS outline_wrong_type_falls_back")


def test_citation_filter_and_rank() -> None:
    r = multi.run("x", llm_fn=FakeLLM(answer="结论甲[2]。结论乙[9]。再引[2]。"),
                  search_fn=fake_search)
    assert [c["chunk_id"] for c in r["citations"]] == ["c2"], r["citations"]
    assert r["citations"][0]["rank"] == 1
    assert r["citations"][0]["doc_id"] == 102
    print("PASS citation_filter_and_rank")


def test_citation_fullwidth_forms() -> None:
    """全角括号/留白引用与半角等价：都要能回收。"""
    r = multi.run("x", llm_fn=FakeLLM(answer="结论甲【2】。结论乙 [ 1 ]。"),
                  search_fn=fake_search)
    assert [c["chunk_id"] for c in r["citations"]] == ["c2", "c1"], r["citations"]
    assert [c["rank"] for c in r["citations"]] == [1, 2]
    print("PASS citation_fullwidth_forms")


def main() -> None:
    test_happy_path()
    test_bad_outline_falls_back()
    test_outline_wrong_type_falls_back()
    test_citation_filter_and_rank()
    test_citation_fullwidth_forms()
    print("ALL PASS")


if __name__ == "__main__":
    sys.exit(main())
