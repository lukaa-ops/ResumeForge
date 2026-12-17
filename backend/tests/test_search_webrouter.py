# SPDX-License-Identifier: Apache-2.0
"""WebRouter 来源：免密钥、默认关闭。

用一个假的 ``web_router`` 模块替换真库（不联网）：

1. 路由器必须用 ``use_environment=False`` 构造、搜索必须带 ``data_apis=False``——
   环境里的搜索 Key 一律不读；
2. 结果解析成 ``[{title, url, snippet}]``，非 http(s) 链接丢弃；
3. 失败（没装库 / 抛异常 / 超时）返回带 ``.failure`` 的空列表，不抛；
4. 只有勾选 ``webrouter`` 才参与聚合，默认来源不变。
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass

import pytest
from app.schemas.setting import SearchConfig
from app.services.assistant.assistant_web_search import AssistantSearchError
from app.services.search import aggregate as aggregate_module
from app.services.search.aggregate import aggregate_search
from app.services.search.providers import webrouter as webrouter_module
from app.services.search.providers.webrouter import WebRouterResults, search_webrouter


@dataclass
class _Item:
    url: str
    title: str = ""
    description: str = ""
    content: str = ""


def _install_fake(monkeypatch, *, results=None, error: BaseException | None = None) -> dict:
    """装一个假的 ``web_router``，记录构造参数与搜索参数。"""
    seen: dict = {}

    class FakeRouter:
        def __init__(self, **kwargs):
            seen["init"] = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            seen["closed"] = True
            return False

        async def search(self, query, **kwargs):
            seen["query"] = query
            seen["search"] = kwargs
            if error is not None:
                raise error
            return types.SimpleNamespace(results=list(results or []))

    module = types.ModuleType("web_router")
    module.AsyncWebRouter = FakeRouter  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "web_router", module)
    return seen


@pytest.mark.asyncio
async def test_search_is_keyless_and_search_only(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-must-not-be-read")
    seen = _install_fake(monkeypatch, results=[_Item("https://a.example/1", "A", "摘要")])

    results = await search_webrouter("后端 招聘", limit=5)

    assert seen["init"] == {"use_environment": False}
    assert seen["search"]["data_apis"] is False
    assert seen["search"]["max_results"] == 5
    assert seen["search"]["timeout"] < aggregate_module.SEARCH_BUDGET_SECONDS
    assert seen["closed"] is True
    assert isinstance(results, WebRouterResults)
    assert results.failure is None


@pytest.mark.asyncio
async def test_results_are_mapped_and_non_http_links_dropped(monkeypatch):
    _install_fake(
        monkeypatch,
        results=[
            _Item("https://a.example/1", "  标题  一 ", "第一条\n摘要"),
            _Item("https://b.example/2", "", "", "正文兜底"),
            _Item("/go/v1/relative"),
            _Item("javascript:alert(1)", "坏链接"),
            _Item(""),
        ],
    )

    results = await search_webrouter("python", limit=10)

    assert list(results) == [
        {"title": "标题 一", "url": "https://a.example/1", "snippet": "第一条 摘要"},
        {"title": "https://b.example/2", "url": "https://b.example/2", "snippet": "正文兜底"},
    ]


@pytest.mark.asyncio
async def test_limit_is_clamped(monkeypatch):
    seen = _install_fake(monkeypatch, results=[_Item(f"https://a.example/{i}") for i in range(30)])

    results = await search_webrouter("python", limit=100)

    assert seen["search"]["max_results"] == 20
    assert len(results) == 20


@pytest.mark.asyncio
async def test_empty_query_does_not_search(monkeypatch):
    seen = _install_fake(monkeypatch)

    results = await search_webrouter("   ")

    assert list(results) == [] and results.failure == "empty_query"
    assert "init" not in seen


@pytest.mark.asyncio
async def test_missing_package_is_a_failure_not_an_exception(monkeypatch):
    monkeypatch.setitem(sys.modules, "web_router", None)

    results = await search_webrouter("python")

    assert list(results) == [] and results.failure == "not_installed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "failure"),
    [(RuntimeError("all providers failed"), "network"), (TimeoutError(), "timeout")],
)
async def test_search_errors_become_failures(monkeypatch, error, failure):
    _install_fake(monkeypatch, error=error)

    results = await search_webrouter("python")

    assert list(results) == [] and results.failure == failure


def test_schema_accepts_webrouter_and_needs_no_key():
    config = SearchConfig(sources=["webrouter"])
    assert config.configured_sources() == ["webrouter"]
    assert "webrouter" not in SearchConfig().sources
    names = ["bing", "duckduckgo", "searxng", "deepseek", "tavily", "jina", "custom", "webrouter"]
    assert SearchConfig.model_validate({"sources": names}).sources == names


@pytest.mark.asyncio
async def test_aggregate_runs_webrouter_only_when_selected(monkeypatch):
    calls: list[str] = []

    async def fake_webrouter(query, limit=10):
        calls.append(query)
        return WebRouterResults(
            [
                {
                    "title": "Python 3.13",
                    "url": "https://docs.python.org/3/",
                    "snippet": "Python 3.13",
                }
            ]
        )

    monkeypatch.setattr(aggregate_module, "search_webrouter", fake_webrouter)

    # 默认来源（Bing + DuckDuckGo）在测试里没有结果：整次搜索报"没找到"，但不会去调 WebRouter。
    with pytest.raises(AssistantSearchError):
        await aggregate_search("python 3.13", SearchConfig(depth="snippet"))
    assert calls == []

    outcome = await aggregate_search(
        "python 3.13", SearchConfig(sources=["webrouter"], depth="snippet")
    )
    assert len(calls) == 1
    assert [item["url"] for item in outcome] == ["https://docs.python.org/3/"]
    assert [entry["source"] for entry in outcome.source_status] == ["webrouter"]


def test_module_timeout_fits_the_budget():
    assert 0 < webrouter_module.SEARCH_TIMEOUT_SECONDS < aggregate_module.SEARCH_BUDGET_SECONDS
