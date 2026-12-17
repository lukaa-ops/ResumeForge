# SPDX-License-Identifier: Apache-2.0
"""WebRouter 搜索来源（免密钥，默认关闭）。

WebRouter（https://github.com/Nimbleway/webrouter，Apache-2.0）是一个 Python 库：一次搜索
调用背后按顺序尝试多个免密钥的搜索后端，某个后端失败或没有结果时换下一个。它只在用户
在设置页勾选 ``webrouter`` 时参与并发，默认来源（Bing + DuckDuckGo）不变。

## 不读任何 Key

路由器用 ``use_environment=False`` 构造：**不读取环境变量与 .env 里的任何搜索 Key**，
每次搜索都以免密钥方式发出，不会用到、也不会计费到任何人的账号。``data_apis=False``
让它只做网页搜索。查询会先发给 Nimble，失败或无结果时再发给 WebRouter 顺序里的下一个
免密钥后端。

## 失败语义

与 Tavily / Jina 一致：永不抛异常，返回带 ``.failure`` 的列表。库没装上记
``not_installed``，超时记 ``timeout``，其它异常记 ``network``。每次调用新建路由器
（``async with``），它的异步客户端只属于当前事件循环。
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

#: 单次搜索的整体期限（包含后端之间的切换）：必须低于聚合层 7 秒的总预算。
SEARCH_TIMEOUT_SECONDS = 6.0
_MAX_QUERY_CHARS = 400
_MAX_TITLE_CHARS = 300
_MAX_SNIPPET_CHARS = 1_000
_MAX_RESULTS = 20


class WebRouterResults(list):
    """``list[dict[str, str]]`` 的子类，额外携带失败原因（``None`` = 正常）。"""

    def __init__(
        self, items: list[dict[str, str]] | None = None, *, failure: str | None = None
    ) -> None:
        super().__init__(items or [])
        self.failure = failure


def _clean(value: Any, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def _safe_url(value: Any) -> str:
    url = str(value or "").strip()
    if not url or len(url) > 8192:
        return ""
    try:
        parsed = httpx.URL(url)
    except (TypeError, ValueError):
        return ""
    if parsed.scheme not in {"http", "https"} or not parsed.host:
        return ""
    return url


def _normalize(item: Any) -> dict[str, str] | None:
    url = _safe_url(getattr(item, "url", ""))
    if not url:
        return None
    return {
        "title": _clean(getattr(item, "title", "") or url, _MAX_TITLE_CHARS),
        "url": url,
        "snippet": _clean(
            getattr(item, "description", "") or getattr(item, "content", ""),
            _MAX_SNIPPET_CHARS,
        ),
    }


async def search_webrouter(query: str, limit: int = 10) -> WebRouterResults:
    """免密钥搜索一次；失败返回空列表，原因写在 ``.failure``。"""
    normalized = " ".join(str(query or "").split())[:_MAX_QUERY_CHARS]
    if not normalized:
        return WebRouterResults(failure="empty_query")
    try:
        from web_router import AsyncWebRouter
    except ImportError:
        logger.warning("WebRouter 搜索不可用：未安装 webrouter 包")
        return WebRouterResults(failure="not_installed")

    count = max(1, min(_MAX_RESULTS, int(limit)))
    try:
        async with AsyncWebRouter(use_environment=False) as router:
            response = await router.search(
                normalized,
                max_results=count,
                timeout=SEARCH_TIMEOUT_SECONDS,
                data_apis=False,
            )
    except TimeoutError:
        logger.warning("WebRouter 搜索超时")
        return WebRouterResults(failure="timeout")
    except Exception as exc:  # noqa: BLE001 - 单来源异常不能拖垮整次搜索
        logger.warning("WebRouter 搜索失败：%s", type(exc).__name__)
        return WebRouterResults(failure="network")

    raw_results = getattr(response, "results", None) or []
    results = [item for raw in raw_results if (item := _normalize(raw)) is not None]
    logger.info("WebRouter 搜索完成 result_count=%s", len(results))
    return WebRouterResults(results[:count])


__all__ = ["SEARCH_TIMEOUT_SECONDS", "WebRouterResults", "search_webrouter"]
