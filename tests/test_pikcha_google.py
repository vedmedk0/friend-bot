import json
from pathlib import Path
from typing import Self

import pytest

from bot.clock import FakeClock
from bot.pikcha import DuckDuckGoImageSearcher, GoogleImageSearcher, PikchaImage, PikchaService
from bot.storage import SQLiteStorage


class _FakeResponse:
    def __init__(self, text: str, status: int = 200) -> None:
        self._text = text
        self.status = status

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    async def text(self) -> str:
        return self._text


class _FakeSession:
    closed = False

    def __init__(self, responses: list[str]) -> None:
        self.responses = iter(responses)
        self.calls: list[tuple[str, dict[str, str]]] = []

    def get(self, url: str, *, params: dict[str, str], headers: dict[str, str]) -> _FakeResponse:
        _ = headers
        self.calls.append((url, params))
        return _FakeResponse(next(self.responses))


def _cse_js(token: str) -> str:
    return f"({json.dumps({'cse_token': token, 'cselibVersion': 'lib'})});"


def _results_jsonp(image_url: str) -> str:
    return f"_({json.dumps({'results': [{'unescapedUrl': image_url}]})});"


@pytest.mark.asyncio
async def test_google_search_reuses_token_across_searches(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _FakeSession(
        [
            _cse_js("token"),
            _results_jsonp("https://img.example/one"),
            _results_jsonp("https://img.example/two"),
        ]
    )
    searcher = GoogleImageSearcher(FakeClock(initial_time=100.0))

    async def get_session() -> _FakeSession:
        return session

    monkeypatch.setattr(searcher, "_get_session", get_session)
    await searcher.search("cats", 1)
    await searcher.search("dogs", 1)

    assert [url for url, _ in session.calls].count(searcher.CSE_JS_URL) == 1
    assert [url for url, _ in session.calls].count(searcher.ELEMENT_URL) == 2
    assert session.calls[-1][1]["cse_tok"] == "token"


@pytest.mark.asyncio
async def test_google_search_refreshes_token_once_after_403(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _FakeSession(
        [
            _cse_js("old-token"),
            '_({"error": {"code": 403, "message": "expired"}});',
            _cse_js("new-token"),
            _results_jsonp("https://img.example/ok"),
        ]
    )
    searcher = GoogleImageSearcher(FakeClock(initial_time=100.0))

    async def get_session() -> _FakeSession:
        return session

    monkeypatch.setattr(searcher, "_get_session", get_session)
    result = await searcher.search("cats", 1)

    assert result == PikchaImage("https://img.example/ok", "https://img.example/ok")
    assert [url for url, _ in session.calls].count(searcher.CSE_JS_URL) == 2
    element_calls = [params for url, params in session.calls if url == searcher.ELEMENT_URL]
    assert [params["cse_tok"] for params in element_calls] == ["old-token", "new-token"]


class _EmptySearcher(GoogleImageSearcher):
    def __init__(self) -> None:
        super().__init__(FakeClock(initial_time=100.0))
        self.fetches = 0

    async def _fetch(self, query: str, start: int) -> list[PikchaImage]:
        _ = query, start
        self.fetches += 1
        return []


@pytest.mark.asyncio
async def test_google_search_does_not_cache_empty_results() -> None:
    searcher = _EmptySearcher()

    assert await searcher.search("cats", 1) is None
    assert await searcher.search("cats", 1) is None

    assert searcher.fetches == 2
    assert ("cats", 0) not in searcher._cache


class StubGoogleImageSearcher(GoogleImageSearcher):
    def __init__(self) -> None:
        super().__init__(FakeClock(initial_time=100.0))
        self.fetches: list[tuple[str, int]] = []

    async def _fetch(self, query: str, start: int) -> list[PikchaImage]:
        self.fetches.append((query, start))
        if start == 0:
            return [PikchaImage("https://img.example/first", "https://site.example/first")]
        if start == 1:
            return [PikchaImage("https://img.example/fallback", "https://site.example/fallback")]
        return []


@pytest.mark.asyncio
async def test_google_search_caches_pages_and_falls_back_to_offset() -> None:
    searcher = StubGoogleImageSearcher()

    first = await searcher.search("  CATS  ", 1)
    cached = await searcher.search("cats", 1)
    fallback = await searcher.search("cats", 2)

    assert first == cached == PikchaImage("https://img.example/first", "https://site.example/first")
    assert fallback == PikchaImage("https://img.example/fallback", "https://site.example/fallback")
    assert searcher.fetches == [("  CATS  ", 0), ("cats", 1)]
    with pytest.raises(ValueError, match="index must be 1-based"):
        await searcher.search("cats", 0)


@pytest.mark.asyncio
async def test_pikcha_service_defaults_to_duckduckgo_searcher(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "pikcha-google.db")
    service = PikchaService(storage, object(), FakeClock(initial_time=100.0))

    assert isinstance(service._searcher, DuckDuckGoImageSearcher)

    await service.aclose()
    storage.close()
