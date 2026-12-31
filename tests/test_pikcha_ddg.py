from typing import Self

import pytest

from bot.clock import FakeClock
from bot.pikcha import (
    DuckDuckGoImageSearcher,
    PikchaImage,
    _build_ddg_query,
    extract_ddg_vqd,
    parse_ddg_images_json,
)


def test_build_ddg_query_normalizes_bangs_and_length() -> None:
    assert _build_ddg_query("  !!!cats\n !dogs  ") == "cats dogs -tiktok -instagram"
    assert len(_build_ddg_query("x" * 600)) < 495
    assert _build_ddg_query("  !!!  ") == ""


def test_extract_ddg_vqd_handles_input_fallbacks_and_challenges() -> None:
    assert extract_ddg_vqd('<input name="vqd" value=" 123-token_a ">') == "123-token_a"
    assert extract_ddg_vqd('vqd: "456-token"') == "456-token"
    assert extract_ddg_vqd("?vqd=789-token&ia=images") == "789-token"
    assert extract_ddg_vqd('<form id="challenge-form">') is None


def test_parse_ddg_images_json_validates_fallbacks_and_deduplicates() -> None:
    raw_json = (
        '{"results":['
        '{"image":"bad","thumbnail":"https://img.example/a","url":"bad"},'
        '{"image":"https://img.example/a","url":"https://site.example/a"},'
        '{"image":"javascript:bad","thumbnail":"bad"}, null]}'
    )
    assert parse_ddg_images_json(raw_json) == [
        PikchaImage("https://img.example/a", "https://img.example/a")
    ]
    assert parse_ddg_images_json("not json") == []


class _DdgFakeResponse:
    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self.body = body

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")

    async def text(self) -> str:
        return self.body


class _DdgFakeSession:
    closed = False

    def __init__(self, responses: list[tuple[int, str]]) -> None:
        self.responses = iter(responses)
        self.get_calls: list[tuple[str, dict[str, str], dict[str, str]]] = []
        self.post_calls: list[tuple[str, dict[str, str], dict[str, str]]] = []

    def get(
        self, url: str, *, params: dict[str, str], headers: dict[str, str]
    ) -> _DdgFakeResponse:
        self.get_calls.append((url, params.copy(), headers.copy()))
        return _DdgFakeResponse(*next(self.responses))

    def post(
        self, url: str, *, data: dict[str, str], headers: dict[str, str]
    ) -> _DdgFakeResponse:
        self.post_calls.append((url, data.copy(), headers.copy()))
        return _DdgFakeResponse(*next(self.responses))


@pytest.mark.asyncio
async def test_ddg_search_reuses_exact_query_and_refreshes_expired_vqd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    searcher = DuckDuckGoImageSearcher(FakeClock(initial_time=100.0))
    session = _DdgFakeSession([
        (200, '<input name="vqd" value="123-old">'),
        (403, "expired"),
        (200, '<input name="vqd" value="456-new">'),
        (200, (
            '{"results":[{"image":"https://img.example/a",'
            '"url":"https://site.example/a"}]}'
        )),
    ])

    async def get_session() -> _DdgFakeSession:
        return session

    monkeypatch.setattr(searcher, "_get_session", get_session)
    expected_query = "cats -tiktok -instagram"
    expected_image = PikchaImage("https://img.example/a", "https://site.example/a")

    assert await searcher.search("  !cats  ", 1) == expected_image
    assert await searcher.search("!cats", 1) == expected_image
    assert [params["q"] for _, params, _ in session.get_calls] == [expected_query] * 4
    assert [headers["User-Agent"] for _, _, headers in session.get_calls] == [
        searcher.USER_AGENT
    ] * 4
    assert session.get_calls[1][1]["vqd"] == "123-old"
    assert session.get_calls[3][1]["vqd"] == "456-new"


@pytest.mark.asyncio
async def test_ddg_token_lookup_falls_back_to_html_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    searcher = DuckDuckGoImageSearcher(FakeClock(initial_time=100.0))
    session = _DdgFakeSession([
        (200, '<form id="challenge-form">'),
        (200, '<input name="vqd" value="789-fallback">'),
    ])

    async def get_session() -> _DdgFakeSession:
        return session

    monkeypatch.setattr(searcher, "_get_session", get_session)
    ddg_query = "cats -tiktok -instagram"

    assert await searcher._get_vqd(ddg_query) == "789-fallback"
    assert session.post_calls[0][1] == {"q": ddg_query, "kl": "wt-wt"}
    assert session.post_calls[0][2]["Referer"] == "https://html.duckduckgo.com/"