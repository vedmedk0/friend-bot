from pathlib import Path

import pytest

from bot.clock import FakeClock
from bot.pikcha import (
    GoogleImageSearcher,
    PikchaImage,
    PikchaService,
    parse_google_images_html,
)
from bot.storage import SQLiteStorage


def test_parse_google_images_html_filters_tiles_and_deduplicates() -> None:
    raw_html = (
        '<img class="HsbbGb" src="https://related.example/chip.jpg">'
        '<div data-attrid="images universal" data-docid="first" '
        'data-lpage="https://site.example/first">'
        '<a class="LGWUSd" href="https://favicon.example/page">'
        '<img src="https://favicon.example/icon.png"></a>'
        '<a href="/imgres?imgurl=https%3A%2F%2Ffull.example%2Fcat.jpg'
        '%3Fw%3D800%26h%3D600&imgrefurl=https%3A%2F%2Fref.example%2Fcat">'
        '</a>'
        '<div data-img-wrapper=""><div><img src="data:image/jpeg;base64,abc">'
        '<img src="https://thumb.example/cat.jpg"></div></div>'
        '</div>'
        '<div data-attrid="images universal" data-docid="second">'
        '<a class="LGWUSd" href="https://site.example/shared"></a>'
        '<div data-img-wrapper=""><img src="https://thumb.example/second.jpg"></div>'
        '</div>'
        '<div data-attrid="images universal" data-docid="third">'
        '<a class="LGWUSd" href="https://site.example/shared"></a>'
        '<div data-img-wrapper=""><img src="https://thumb.example/third.jpg"></div>'
        '</div>'
        '<div data-attrid="images universal" data-docid="fourth">'
        '<div data-img-wrapper=""><img src="https://thumb.example/second.jpg"></div>'
        '</div>'
        '<div data-attrid="images universal" data-docid="third">'
        '<div data-img-wrapper=""><img src="https://thumb.example/docid-duplicate.jpg"></div>'
        '</div>'
    )

    assert parse_google_images_html(raw_html) == [
        PikchaImage("https://full.example/cat.jpg?w=800&h=600", "https://site.example/first"),
        PikchaImage("https://thumb.example/second.jpg", "https://site.example/shared"),
        PikchaImage("https://thumb.example/third.jpg", "https://site.example/shared"),
    ]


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
async def test_pikcha_service_defaults_to_google_searcher(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "pikcha-google.db")
    service = PikchaService(storage, object(), FakeClock(initial_time=100.0))

    assert isinstance(service._searcher, GoogleImageSearcher)

    await service.aclose()
    storage.close()
