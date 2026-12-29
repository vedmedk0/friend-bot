from pathlib import Path

import pytest

from bot.clock import FakeClock
from bot.pikcha import (
    PikchaImage,
    PikchaService,
    has_pikcha_nsfw,
    parse_bing_async_html,
)
from bot.storage import SQLiteStorage


def test_parse_bing_async_html_reads_encoded_attributes_and_deduplicates() -> None:
    raw_html = (
        '<a class="thumb iusc" m="{&quot;murl&quot;:&quot;https://img.example/cat.jpg&quot;,'
        '&quot;purl&quot;:&quot;https://site.example/cat&quot;}"></a>'
        '<a class="iusc" m="{&quot;murl&quot;:&quot;https://img.example/cat.jpg&quot;,'
        '&quot;purl&quot;:&quot;https://site.example/duplicate&quot;}"></a>'
    )
    assert parse_bing_async_html(raw_html) == [
        PikchaImage("https://img.example/cat.jpg", "https://site.example/cat")
    ]


@pytest.mark.parametrize("term", ["порно", "rule 34", "анал"])
def test_has_pikcha_nsfw_detects_adult_terms(term: str) -> None:
    assert has_pikcha_nsfw(term)


@pytest.mark.parametrize("term", ["анализ данных", "аналитика", "analog synth", "котики"])
def test_has_pikcha_nsfw_allows_safe_words(term: str) -> None:
    assert not has_pikcha_nsfw(term)


class FakeSearcher:
    def __init__(self) -> None:
        self.indices: list[int] = []

    async def search(self, query: str, index: int) -> PikchaImage:
        self.indices.append(index)
        return PikchaImage("https://img.example/a&b.jpg", "https://site.example/context")

    async def aclose(self) -> None:
        pass


class FakeSink:
    def __init__(self, *, fail_photo: bool = False) -> None:
        self.fail_photo = fail_photo
        self.photos: list[dict[str, object]] = []
        self.texts: list[dict[str, object]] = []
        self.actions: list[tuple[int, str]] = []

    async def send_chat_action(self, chat_id: int, action: str) -> None:
        self.actions.append((chat_id, action))

    async def send_photo(self, chat_id: int, photo_url: str, **kwargs) -> None:
        self.photos.append({"chat_id": chat_id, "photo_url": photo_url, **kwargs})
        if self.fail_photo:
            raise RuntimeError("photo rejected")

    async def send_text(
        self, chat_id: int, text: str, reply_to_message_id: int | None = None, *,
        parse_mode: str | None = None, reply_markup=None,
    ) -> None:
        self.texts.append({
            "chat_id": chat_id, "text": text, "reply_to_message_id": reply_to_message_id,
            "parse_mode": parse_mode, "reply_markup": reply_markup,
        })


@pytest.mark.asyncio
async def test_send_pikcha_counts_buttons_and_spoiler(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "pikcha.db")
    searcher, sink = FakeSearcher(), FakeSink()
    service = PikchaService(storage, sink, FakeClock(initial_time=100.0), searcher)

    assert await service.send_pikcha(7, "  котики   ") == "pikcha"
    assert await service.send_pikcha(7, "котики") == "pikcha"
    assert [button.text for button in sink.photos[0]["reply_markup"][0]] == ["🔥 1", "Еще"]
    assert [button.text for button in sink.photos[1]["reply_markup"][0]] == ["🔥 2", "Еще"]

    assert await service.send_pikcha(7, "порно") == "pikcha"
    assert sink.photos[2]["has_spoiler"] is True

    long_query = "ёж" * 30
    assert await service.send_pikcha(7, long_query) == "pikcha"
    assert [button.text for button in sink.photos[3]["reply_markup"][0]] == ["🔥 1"]
    assert sink.actions == [(7, "upload_photo")] * 4
    storage.close()


@pytest.mark.asyncio
async def test_send_pikcha_photo_failure_falls_back_and_advances_count(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "pikcha-fallback.db")
    searcher, sink = FakeSearcher(), FakeSink(fail_photo=True)
    service = PikchaService(storage, sink, FakeClock(initial_time=100.0), searcher)

    assert await service.send_pikcha(7, "котики", reply_to_message_id=19) == "pikcha_fallback"
    assert await service.send_pikcha(7, "котики") == "pikcha_fallback"
    assert searcher.indices == [1, 2]
    fallback = sink.texts[0]
    assert fallback["parse_mode"] == "HTML"
    assert fallback["reply_to_message_id"] == 19
    assert "a&amp;b.jpg" in fallback["text"]
    assert fallback["reply_markup"][0][0].text == "🔥 1"
    storage.close()