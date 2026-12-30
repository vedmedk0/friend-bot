import html
import json
import logging
import re
from html.parser import HTMLParser
from typing import Any, ClassVar, Protocol

import aiohttp

from bot.contracts import InlineButton
from bot.pikcha_google import (  # noqa: F401
    GoogleImageSearcher,
    _GoogleResultParser,
    parse_google_images_html,
)
from bot.pikcha_types import PikchaImage
from bot.storage import SQLiteStorage

logger = logging.getLogger(__name__)


class ImageSearcher(Protocol):
    async def search(self, query: str, index: int) -> PikchaImage | None: ...
    async def aclose(self) -> None: ...


_NSFW_TERMS = (
    "порн", "naked", "porn", "пизд", "пезд", "пёзд", "член", "хуй", "секс",
    "сперм", "гола", "голы", "мертв", "мёртв", "вагин", "пенис", "шлюх",
    "analnaya", "anal'naya",
)
_NSFW_PATTERNS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"[её]бля", r"\brule\s*34\b", r"\br34\b", r"\brule34\b", r"[её]ба[нлвт]",
    r"(?<![а-яё])анал(?!из|итик|итич|ог|ож)[а-яё]*",
    r"(?<![a-z])anal(?!y|i|ys|yt|og)[a-z'\u2019\u02bc]*",
))


def has_pikcha_nsfw(text: str) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in _NSFW_TERMS) or any(
        pattern.search(text) for pattern in _NSFW_PATTERNS
    )


class _BingResultParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.images: list[PikchaImage] = []
        self._seen: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        attributes = dict(attrs)
        if "iusc" not in (attributes.get("class") or "").split():
            return
        raw_m = attributes.get("m")
        if not raw_m:
            return
        try:
            data = json.loads(raw_m)
        except (json.JSONDecodeError, TypeError):
            return
        if not isinstance(data, dict):
            return
        image_url = str(data.get("murl") or "").strip()
        context_url = str(data.get("purl") or "").strip()
        if not image_url.startswith(("http://", "https://")):
            return
        if not context_url.startswith(("http://", "https://")):
            context_url = image_url
        if image_url not in self._seen:
            self._seen.add(image_url)
            self.images.append(PikchaImage(image_url, context_url))

def parse_bing_async_html(raw_html: str) -> list[PikchaImage]:
    parser = _BingResultParser()
    parser.feed(raw_html)
    return parser.images

class BingImageSearcher:
    URL = "https://www.bing.com/images/async"
    TTL_SECONDS = 300.0
    MAX_CACHE_ENTRIES = 64
    HEADERS: ClassVar[dict[str, str]] = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Referer": "https://www.bing.com/images/search",
        "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8",
        "Cookie": "SRCHHPGUSR=ADLT=OFF",
    }

    def __init__(self, clock: Any) -> None:
        self._clock = clock
        self._session: aiohttp.ClientSession | None = None
        self._cache: dict[tuple[str, int], tuple[float, list[PikchaImage]]] = {}

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
        return self._session

    async def _fetch(self, query: str, first: int) -> list[PikchaImage]:
        session = await self._get_session()
        params = {
            "q": f"{query} -tiktok -instagram", "first": str(first),
            "count": "35", "mmasync": "1", "adlt": "off",
        }
        async with session.get(self.URL, params=params, headers=self.HEADERS) as response:
            response.raise_for_status()
            return parse_bing_async_html(await response.text())

    async def search(self, query: str, index: int) -> PikchaImage | None:
        if index < 1:
            raise ValueError("index must be 1-based")
        page_start = ((index - 1) // 35) * 35 + 1
        offset = (index - 1) % 35
        normalized_query = " ".join(query.strip().lower().split())
        key = (normalized_query, page_start)
        now = self._clock.now()
        cached = self._cache.get(key)
        if cached is not None and now - cached[0] < self.TTL_SECONDS:
            results = cached[1]
        else:
            results = await self._fetch(query, page_start)
            self._cache[key] = (now, results)
            while len(self._cache) > self.MAX_CACHE_ENTRIES:
                self._cache.pop(next(iter(self._cache)))
        if offset < len(results):
            return results[offset]
        if results and page_start != index:
            fallback_results = await self._fetch(query, index)
            return fallback_results[0] if fallback_results else None
        return None

    async def aclose(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()

class PikchaService:
    CALLBACK_PREFIX = "m_pikcha"

    def __init__(
        self, storage: SQLiteStorage, sink: Any, clock: Any,
        searcher: ImageSearcher | None = None,
    ) -> None:
        self._storage = storage
        self._sink = sink
        self._clock = clock
        self._searcher = searcher or GoogleImageSearcher(clock=clock)

    async def send_pikcha(
        self, chat_id: int, query: str, *, reply_to_message_id: int | None = None,
    ) -> str:
        cleaned = " ".join(query.strip().split())
        if not cleaned:
            return "pikcha_empty"
        if hasattr(self._sink, "send_chat_action"):
            await self._sink.send_chat_action(chat_id, "upload_photo")
        now = self._clock.now()
        count = self._storage.peek_pikcha_count(cleaned, now)
        try:
            item = await self._searcher.search(cleaned, count)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Pikcha search failed: %s", exc)
            item = None
        if item is None:
            await self._sink.send_text(
                chat_id, "Картинка не найдена!", reply_to_message_id=reply_to_message_id
            )
            return "pikcha_not_found"
        self._storage.commit_pikcha_count(cleaned, count, now)
        row = [InlineButton(text=f"🔥 {count}", url=item.context_url)]
        callback = f"{self.CALLBACK_PREFIX}{cleaned}"
        if len(callback.encode("utf-8")) <= 64:
            row.append(InlineButton(text="Еще", callback_data=callback))
        keyboard = [row]
        spoiler = has_pikcha_nsfw(cleaned)
        try:
            await self._sink.send_photo(
                chat_id, item.image_url, caption=cleaned,
                reply_to_message_id=reply_to_message_id, has_spoiler=spoiler,
                reply_markup=keyboard,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Pikcha photo send failed: %s", exc)
            fallback = (
                f'Не могу открыть <a href="{html.escape(item.image_url, quote=True)}">'
                "эту картинку</a>, нажми на кнопку «Еще»"
            )
            await self._sink.send_text(
                chat_id, fallback, reply_to_message_id=reply_to_message_id,
                parse_mode="HTML", reply_markup=keyboard,
            )
            return "pikcha_fallback"
        return "pikcha"

    async def aclose(self) -> None:
        await self._searcher.aclose()