import html
import logging
import re
from typing import Any, Protocol

from bot.contracts import InlineButton
from bot.pikcha_bing import BingImageSearcher, _BingResultParser, parse_bing_async_html
from bot.pikcha_ddg import (
    DuckDuckGoImageSearcher,
    _build_ddg_query,
    extract_ddg_vqd,
    parse_ddg_images_json,
)
from bot.pikcha_google import GoogleImageSearcher
from bot.pikcha_types import PikchaImage
from bot.storage import SQLiteStorage

logger = logging.getLogger(__name__)

__all__ = [
    "BingImageSearcher",
    "DuckDuckGoImageSearcher",
    "GoogleImageSearcher",
    "PikchaService",
    "_BingResultParser",
    "_build_ddg_query",
    "extract_ddg_vqd",
    "parse_bing_async_html",
    "parse_ddg_images_json",
]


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


class PikchaService:
    CALLBACK_PREFIX = "m_pikcha"

    def __init__(
        self, storage: SQLiteStorage, sink: Any, clock: Any,
        searcher: ImageSearcher | None = None,
    ) -> None:
        self._storage = storage
        self._sink = sink
        self._clock = clock
        self._searcher = searcher or DuckDuckGoImageSearcher(clock=clock)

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