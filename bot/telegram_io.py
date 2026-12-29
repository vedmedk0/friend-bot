import io
import logging
import re
from datetime import datetime
from typing import Any, Protocol

from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, ReactionTypeEmoji

from bot.contracts import IncomingMessage, InlineButton
from bot.media_stt import MAX_STT_BYTES, extract_telegram_media_meta
from bot.reactions import normalize_reaction
from bot.storage import SQLiteStorage
from bot.vision import encode_jpeg_data_url, pick_telegram_photo_file_id

logger = logging.getLogger(__name__)


def _inline_keyboard_markup(
    rows: list[list[InlineButton]] | None,
) -> InlineKeyboardMarkup | None:
    if rows is None:
        return None
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=button.text, url=button.url, callback_data=button.callback_data)
         for button in row]
        for row in rows
    ])


class TelegramBotLike(Protocol):
    async def send_chat_action(self, *, chat_id: int, action: str) -> Any: ...
    async def send_message(
        self, *, chat_id: int, text: str, reply_to_message_id: int | None = None,
        parse_mode: str | None = None, reply_markup: InlineKeyboardMarkup | None = None,
    ) -> Any: ...
    async def send_photo(
        self, *, chat_id: int, photo: str, caption: str | None = None,
        reply_to_message_id: int | None = None, has_spoiler: bool = False,
        reply_markup: InlineKeyboardMarkup | None = None,
    ) -> Any: ...
    async def set_message_reaction(self, *, chat_id: int, message_id: int, reaction: list[Any]) -> Any: ...
    async def download(self, file: Any, destination: Any = None) -> Any: ...


class TelegramSink:
    def __init__(self, bot: TelegramBotLike) -> None:
        self.bot = bot

    async def fetch_image_data_url(self, file_id: str) -> str | None:
        buf = io.BytesIO()
        try:
            await self.bot.download(file_id, destination=buf)
            return encode_jpeg_data_url(buf.getvalue())
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to download Telegram image: %s", exc)
            return None

    async def fetch_media_bytes(self, file_id: str) -> bytes | None:
        buf = io.BytesIO()
        try:
            await self.bot.download(file_id, destination=buf)
            data = buf.getvalue()
            return data if data and len(data) <= MAX_STT_BYTES else None
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to download Telegram media: %s", exc)
            return None

    async def send_typing(self, chat_id: int) -> None:
        try:
            await self.bot.send_chat_action(chat_id=chat_id, action="typing")
        except TelegramAPIError as exc:
            logger.warning("Failed to send typing action: %s", exc)

    async def send_text(
        self, chat_id: int, text: str, reply_to_message_id: int | None = None, *,
        parse_mode: str | None = None,
        reply_markup: list[list[InlineButton]] | None = None,
    ) -> int | None:
        try:
            kwargs: dict[str, Any] = {
                "chat_id": chat_id, "text": text,
                "reply_to_message_id": reply_to_message_id,
            }
            if parse_mode is not None:
                kwargs["parse_mode"] = parse_mode
            markup = _inline_keyboard_markup(reply_markup)
            if markup is not None:
                kwargs["reply_markup"] = markup
            sent = await self.bot.send_message(**kwargs)
            return getattr(sent, "message_id", None)
        except TelegramBadRequest as exc:
            if reply_to_message_id is not None:
                try:
                    sent = await self.bot.send_message(chat_id=chat_id, text=text)
                    return getattr(sent, "message_id", None)
                except TelegramAPIError as retry_exc:
                    logger.warning("Retry send_message failed: %s", retry_exc)
                    return 0
            logger.warning("Failed to send message: %s", exc)
            return 0
        except TelegramAPIError as exc:
            logger.warning("Failed to send message: %s", exc)
            return 0

    async def send_photo(
        self, chat_id: int, photo_url: str, *, caption: str | None = None,
        reply_to_message_id: int | None = None, has_spoiler: bool = False,
        reply_markup: list[list[InlineButton]] | None = None,
    ) -> None:
        await self.bot.send_photo(
            chat_id=chat_id, photo=photo_url, caption=caption,
            reply_to_message_id=reply_to_message_id, has_spoiler=has_spoiler,
            reply_markup=_inline_keyboard_markup(reply_markup),
        )

    async def send_chat_action(self, chat_id: int, action: str = "upload_photo") -> None:
        try:
            await self.bot.send_chat_action(chat_id=chat_id, action=action)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to send chat action %s: %s", action, exc)

    async def send_reaction(self, chat_id: int, message_id: int, emoji: str) -> None:
        valid = normalize_reaction(emoji)
        if valid is None:
            return
        try:
            await self.bot.set_message_reaction(chat_id=chat_id, message_id=message_id, reaction=[ReactionTypeEmoji(emoji=valid)])
        except TelegramAPIError as exc:
            logger.warning("Failed to set reaction %s: %s", valid, exc)


def parse_bot_command(text: str, bot_username: str) -> tuple[str, str] | None:
    if not text.startswith("/"):
        return None
    parts = text.split(maxsplit=1)
    token, arg = parts[0], parts[1].strip() if len(parts) > 1 else ""
    command = token[1:]
    if "@" in command:
        cmd_part, target = command.split("@", 1)
        username = bot_username.strip().lstrip("@")
        if username and target.lower() != username.lower():
            return "__other_bot__", ""
        return cmd_part.lower(), arg
    return command.lower(), arg


def _extract_forward_label(tg_msg: Any) -> str | None:
    def _person_label(person: Any) -> str | None:
        if person is None:
            return None
        name = " ".join(
            part for part in (
                getattr(person, "first_name", None),
                getattr(person, "last_name", None),
            ) if part
        )
        return name or getattr(person, "username", None)

    def _chat_label(chat: Any) -> str | None:
        if chat is None:
            return None
        return getattr(chat, "title", None) or getattr(chat, "username", None)

    origin = getattr(tg_msg, "forward_origin", None)
    if origin is not None:
        for label in (
            _person_label(getattr(origin, "sender_user", None)),
            getattr(origin, "sender_user_name", None),
            _chat_label(getattr(origin, "sender_chat", None)),
            _chat_label(getattr(origin, "chat", None)),
        ):
            if label:
                return label

    for label in (
        _person_label(getattr(tg_msg, "forward_from", None)),
        getattr(tg_msg, "forward_sender_name", None),
        _chat_label(getattr(tg_msg, "forward_from_chat", None)),
    ):
        if label:
            return label
    return None


def map_telegram_message(
    tg_msg: Any,
    *,
    bot_id: int,
    bot_username: str,
    storage: SQLiteStorage | None = None,
    allow_other_bots: bool = False,
) -> IncomingMessage | None:
    user = getattr(tg_msg, "from_user", None)
    if user is None or int(user.id) == bot_id:
        return None
    is_user_bot = bool(getattr(user, "is_bot", False))
    if is_user_bot and not allow_other_bots:
        return None
    photo_file_id = pick_telegram_photo_file_id(getattr(tg_msg, "photo", None))
    sticker = getattr(tg_msg, "sticker", None)
    raw = (getattr(tg_msg, "text", None) or getattr(tg_msg, "caption", None) or "").strip()
    meta = {}
    if any(getattr(tg_msg, name, None) is not None
           for name in ("animation", "voice", "audio", "video_note", "video")):
        meta = extract_telegram_media_meta(tg_msg)
        photo_file_id = photo_file_id or meta.get("photo_file_id")
        if not raw:
            raw = meta.get("fallback_text", "")
    if not raw:
        if photo_file_id is not None:
            raw = "[photo]"
        elif sticker is not None:
            emoji = getattr(sticker, "emoji", None) or ""
            raw = f"[sent {emoji} sticker]".replace("  ", " ")
        else:
            return None
    user_id = int(user.id)
    username = getattr(user, "username", None) or ""
    first, last = getattr(user, "first_name", None) or "", getattr(user, "last_name", None) or ""
    display = " ".join(part for part in (first, last) if part) or username or str(user_id)
    date = getattr(tg_msg, "date", None)
    timestamp = date.timestamp() if isinstance(date, datetime) else float(date or 0)
    reply = getattr(tg_msg, "reply_to_message", None)
    reply_id = getattr(reply, "message_id", None) if reply else None
    is_reply = bool(reply is not None and getattr(reply, "from_user", None) is not None and reply.from_user.id == bot_id)
    if not is_reply and storage is not None and reply_id is not None:
        is_reply = storage.is_bot_message(tg_msg.chat.id, reply_id)
    name = bot_username.strip().lstrip("@")
    is_mention = bool(name and re.search(rf"@{re.escape(name)}\b", raw, re.IGNORECASE))
    entities = list(getattr(tg_msg, "entities", None) or []) + list(getattr(tg_msg, "caption_entities", None) or [])
    if any(getattr(entity, "type", None) == "text_mention" and getattr(getattr(entity, "user", None), "id", None) == bot_id for entity in entities):
        is_mention = True
    return IncomingMessage(chat_id=tg_msg.chat.id, message_id=tg_msg.message_id,
        user_id=user_id, username=username, display_name=display, text=raw,
        timestamp=timestamp, reply_to_message_id=reply_id,
        is_bot_mentioned=is_mention, is_reply_to_bot=is_reply,
        is_external_bot=is_user_bot,
        forwarded_from=_extract_forward_label(tg_msg),
        photo_file_id=photo_file_id,
        media_kind=meta.get("media_kind"), media_file_id=meta.get("media_file_id"),
        media_duration=meta.get("media_duration"), media_format=meta.get("media_format"),
        media_transcript=meta.get("media_transcript"))
