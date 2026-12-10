import logging
from datetime import datetime
from typing import Any, Protocol

from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.types import ReactionTypeEmoji

from bot.contracts import IncomingMessage
from bot.reactions import normalize_reaction
from bot.storage import SQLiteStorage

logger = logging.getLogger(__name__)


class TelegramBotLike(Protocol):
    async def send_chat_action(self, *, chat_id: int, action: str) -> Any: ...
    async def send_message(self, *, chat_id: int, text: str, reply_to_message_id: int | None = None) -> Any: ...
    async def set_message_reaction(self, *, chat_id: int, message_id: int, reaction: list[Any]) -> Any: ...


class TelegramSink:
    def __init__(self, bot: TelegramBotLike) -> None:
        self.bot = bot

    async def send_typing(self, chat_id: int) -> None:
        try:
            await self.bot.send_chat_action(chat_id=chat_id, action="typing")
        except TelegramAPIError as exc:
            logger.warning("Failed to send typing action: %s", exc)

    async def send_text(self, chat_id: int, text: str, reply_to_message_id: int | None = None) -> None:
        try:
            await self.bot.send_message(chat_id=chat_id, text=text, reply_to_message_id=reply_to_message_id)
        except TelegramBadRequest:
            if reply_to_message_id is not None:
                await self.bot.send_message(chat_id=chat_id, text=text)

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


def map_telegram_message(tg_msg: Any, *, bot_id: int, bot_username: str, storage: SQLiteStorage | None = None) -> IncomingMessage | None:
    user = getattr(tg_msg, "from_user", None)
    if user is None or getattr(user, "is_bot", False):
        return None
    raw = (getattr(tg_msg, "text", None) or getattr(tg_msg, "caption", None) or "").strip()
    if not raw:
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
    name = bot_username.strip().lstrip("@").lower()
    is_mention = bool(name and f"@{name}" in raw.lower())
    entities = list(getattr(tg_msg, "entities", None) or []) + list(getattr(tg_msg, "caption_entities", None) or [])
    if any(getattr(entity, "type", None) == "text_mention" and getattr(getattr(entity, "user", None), "id", None) == bot_id for entity in entities):
        is_mention = True
    return IncomingMessage(chat_id=tg_msg.chat.id, message_id=tg_msg.message_id, user_id=user_id, username=username, display_name=display, text=raw, timestamp=timestamp, reply_to_message_id=reply_id, is_bot_mentioned=is_mention, is_reply_to_bot=is_reply)
