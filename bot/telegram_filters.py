import logging
import re
from typing import Any

from aiogram import BaseMiddleware
from aiogram.filters import BaseFilter, Command

from bot.telegram_io import parse_bot_command

logger = logging.getLogger(__name__)


class MessageGateMiddleware(BaseMiddleware):
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, handler: Any, event: Any, data: dict[str, Any]) -> Any:
        user = getattr(event, "from_user", None)
        if user is None or int(user.id) == self.app.bot_id:
            return None
        raw = (
            getattr(event, "text", None) or getattr(event, "caption", None) or ""
        ).strip()
        if bool(getattr(user, "is_bot", False)):
            if parse_bot_command(raw, self.app.bot_username) is not None:
                return "ignored_bot_command"
            if not self.app.allow_other_bots:
                return "ignored_bot"
        has_media = any(
            getattr(event, name, None) is not None
            for name in ("animation", "voice", "audio", "video_note", "video")
        )
        if (
            not raw
            and getattr(event, "photo", None) is None
            and getattr(event, "sticker", None) is None
            and not has_media
        ):
            return None
        return await handler(event, data)


class AppCommand(Command):
    def __init__(self, *values: str, bot_username: str) -> None:
        super().__init__(*values)
        self._bot_username = bot_username

    async def __call__(self, message: Any, **_: Any) -> bool | dict[str, Any]:
        raw = (
            getattr(message, "text", None) or getattr(message, "caption", None) or ""
        ).strip()
        parsed = parse_bot_command(raw, self._bot_username)
        if parsed is None:
            return False
        name, arg = parsed
        if name == "__other_bot__" or name not in self.commands:
            return False
        return {"cmd_name": name, "cmd_arg": arg}


class ChatIdAccessFilter(BaseFilter):
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, message: Any) -> bool:
        user = getattr(message, "from_user", None)
        chat = getattr(message, "chat", None)
        return bool(
            user is not None
            and chat is not None
            and (
                self.app._is_admin(int(user.id))
                or self.app._is_chat_allowed(chat.id)
            )
        )


class AuthorizedChatMiddleware(BaseMiddleware):
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, handler: Any, event: Any, data: dict[str, Any]) -> Any:
        chat_id = getattr(getattr(event, "chat", None), "id", None)
        user = getattr(event, "from_user", None)
        user_id = getattr(user, "id", None)
        if not self.app._is_chat_allowed(chat_id):
            logger.warning(
                "Ignoring unauthorized chat_id=%s user_id=%s", chat_id, user_id
            )
            return "unauthorized_chat"
        self.app.seen_chat_ids.add(chat_id)
        if self.app.jobs is not None:
            self.app.jobs.register_chat(chat_id)
        return await handler(event, data)


class AdminGuardMiddleware(BaseMiddleware):
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, handler: Any, event: Any, data: dict[str, Any]) -> Any:
        user = getattr(event, "from_user", None)
        if user is None or not self.app._is_admin(int(user.id)):
            return "unauthorized_admin"
        return await handler(event, data)


class RpgEnabledFilter(BaseFilter):
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, _: Any) -> bool:
        return self.app.rpg_engine is not None


class PikchaTextFilter(BaseFilter):
    _pattern = re.compile(r"^мепикча\s+(.+)$", re.IGNORECASE | re.DOTALL)

    async def __call__(self, message: Any) -> bool | dict[str, str]:
        user = getattr(message, "from_user", None)
        if bool(getattr(user, "is_bot", False)):
            return False
        raw = (
            getattr(message, "text", None) or getattr(message, "caption", None) or ""
        ).strip()
        match = self._pattern.match(raw)
        if match is None:
            return False
        query = " ".join(match.group(1).split())
        return {"pikcha_query": query} if query else False


class PikchaCallbackFilter(BaseFilter):
    async def __call__(self, callback: Any) -> bool | dict[str, str]:
        data = getattr(callback, "data", None) or ""
        query = data[8:].strip()
        if not data.startswith("m_pikcha") or not query:
            return False
        return {"pikcha_query": query}


class AnySlashCommandFilter(BaseFilter):
    def __init__(self, bot_username: str) -> None:
        self.bot_username = bot_username

    async def __call__(self, message: Any) -> bool:
        raw = (
            getattr(message, "text", None) or getattr(message, "caption", None) or ""
        ).strip()
        return parse_bot_command(raw, self.bot_username) is not None
