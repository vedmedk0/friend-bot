import asyncio
from typing import Any

from aiogram import Bot, Dispatcher, Router
from aiogram.dispatcher.event.bases import UNHANDLED

from bot.config import AppConfig, ConfigError, load_config
from bot.engine import BotEngine
from bot.jobs import BotJobs
from bot.persona import PersonaRegistry
from bot.pikcha import PikchaService
from bot.rpg_engine import RpgEngine
from bot.telegram_commands import TelegramAppCommandHandlers
from bot.telegram_filters import (
    AdminGuardMiddleware,
    AnySlashCommandFilter,
    AppCommand,
    AuthorizedChatMiddleware,
    ChatIdAccessFilter,
    MessageGateMiddleware,
    PikchaCallbackFilter,
    PikchaTextFilter,
    RpgEnabledFilter,
)
from bot.telegram_io import map_telegram_message
from bot.telegram_routing import build_router
from bot.telegram_runtime import (
    _save_rpg_campaign_marker,
    create_llm_provider,
    create_rpg_llm_provider,
    create_transcriber,
    run_polling,
)

__all__ = [
    "AdminGuardMiddleware",
    "AnySlashCommandFilter",
    "AppCommand",
    "AuthorizedChatMiddleware",
    "Bot",
    "ChatIdAccessFilter",
    "ConfigError",
    "MessageGateMiddleware",
    "PikchaCallbackFilter",
    "PikchaTextFilter",
    "RpgEnabledFilter",
    "TelegramApp",
    "_save_rpg_campaign_marker",
    "build_dispatcher",
    "build_router",
    "create_llm_provider",
    "create_rpg_llm_provider",
    "create_transcriber",
    "load_config",
    "run_polling",
]


class TelegramApp(TelegramAppCommandHandlers):
    def __init__(
        self,
        config: AppConfig,
        engine: BotEngine,
        personas: PersonaRegistry,
        bot_id: int,
        bot_username: str,
        jobs: BotJobs | None = None,
        rpg_engine: RpgEngine | None = None,
        pikcha: PikchaService | None = None,
    ) -> None:
        self.config, self.engine, self.personas = config, engine, personas
        self.bot_id, self.bot_username = bot_id, bot_username
        self.allow_other_bots: bool = config.allow_other_bots
        self.jobs = jobs
        self.rpg_engine = rpg_engine
        self.pikcha = (
            pikcha
            if pikcha is not None
            else PikchaService(self.engine.storage, self.engine.sink, self.engine.clock)
        )
        self._test_router: Router | None = None
        self.seen_chat_ids: set[int] = set(config.allowed_chat_ids)

    def _is_admin(self, user_id: int) -> bool:
        return bool(self.config.admin_user_ids) and user_id in self.config.admin_user_ids

    def _is_chat_allowed(self, chat_id: int) -> bool:
        return not self.config.allowed_chat_ids or chat_id in self.config.allowed_chat_ids

    def _load_config(self) -> AppConfig:
        return load_config()

    async def handle_tg_message(self, tg_msg: Any) -> str | None:
        if self._test_router is None:
            self._test_router = build_router(self)
        result = await self._test_router.propagate_event(
            update_type="message", event=tg_msg
        )
        return None if result is UNHANDLED else result

    async def handle_tg_callback(self, callback: Any) -> str | None:
        if self._test_router is None:
            self._test_router = build_router(self)
        result = await self._test_router.propagate_event(
            update_type="callback_query", event=callback
        )
        return None if result is UNHANDLED else result

    async def handle_regular_message(self, tg_msg: Any) -> str | None:
        incoming = map_telegram_message(
            tg_msg,
            bot_id=self.bot_id,
            bot_username=self.bot_username,
            storage=self.engine.storage,
            allow_other_bots=self.allow_other_bots,
        )
        if incoming is None:
            return None
        await self.engine.enqueue_message(incoming)
        return "enqueued"


def build_dispatcher(app: TelegramApp) -> Dispatcher:
    dp = Dispatcher()
    dp.include_router(build_router(app))
    return dp


if __name__ == "__main__":
    asyncio.run(run_polling())
