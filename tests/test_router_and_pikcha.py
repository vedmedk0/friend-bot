from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from bot.clock import FakeClock
from bot.config import AppConfig
from bot.engine import BotEngine
from bot.llm_dummy import DummyLLMProvider
from bot.persona import PersonaRegistry
from bot.pikcha import PikchaImage, PikchaService
from bot.storage import SQLiteStorage
from bot.telegram_app import TelegramApp
from bot.telegram_io import TelegramSink


class FakeBot:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []
        self.photos: list[dict[str, Any]] = []

    async def send_chat_action(self, **_: Any) -> None:
        pass

    async def send_message(self, **kwargs: Any) -> SimpleNamespace:
        self.messages.append(kwargs)
        return SimpleNamespace(message_id=len(self.messages))

    async def send_photo(self, **kwargs: Any) -> None:
        self.photos.append(kwargs)


class FakeSearcher:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    async def search(self, query: str, index: int) -> PikchaImage:
        self.calls.append((query, index))
        return PikchaImage(f"https://images.test/{index}.jpg", f"https://pages.test/{index}")

    async def aclose(self) -> None:
        pass


class FakeRpg:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    async def start_game(self, *args: Any) -> None:
        self.calls.append(("start", *args))

    async def enter_game(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("enter", *args, kwargs))

    async def submit_action(self, *args: Any) -> None:
        self.calls.append(("action", *args))

    def get_lore_message(self, chat_id: int) -> str:
        return f"lore {chat_id}"

    def get_status_message(self, chat_id: int) -> str:
        return f"status {chat_id}"


def make_message(
    text: str, *, chat_id: int = -100123, user_id: int = 42, is_bot: bool = False
) -> SimpleNamespace:
    return SimpleNamespace(
        chat=SimpleNamespace(id=chat_id),
        message_id=17,
        from_user=SimpleNamespace(
            id=user_id, is_bot=is_bot, username="alex", first_name="Alex"
        ),
        text=text,
        caption=None,
        date=1_700_000_000,
        entities=[],
        caption_entities=[],
    )


def make_app(
    tmp_path: Path,
    *,
    allowed_chat_ids: frozenset[int] = frozenset({-100123}),
    admin_user_ids: frozenset[int] = frozenset({42}),
    rpg_engine: Any = None,
    allow_other_bots: bool = False,
) -> tuple[TelegramApp, SQLiteStorage, FakeBot, FakeClock, FakeSearcher]:
    storage = SQLiteStorage(tmp_path / "router-pikcha.db")
    personas = PersonaRegistry(Path("personas"))
    clock = FakeClock()
    bot = FakeBot()
    engine = BotEngine(
        storage, personas, DummyLLMProvider(), TelegramSink(bot), clock
    )
    searcher = FakeSearcher()
    app = TelegramApp(
        AppConfig(
            allowed_chat_ids=allowed_chat_ids,
            admin_user_ids=admin_user_ids,
            allow_other_bots=allow_other_bots,
        ),
        engine,
        personas,
        777,
        "friend_dev_bot",
        rpg_engine=rpg_engine,
        pikcha=PikchaService(storage, engine.sink, clock, searcher),
    )
    return app, storage, bot, clock, searcher


async def close_app(app: TelegramApp, storage: SQLiteStorage) -> None:
    await app.pikcha.aclose()
    await app.engine.aclose()
    storage.close()


@pytest.mark.asyncio
async def test_chatid_access_and_admin_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, storage, bot, _, _ = make_app(tmp_path)
    try:
        admin_msg = make_message("/chatid", chat_id=-100999)
        assert await app.handle_tg_message(admin_msg) == "chatid"
        assert bot.messages[-1]["text"] == "chat_id=-100999 user_id=42"
        assert -100999 not in app.seen_chat_ids
        assert await app.handle_tg_message(
            make_message("/chatid", chat_id=-100999, user_id=9)
        ) == "unauthorized_chat"
        assert -100999 not in app.seen_chat_ids

        commands = (
            "/persona", "/persona reload", "/persona cynic", "/status",
            "/bots", "/bots on", "/bots off", "/bots reload",
        )
        for command in commands:
            assert await app.handle_tg_message(
                make_message(command, user_id=9)
            ) == "unauthorized_admin"

        monkeypatch.setattr(app, "_load_config", lambda: AppConfig())
        for command in commands:
            assert await app.handle_tg_message(make_message(command)) == (
                "status" if command == "/status" else
                "bots" if command.startswith("/bots") else "persona"
            )
        command_texts = [message["text"] for message in bot.messages[-len(commands):]]
        assert command_texts[0].startswith("Active persona:")
        assert command_texts[1].startswith("Reloaded personas.")
        assert command_texts[2].startswith("Switched persona to cynic")
        assert "Persona: cynic" in command_texts[3]
        assert command_texts[4].startswith("Other bots: off")
        assert command_texts[5] == "Other bots enabled."
        assert command_texts[6] == "Other bots disabled."
        assert command_texts[7].startswith("Reloaded settings: Other bots: off")
        assert app.personas.get_for_chat(-100123).slug == "cynic"
        assert app.allow_other_bots is False
    finally:
        await close_app(app, storage)


async def test_rpg_routes_and_disabled_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rpg = FakeRpg()
    app, storage, _, _, _ = make_app(tmp_path, rpg_engine=rpg)
    disabled, disabled_storage, _, _, _ = make_app(tmp_path / "disabled")
    enqueue = AsyncMock()
    disabled_enqueue = AsyncMock()
    monkeypatch.setattr(app.engine, "enqueue_message", enqueue)
    monkeypatch.setattr(disabled.engine, "enqueue_message", disabled_enqueue)
    try:
        commands = (
            ("/rpg_start", "rpg_start"),
            ("/rpg_enter", "rpg_enter"),
            ("/rpg_action", "rpg_action"),
            ("/act", "act"),
            ("/rpg_lore", "rpg_lore"),
            ("/rpg_status", "rpg_status"),
            ("/rpg", "rpg"),
        )
        for command, expected in commands:
            assert await app.handle_tg_message(make_message(command)) == expected
            assert await disabled.handle_tg_message(make_message(command)) == "ignored_command"
        assert len(rpg.calls) == 4
        enqueue.assert_not_awaited()
        disabled_enqueue.assert_not_awaited()
    finally:
        await close_app(app, storage)
        await close_app(disabled, disabled_storage)
