from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.clock import FakeClock
from bot.config import AppConfig, load_config
from bot.engine import BotEngine
from bot.llm_dummy import DummyLLMProvider
from bot.persona import PersonaRegistry
from bot.rpg_engine import RpgEngine, RpgEngineConfig
from bot.rpg_llm import DummyRpgLLMProvider, OpenRouterRpgLLMProvider
from bot.rpg_storage import RpgStorage
from bot.storage import SQLiteStorage
from bot.telegram_app import (
    TelegramApp,
    _save_rpg_campaign_marker,
    create_rpg_llm_provider,
)
from bot.telegram_io import TelegramSink


class FakeTelegramBot:
    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.reactions: list[dict] = []

    async def send_message(
        self, *, chat_id: int, text: str, reply_to_message_id: int | None = None
    ) -> SimpleNamespace:
        self.messages.append(
            {"chat_id": chat_id, "text": text, "reply_to_message_id": reply_to_message_id}
        )
        return SimpleNamespace(message_id=len(self.messages))

    async def send_chat_action(self, *, chat_id: int, action: str) -> None:
        pass

    async def set_message_reaction(
        self, *, chat_id: int, message_id: int, reaction: list
    ) -> None:
        self.reactions.append(
            {"chat_id": chat_id, "message_id": message_id, "reaction": reaction}
        )


class CountingRpgProvider(DummyRpgLLMProvider):
    def __init__(self) -> None:
        self.calls = 0

    async def generate_world(self, setting_hint: str):
        self.calls += 1
        return await super().generate_world(setting_hint)

    async def spawn_character(
        self, state, user_id: int, display_name: str, raw_description: str,
        target_location_id: str,
    ):
        self.calls += 1
        return await super().spawn_character(
            state, user_id, display_name, raw_description, target_location_id
        )

    async def resolve_turn(self, state, actions):
        self.calls += 1
        return await super().resolve_turn(state, actions)


def tg_message(chat_id: int, message_id: int, user_id: int, text: str) -> SimpleNamespace:
    return SimpleNamespace(
        chat=SimpleNamespace(id=chat_id),
        message_id=message_id,
        from_user=SimpleNamespace(
            id=user_id, is_bot=False, username="alex", first_name="Alex", last_name=""
        ),
        text=text,
        caption=None,
        date=1_700_000_000,
        reply_to_message=None,
        entities=[],
        caption_entities=[],
    )


def test_loads_rpg_config_and_falls_back_to_actor_model() -> None:
    config = load_config(
        environ={
            "OPENROUTER_ACTOR_MODEL": "actor/model",
            "OPENROUTER_RPG_REASONING": " HIGH ",
            "RPG_ACTION_WINDOW_SECONDS": "37.5",
            "RPG_IDLE_RESET_HOURS": "0",
        },
        env_file=None,
    )
    assert config.openrouter_rpg_model == "actor/model"
    assert config.openrouter_rpg_reasoning == "high"
    assert config.rpg_action_window_seconds == 37.5
    assert config.rpg_idle_reset_hours == 0.0

    empty_model = load_config(
        environ={
            "OPENROUTER_ACTOR_MODEL": "actor/model",
            "OPENROUTER_RPG_MODEL": "",
        },
        env_file=None,
    )
    assert empty_model.openrouter_rpg_model == "actor/model"

    overridden = load_config(
        environ={
            "OPENROUTER_ACTOR_MODEL": "actor/model",
            "OPENROUTER_RPG_MODEL": "rpg/model",
        },
        env_file=None,
    )
    assert overridden.openrouter_rpg_model == "rpg/model"


@pytest.mark.asyncio
async def test_rpg_provider_selection_uses_openrouter_rpg_settings() -> None:
    dummy = create_rpg_llm_provider(AppConfig(llm_mode="fixture"))
    assert isinstance(dummy, DummyRpgLLMProvider)

    openrouter = create_rpg_llm_provider(
        AppConfig(
            llm_mode="openrouter",
            openrouter_api_key="not-a-real-key",
            openrouter_rpg_model="rpg/model",
            openrouter_rpg_reasoning="high",
        )
    )
    assert isinstance(openrouter, OpenRouterRpgLLMProvider)
    assert openrouter.model == "rpg/model"
    assert openrouter.reasoning_effort == "high"
    await openrouter.aclose()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("RPG_ACTION_WINDOW_SECONDS", "0"),
        ("RPG_IDLE_RESET_HOURS", "-1"),
    ],
)
def test_rejects_invalid_rpg_time_config(name: str, value: str) -> None:
    with pytest.raises(ValueError):
        load_config(environ={name: value}, env_file=None)


@pytest.mark.asyncio
async def test_rpg_commands_are_handled_without_bot_engine_enqueue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat_id = -100123
    config = AppConfig(allowed_chat_ids=frozenset({chat_id}))
    storage = SQLiteStorage(tmp_path / "rpg-wiring.db")
    personas = PersonaRegistry(Path("personas"))
    bot, clock = FakeTelegramBot(), FakeClock()
    sink = TelegramSink(bot)
    engine = BotEngine(storage, personas, DummyLLMProvider(), sink, clock)
    enqueue = AsyncMock(side_effect=AssertionError("RPG command reached BotEngine"))
    monkeypatch.setattr(engine, "enqueue_message", enqueue)
    rpg_llm = CountingRpgProvider()
    rpg_engine = RpgEngine(
        RpgStorage(storage.conn),
        rpg_llm,
        sink,
        clock,
        config=RpgEngineConfig(action_window_seconds=60, idle_reset_hours=12),
        on_campaign_started=lambda cid, title, timestamp: _save_rpg_campaign_marker(
            storage, cid, title, timestamp
        ),
    )
    app = TelegramApp(config, engine, personas, 777, "friend_dev_bot", rpg_engine=rpg_engine)

    try:
        assert await app.handle_tg_message(
            tg_message(chat_id, 1, 10, "/rpg_start@friend_dev_bot flooded station")
        ) == "rpg_start"
        marker = storage.get_message_by_id(chat_id, -1)
        assert marker is not None
        assert marker.text.startswith("[RPG] Campaign started:")
        assert marker.is_external_bot is True and marker.is_from_bot is False

        assert await app.handle_tg_message(
            tg_message(chat_id, 2, 10, "/rpg_enter@friend_dev_bot cautious courier")
        ) == "rpg_enter"
        calls_before_observers = rpg_llm.calls
        assert await app.handle_tg_message(
            tg_message(chat_id, 3, 10, "/rpg_status@friend_dev_bot")
        ) == "rpg_status"
        assert await app.handle_tg_message(
            tg_message(chat_id, 4, 10, "/rpg@friend_dev_bot")
        ) == "rpg"
        assert await app.handle_tg_message(
            tg_message(chat_id, 5, 10, "/rpg_lore@friend_dev_bot")
        ) == "rpg_lore"
        assert rpg_llm.calls == calls_before_observers

        assert await app.handle_tg_message(
            tg_message(chat_id, 6, 10, "/act@friend_dev_bot inspect the platform")
        ) == "act"
        assert await app.handle_tg_message(
            tg_message(chat_id, 7, 10, "/rpg_action wait for the train")
        ) == "rpg_action"
        assert enqueue.await_count == 0
        assert all(message["reply_to_message_id"] in {3, 4, 5} for message in bot.messages[2:])
    finally:
        await rpg_engine.aclose()
        await engine.aclose()
        storage.close()


@pytest.mark.asyncio
async def test_rpg_commands_respect_chat_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = AppConfig(allowed_chat_ids=frozenset({-100999}))
    storage = SQLiteStorage(tmp_path / "rpg-unauthorized.db")
    personas = PersonaRegistry(Path("personas"))
    sink = TelegramSink(FakeTelegramBot())
    engine = BotEngine(storage, personas, DummyLLMProvider(), sink, FakeClock())
    enqueue = AsyncMock()
    monkeypatch.setattr(engine, "enqueue_message", enqueue)
    rpg_engine = RpgEngine(
        RpgStorage(storage.conn), DummyRpgLLMProvider(), sink, FakeClock()
    )
    app = TelegramApp(config, engine, personas, 777, "friend_dev_bot", rpg_engine=rpg_engine)
    try:
        assert await app.handle_tg_message(
            tg_message(-100111, 1, 10, "/rpg_start unauthorized world")
        ) == "unauthorized_chat"
        assert storage.get_message_by_id(-100111, -1) is None
        enqueue.assert_not_awaited()
    finally:
        await rpg_engine.aclose()
        await engine.aclose()
        storage.close()
