from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.clock import FakeClock
from bot.config import AppConfig
from bot.engine import BotEngine
from bot.llm_dummy import DummyLLMProvider
from bot.persona import PersonaRegistry
from bot.pikcha import PikchaService
from bot.storage import SQLiteStorage
from bot.telegram_app import TelegramApp, build_dispatcher
from bot.telegram_io import TelegramSink
from tests.test_router_and_pikcha import close_app
from tests.test_router_and_pikcha import make_app as make_routing_app
from tests.test_router_and_pikcha import make_message as routing_message


class FakeBot:
    def __init__(self) -> None:
        self.actions: list[tuple[int, str]] = []
        self.messages: list[dict[str, object]] = []

    async def send_chat_action(self, *, chat_id: int, action: str) -> None:
        self.actions.append((chat_id, action))

    async def send_message(self, **kwargs) -> SimpleNamespace:
        self.messages.append(kwargs)
        return SimpleNamespace(message_id=1)


class FakePikcha(PikchaService):
    def __init__(self) -> None:
        self.calls: list[tuple[int, str, int | None]] = []

    async def send_pikcha(
        self, chat_id: int, query: str, *, reply_to_message_id: int | None = None
    ) -> str:
        self.calls.append((chat_id, query, reply_to_message_id))
        return "pikcha_sent"

    async def aclose(self) -> None:
        pass


def make_message(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        chat=SimpleNamespace(id=-100123),
        message_id=17,
        from_user=SimpleNamespace(id=42, is_bot=False),
        text=text,
        caption=None,
    )


@pytest.mark.asyncio
async def test_pikcha_text_and_callback_use_router_and_clear_spinner(
    tmp_path: Path,
) -> None:
    storage = SQLiteStorage(tmp_path / "telegram-routing.db")
    personas = PersonaRegistry(Path("personas"))
    engine = BotEngine(
        storage, personas, DummyLLMProvider(), TelegramSink(FakeBot()), FakeClock()
    )
    pikcha = FakePikcha()
    app = TelegramApp(
        AppConfig(allowed_chat_ids=frozenset({-100123})),
        engine,
        personas,
        777,
        "friend_dev_bot",
        pikcha=pikcha,
    )

    assert await app.handle_tg_message(make_message("МЕПИКЧА  cats\n and dogs ")) == (
        "pikcha_sent"
    )
    assert pikcha.calls == [(-100123, "cats and dogs", 17)]

    answers: list[bool] = []

    async def answer() -> None:
        answers.append(True)

    callback = SimpleNamespace(
        data="m_pikcha more cats",
        from_user=SimpleNamespace(id=42),
        message=make_message(""),
        answer=answer,
    )
    assert await app.handle_tg_callback(callback) == "pikcha_sent"
    assert answers == [True]
    assert pikcha.calls[-1] == (-100123, "more cats", 17)

    missing_message = SimpleNamespace(
        data="m_pikcha cats", from_user=None, message=None, answer=answer
    )
    assert await app.handle_tg_callback(missing_message) == "ignored_callback"

    unauthorized = SimpleNamespace(
        data="m_pikcha cats",
        from_user=SimpleNamespace(id=42),
        message=SimpleNamespace(
            chat=SimpleNamespace(id=-100999), message_id=18
        ),
        answer=answer,
    )
    assert await app.handle_tg_callback(unauthorized) == "unauthorized_chat"
    assert len(answers) == 3
    assert len(pikcha.calls) == 2

    await app.pikcha.aclose()
    await engine.aclose()
    storage.close()


@pytest.mark.asyncio
async def test_unhandled_commands_external_bots_and_repeated_dispatchers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, storage, _, _, searcher = make_routing_app(
        tmp_path, allow_other_bots=True
    )
    enqueue = AsyncMock()
    monkeypatch.setattr(app.engine, "enqueue_message", enqueue)
    try:
        assert build_dispatcher(app) is not None
        assert build_dispatcher(app) is not None
        assert await app.handle_tg_message(routing_message("/unknown")) == "ignored_command"
        assert await app.handle_tg_message(
            routing_message("/status@otherbot")
        ) == "ignored_command"
        assert await app.handle_tg_message(
            routing_message("/status", is_bot=True)
        ) == "ignored_bot_command"
        enqueue.assert_not_awaited()
        assert await app.handle_tg_message(
            routing_message("мепикча коты", user_id=99, is_bot=True)
        ) == "enqueued"
        enqueue.assert_awaited_once()
        assert searcher.calls == []
    finally:
        await close_app(app, storage)
