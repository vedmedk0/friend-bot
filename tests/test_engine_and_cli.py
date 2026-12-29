from pathlib import Path

import pytest

from bot.clock import FakeClock
from bot.contracts import (
    ChatSink,
    GatekeeperDecision,
    IncomingMessage,
    LLMProvider,
)
from bot.engine import BotEngine
from bot.llm_dummy import DummyLLMProvider, FixtureLLMProvider
from bot.persona import PersonaRegistry
from bot.storage import SQLiteStorage
from cli_chat import CLIChatSession, ConsoleSink


def message(
    chat_id: int,
    message_id: int,
    text: str,
    timestamp: float = 100.0,
) -> IncomingMessage:
    return IncomingMessage(
        chat_id=chat_id,
        message_id=message_id,
        user_id=100,
        username="alex",
        display_name="Alex",
        text=text,
        timestamp=timestamp,
    )


def test_protocols() -> None:
    assert isinstance(DummyLLMProvider(), LLMProvider)
    assert isinstance(FixtureLLMProvider(), LLMProvider)
    assert isinstance(ConsoleSink(), ChatSink)


@pytest.mark.asyncio
async def test_dummy_engine_flows(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "engine.db")
    personas = PersonaRegistry(Path("personas"))
    clock = FakeClock(initial_time=100.0)
    sink = ConsoleSink(printer=lambda _line: None)
    engine = BotEngine(storage, personas, DummyLLMProvider(), sink, clock)

    decision = await engine.handle_message(message(-1, 1, "just had lunch"))
    assert decision.action == "ignore"
    assert sink.events == []
    assert storage.count_messages(-1) == 1

    decision = await engine.handle_message(message(-1, 2, "anyone up for sauna!"))
    assert decision.action == "react"
    assert sink.events[-1]["emoji"] == "👀"
    assert sink.events[-1]["message_id"] == 2
    assert storage.count_messages(-1) == 2

    decision = await engine.handle_message(message(-1, 3, "what do you think @friend_dev_bot?"))
    assert decision.action == "reply"
    assert [event["type"] for event in sink.events[-2:]] == ["typing", "text"]
    assert "[Medved/dummy]" in str(sink.events[-1]["text"])
    assert sink.events[-1]["reply_to"] == 3
    assert len(clock.sleep_history) == 1
    assert storage.count_messages(-1) == 4
    storage.close()


@pytest.mark.asyncio
async def test_empty_reply_emits_no_typing_or_text(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "empty-reply.db")
    sink = ConsoleSink(printer=lambda _line: None)
    engine = BotEngine(
        storage,
        PersonaRegistry(Path("personas")),
        FixtureLLMProvider(
            decisions=[GatekeeperDecision(action="reply", urge=9)],
            replies=["  "],
        ),
        sink,
        FakeClock(initial_time=100.0),
    )

    await engine.handle_message(message(-1, 1, "say something?"))

    assert sink.events == []
    storage.close()


@pytest.mark.asyncio
async def test_quote_reply_targets_selected_or_latest_human_message(
    tmp_path: Path,
) -> None:
    for chat_id, target_message_id in ((-1, 1), (-2, 3)):
        storage = SQLiteStorage(tmp_path / f"smart-quote-{abs(chat_id)}.db")
        sink = ConsoleSink(printer=lambda _line: None)
        engine = BotEngine(
            storage,
            PersonaRegistry(Path("personas")),
            FixtureLLMProvider(
                decisions=[
                    GatekeeperDecision(
                        action="reply", urge=9, target_message_id=target_message_id
                    )
                ],
                replies=["selected reply"],
            ),
            sink,
            FakeClock(initial_time=100.0),
        )
        storage.save_message(message(chat_id, 1, "first"))
        storage.save_message(message(chat_id, 2, "second"))

        await engine.handle_message(message(chat_id, 3, "hello?"))

        text_events = [event for event in sink.events if event["type"] == "text"]
        assert text_events[-1]["reply_to"] == target_message_id
        storage.close()

    storage = SQLiteStorage(tmp_path / "smart-quote-bot-target.db")
    sink = ConsoleSink(printer=lambda _line: None)
    engine = BotEngine(
        storage,
        PersonaRegistry(Path("personas")),
        FixtureLLMProvider(
            decisions=[
                GatekeeperDecision(action="reply", urge=9, target_message_id=2)
            ],
            replies=["safe fallback"],
        ),
        sink,
        FakeClock(initial_time=100.0),
    )
    storage.save_message(message(-3, 1, "human message"))
    storage.save_message(
        message(-3, 2, "bot message").model_copy(update={"is_from_bot": True}),
        is_from_bot=True,
    )

    await engine.handle_message(message(-3, 3, "follow-up"))

    text_events = [event for event in sink.events if event["type"] == "text"]
    assert text_events[-1]["reply_to"] == 3
    storage.close()


@pytest.mark.asyncio
async def test_duplicate_guard(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "duplicate.db")
    personas = PersonaRegistry(Path("personas"))
    fixture = FixtureLLMProvider(decisions=[GatekeeperDecision(action="react", emoji="ok")])
    clock = FakeClock()
    sink = ConsoleSink(printer=lambda _line: None)
    engine = BotEngine(storage, personas, fixture, sink, clock)
    msg = message(-1, 1, "hello")

    await engine.handle_message(msg)
    decision = await engine.handle_message(msg)

    assert decision.reason == "duplicate message"
    assert len(fixture.gatekeeper_calls) == 1
    storage.close()


@pytest.mark.asyncio
async def test_handle_message_persists_persona_name_as_mention(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "hard-trigger.db")
    personas = PersonaRegistry(Path("personas"))
    fixture = FixtureLLMProvider([GatekeeperDecision(action="ignore")])
    engine = BotEngine(
        storage,
        personas,
        fixture,
        ConsoleSink(printer=lambda _line: None),
        FakeClock(initial_time=100.0),
    )

    await engine.handle_message(message(-1, 1, "Mika, what do you think?"))

    stored = storage.get_message_by_id(-1, 1)
    assert stored is not None and not stored.is_bot_mentioned
    assert fixture.gatekeeper_calls[0].recent_messages[0].is_bot_mentioned is False
    storage.close()


@pytest.mark.asyncio
async def test_cli_end_to_end(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "cli.db")
    personas = PersonaRegistry(Path("personas"))
    clock = FakeClock()
    sink = ConsoleSink(printer=lambda _line: None)
    engine = BotEngine(storage, personas, DummyLLMProvider(), sink, clock)
    session = CLIChatSession(engine, storage, personas, clock, sink, printer=lambda _line: None)

    assert await session.process_line("alex: sauna tonight!") is True
    assert sink.events == []
    assert await session.process_line("/flush") is True
    assert sink.events[-1]["type"] == "reaction"
    assert await session.process_line("/persona cynic") is True
    assert personas.get_for_chat(-1001).name == "Riku"
    assert await session.process_line("maria: you coming @bot?") is True
    assert sink.events[-1]["type"] == "text"
    assert str(sink.events[-1]["text"]).startswith("[Riku/dummy]")

    recent = storage.get_recent_messages(-1001)
    bot_msg = next(msg for msg in reversed(recent) if storage.is_bot_message(-1001, msg.message_id))
    assert await session.process_line(f"/reply {bot_msg.message_id} alex: bold claim") is True
    assert sink.events[-1]["type"] == "text"
    assert await session.process_line("/quit") is False
    storage.close()
