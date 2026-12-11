import random
import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from bot.clock import FakeClock
from bot.contracts import (
    ChatContext,
    GatekeeperDecision,
    IncomingMessage,
    MemoryItem,
    NewMemoryCandidate,
    NightlyReflectionResult,
    SilenceCheckDecision,
    StanceRecord,
)
from bot.engine import BotEngine
from bot.jobs import BotJobs, JobsConfig
from bot.llm_dummy import DummyLLMProvider, FixtureLLMProvider
from bot.memory_store import MemoryStore
from bot.persona import PersonaRegistry
from bot.policy import SocialPolicy
from bot.storage import SQLiteStorage
from cli_chat import CLIChatSession, ConsoleSink


def msg(chat_id: int, mid: int, text: str, timestamp: float, *, username: str = "alex") -> IncomingMessage:
    return IncomingMessage(chat_id=chat_id, message_id=mid, user_id=100, username=username, display_name=username.title(), text=text, timestamp=timestamp)


@pytest.mark.asyncio
async def test_engine_hydrates_memory_query(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "engine.db")
    personas = PersonaRegistry(Path("personas"))
    clock = FakeClock(initial_time=100.0)
    sink = ConsoleSink(printer=lambda _line: None)
    store = MemoryStore(storage.conn)
    store.add_memory(-1, "Sam promised to buy kebabs after losing Mario Kart", now=100.0)
    store.save_digests(-1, weekly_digest="Group planning Friday hangout", reflected_at=100.0)
    llm = FixtureLLMProvider(
        decisions=[GatekeeperDecision(action="reply", urge=9, memory_query="Sam Mario Kart kebabs")],
        replies=["sam still owes us kebabs"],
    )
    engine = BotEngine(storage, personas, llm, sink, clock, memory_store=store)
    incoming = msg(-1, 1, "@friend_dev_bot who pays tonight?", 100.0)
    await engine.handle_message(incoming)
    ctx = llm.reply_calls[0][0]
    assert ctx.weekly_digest == "Group planning Friday hangout"
    assert ctx.recalled_memories and "Mario Kart" in ctx.recalled_memories[0].text
    storage.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("memory_query", [None, "", "   "])
async def test_engine_skips_memory_recall_without_explicit_query(
    tmp_path: Path, memory_query: str | None,
) -> None:
    class RecallSpy(MemoryStore):
        def __init__(self, conn: sqlite3.Connection) -> None:
            super().__init__(conn)
            self.recall_calls = 0

        def recall_memories(
            self, chat_id: int, query: str | None, *, now: float,
            limit: int = 4, touch: bool = True,
        ) -> list[MemoryItem]:
            self.recall_calls += 1
            return super().recall_memories(
                chat_id, query, now=now, limit=limit, touch=touch
            )

    storage = SQLiteStorage(tmp_path / "no-memory-query.db")
    store = RecallSpy(storage.conn)
    store.add_memory(-1, "Alex asked about the sauna", now=100.0)
    llm = FixtureLLMProvider(
        decisions=[GatekeeperDecision(
            action="reply", urge=9, memory_query=memory_query
        )],
        replies=["what a coincidence"],
    )
    engine = BotEngine(
        storage,
        PersonaRegistry(Path("personas")),
        llm,
        ConsoleSink(printer=lambda _line: None),
        FakeClock(initial_time=100.0),
        memory_store=store,
    )

    await engine.handle_message(msg(-1, 1, "what about dinner?", 100.0))

    assert store.recall_calls == 0
    assert llm.reply_calls[0][0].recalled_memories == []
    storage.close()


@pytest.mark.asyncio
async def test_dummy_reply_requests_memory_recall_keywords() -> None:
    incoming = msg(-1, 1, "what did Sam promise?", 100.0)
    ctx = ChatContext(
        chat_id=-1, persona=PersonaRegistry(Path("personas")).get_for_chat(-1),
        recent_messages=[incoming],
    )

    decision = await DummyLLMProvider().decide_gatekeeper(ctx)

    assert decision.action == "reply"
    assert decision.memory_query == incoming.text


@pytest.mark.asyncio
async def test_nightly_and_cli_commands(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "jobs.db")
    personas = PersonaRegistry(Path("personas"))
    clock = FakeClock(initial_time=100.0)
    sink = ConsoleSink(printer=lambda _line: None)
    store = MemoryStore(storage.conn)
    old_memory = store.add_memory(1, "Sam still owes Alex kebabs", now=99.0)
    for i in range(3):
        storage.save_message(msg(1, i + 1, f"chat message {i}", 100.0 + i))
    llm = FixtureLLMProvider(reflections=[NightlyReflectionResult(
        weekly_digest="Updated weekly digest",
        monthly_lore="Lore",
        new_memories=[NewMemoryCandidate(
            text="Sam paid Alex back", salience=7.0,
            supersedes_memory_id=old_memory.id,
        )],
        stance_updates=[StanceRecord(entity="sam", entity_type="user", affinity=0.6, opinion="owes kebabs", flexibility=0.7)],
    )])
    policy = SocialPolicy()
    jobs = BotJobs(storage=storage, memory_store=store, persona_registry=personas, llm=llm, sink=sink, clock=clock, policy=policy)
    engine = BotEngine(storage, personas, llm, sink, clock, policy=policy, memory_store=store)
    lines: list[str] = []
    session = CLIChatSession(engine, storage, personas, clock, sink, chat_id=1, printer=lines.append, memory_store=store, jobs=jobs)
    await jobs.run_nightly_consolidation(1)
    await session.process_line("/nightly")
    await session.process_line("/memories Sam")
    await session.process_line("/stances")
    weekly, monthly, _ = store.get_digests(1)
    assert weekly == "Updated weekly digest"
    assert monthly == "Lore"
    memories = store.get_all_memories(1)
    assert len(memories) == 1
    assert memories[0].id == old_memory.id
    assert memories[0].text == "Sam paid Alex back"
    assert store.get_all_stances(1, "default")
    assert any("Sam paid Alex back" in line for line in lines)
    storage.close()


@pytest.mark.asyncio
async def test_silence_breaker_waking_window_and_last_speaker(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "silence.db")
    personas = PersonaRegistry(Path("personas"))
    zone = ZoneInfo("Europe/Helsinki")
    at_14 = datetime(2026, 7, 1, 14, 0, tzinfo=zone).timestamp()
    clock = FakeClock(initial_time=at_14)
    sink = ConsoleSink(printer=lambda _line: None)
    store = MemoryStore(storage.conn)
    storage.save_message(msg(1, 1, "human hello", at_14 - 16 * 3600.0))
    llm = FixtureLLMProvider(silence_decisions=[
        SilenceCheckDecision(should_speak=True, urge=8, opening_text="how did the interview go alex?")
    ])
    jobs = BotJobs(storage=storage, memory_store=store, persona_registry=personas, llm=llm, sink=sink, clock=clock, policy=SocialPolicy(), config=JobsConfig(min_quiet_hours=12.0, max_quiet_hours=14.0), rng=random.Random(42))
    decision = await jobs.check_silence_breaker(1)
    assert decision.should_speak
    assert sink.events[-1]["type"] == "text"
    assert storage.get_last_message_info(1)[1] is True
    clock.advance(24 * 3600.0)
    second = await jobs.check_silence_breaker(1)
    assert second.should_speak is False
    assert second.reason == "bot spoke last"
    target_outside = datetime(2026, 7, 3, 3, 30, tzinfo=zone).timestamp()
    clock.advance(target_outside - clock.now())
    outside = await jobs.check_silence_breaker(1)
    assert outside.should_speak is False
    assert outside.reason == "outside waking hours"

