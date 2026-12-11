import random
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from bot.clock import FakeClock
from bot.contracts import (
    GatekeeperDecision,
    IncomingMessage,
    NewMemoryCandidate,
    NightlyReflectionResult,
    SilenceCheckDecision,
    StanceRecord,
)
from bot.engine import BotEngine
from bot.jobs import BotJobs, JobsConfig
from bot.llm_dummy import FixtureLLMProvider
from bot.memory_store import MemoryStore
from bot.persona import PersonaRegistry
from bot.policy import SocialPolicy
from bot.storage import SQLiteStorage
from cli_chat import CLIChatSession, ConsoleSink


def msg(chat_id: int, mid: int, text: str, timestamp: float, *, username: str = "alex") -> IncomingMessage:
    return IncomingMessage(chat_id=chat_id, message_id=mid, user_id=100, username=username, display_name=username.title(), text=text, timestamp=timestamp)


def test_fts5_recall_sanitizes_punctuation_and_reinforces(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "memory.db")
    store = MemoryStore(storage.conn)
    first = store.add_memory(1, "Alex lost 20 euros betting on sauna endurance", now=100.0)
    store.add_memory(1, "Maria hates pineapple pizza", now=100.0)
    recalled = store.recall_memories(1, "Alex's sauna-bet?! @bot", now=200.0)
    assert recalled and "sauna" in recalled[0].text
    assert recalled[0].recall_count == 1
    assert recalled[0].salience == pytest.approx(first.salience + 0.3)
    assert store.recall_memories(1, "??? !!!", now=200.0) == []
    storage.close()


def test_forgetting_curve_blurs_and_deletes(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "decay.db")
    store = MemoryStore(storage.conn)
    store.add_memory(1, "trivia", salience=2.2, now=100.0)
    store.add_memory(1, "old planning note", salience=3.6, now=100.0)
    store.add_memory(1, "core joke", salience=9.0, now=100.0)
    row = storage.conn.execute("UPDATE memories SET recall_count=4 WHERE text='core joke'")
    assert row.rowcount == 1
    deleted, blurred = store.decay_memories(1, 100.0 + 14 * 86400.0)
    assert deleted == 1 and blurred == 1
    assert store.recall_memories(1, "trivia", now=100.0 + 14 * 86400.0) == []
    memories = store.get_all_memories(1)
    medium_item = next(item for item in memories if "planning" in item.text)
    assert 1.5 <= medium_item.salience < 3.0
    assert medium_item.text.startswith("[fuzzy] ")
    core = next(item for item in memories if "core joke" in item.text)
    assert core.salience >= 5.0 and not core.text.startswith("[fuzzy] ")
    storage.close()


def test_decay_keeps_core_floor_and_recall_time(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "core-decay.db")
    store = MemoryStore(storage.conn)
    memory = store.add_memory(1, "core memory", salience=8.6, now=100.0)
    storage.conn.execute("UPDATE memories SET recall_count=3 WHERE id=?", (memory.id,))
    first_decay = 100.0 + 2 * 3600
    store.decay_memories(1, first_decay)
    for day in range(1, 201):
        store.decay_memories(1, first_decay + day * 86400)

    row = storage.conn.execute("SELECT * FROM memories WHERE id=?", (memory.id,)).fetchone()
    assert row["salience"] >= 5.0
    assert row["peak_salience"] == pytest.approx(8.6)
    assert row["last_recalled_at"] == 100.0
    assert row["last_decayed_at"] == first_decay + 200 * 86400
    storage.close()


def test_blurred_memory_does_not_add_fuzzy_fts_term(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "blurred-fts.db")
    store = MemoryStore(storage.conn)
    store.add_memory(1, "turtle crossed the garden", salience=3.6, now=100.0)
    store.decay_memories(1, 100.0 + 14 * 86400)

    assert store.recall_memories(1, "fuzzy", now=100.0) == []
    recalled = store.recall_memories(1, "turtle", now=100.0, touch=False)
    assert recalled and recalled[0].text.startswith("[fuzzy] ")
    storage.close()


def test_stance_topic_matches_word_boundaries(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "stance-boundaries.db")
    store = MemoryStore(storage.conn)
    store.apply_stance_update(1, "default", StanceRecord(entity="ai", opinion="AI", affinity=0.1), 1.0)
    store.apply_stance_update(1, "default", StanceRecord(entity="go", opinion="Go", affinity=0.1), 1.0)

    assert store.get_relevant_stances(1, "default", [msg(1, 1, "wait, said we're going", 2.0)]) == []
    matched = store.get_relevant_stances(1, "default", [msg(1, 2, "AI and Go", 3.0)])
    assert {stance.entity for stance in matched} == {"ai", "go"}
    storage.close()


def test_memory_schema_includes_decay_fields_and_chat_index(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "memory-schema.db")
    MemoryStore(storage.conn)
    columns = {row["name"] for row in storage.conn.execute("PRAGMA table_info(memories)")}
    indexes = {row["name"] for row in storage.conn.execute("PRAGMA index_list(memories)")}
    assert {"peak_salience", "last_decayed_at"} <= columns
    assert "idx_memories_chat" in indexes
    storage.close()


def test_clear_chat_state_can_clear_persona_or_shared_lore(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "clear-memory.db")
    store = MemoryStore(storage.conn)
    for persona in ("default", "cynic"):
        store.apply_stance_update(1, persona, StanceRecord(entity="sam", opinion=persona), 1.0)
    store.add_memory(1, "shared fact", now=1.0)
    store.save_digests(1, weekly_digest="weekly", monthly_lore="lore", reflected_at=1.0)

    store.clear_chat_state(1, persona_slug="default")
    assert store.get_all_stances(1, "default") == []
    assert store.get_all_stances(1, "cynic")
    assert store.get_all_memories(1)
    store.clear_chat_state(1, shared_lore=True)
    assert store.get_all_memories(1) == []
    assert store.get_digests(1) == ("", "", 0.0)
    assert store.get_all_stances(1, "cynic")
    storage.close()


def test_stance_drift_and_persona_isolation(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "stances.db")
    store = MemoryStore(storage.conn)
    crypto = StanceRecord(entity="crypto", entity_type="topic", affinity=-0.6, opinion="skeptical", flexibility=0.1)
    alex = StanceRecord(entity="alex", entity_type="user", affinity=0.0, opinion="neutral", flexibility=0.8)
    store.apply_stance_update(1, "default", crypto, 200.0)
    store.apply_stance_update(1, "default", alex, 200.0)
    store.apply_stance_update(1, "default", StanceRecord(entity="crypto", affinity=1.0, opinion="bullish", flexibility=0.1), 300.0)
    store.apply_stance_update(1, "default", StanceRecord(entity="alex", affinity=1.0, opinion="friendly", flexibility=0.8), 300.0)
    by_entity = {item.entity: item for item in store.get_all_stances(1, "default")}
    assert by_entity["crypto"].affinity == pytest.approx(-0.44)
    assert by_entity["alex"].affinity == pytest.approx(0.8)
    assert store.get_all_stances(1, "cynic") == []
    storage.close()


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
async def test_nightly_and_cli_commands(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "jobs.db")
    personas = PersonaRegistry(Path("personas"))
    clock = FakeClock(initial_time=100.0)
    sink = ConsoleSink(printer=lambda _line: None)
    store = MemoryStore(storage.conn)
    for i in range(3):
        storage.save_message(msg(1, i + 1, f"chat message {i}", 100.0 + i))
    llm = FixtureLLMProvider(reflections=[NightlyReflectionResult(
        weekly_digest="Updated weekly digest",
        monthly_lore="Lore",
        new_memories=[NewMemoryCandidate(text="Mario Kart promise", salience=7.0)],
        stance_updates=[StanceRecord(entity="sam", entity_type="user", affinity=0.6, opinion="owes kebabs", flexibility=0.7)],
    )])
    policy = SocialPolicy()
    jobs = BotJobs(storage=storage, memory_store=store, persona_registry=personas, llm=llm, sink=sink, clock=clock, policy=policy)
    engine = BotEngine(storage, personas, llm, sink, clock, policy=policy, memory_store=store)
    lines: list[str] = []
    session = CLIChatSession(engine, storage, personas, clock, sink, chat_id=1, printer=lines.append, memory_store=store, jobs=jobs)
    await jobs.run_nightly_consolidation(1)
    await session.process_line("/nightly")
    await session.process_line("/memories Mario")
    await session.process_line("/stances")
    weekly, monthly, _ = store.get_digests(1)
    assert weekly == "Updated weekly digest"
    assert monthly == "Lore"
    assert store.get_all_memories(1)
    assert store.get_all_stances(1, "default")
    assert any("Mario" in line for line in lines)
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

