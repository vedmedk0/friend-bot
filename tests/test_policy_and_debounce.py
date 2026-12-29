import asyncio
from pathlib import Path

import pytest

from bot.clock import FakeClock, SystemClock
from bot.contracts import GatekeeperDecision, IncomingMessage
from bot.engine import BotEngine
from bot.llm_dummy import DummyLLMProvider, FixtureLLMProvider
from bot.persona import PersonaRegistry
from bot.policy import PolicyConfig, SocialPolicy
from bot.storage import SQLiteStorage
from cli_chat import ConsoleSink


def message(
    chat_id: int,
    message_id: int,
    text: str,
    timestamp: float,
    *,
    mentioned: bool = False,
    external_bot: bool = False,
) -> IncomingMessage:
    return IncomingMessage(
        chat_id=chat_id,
        message_id=message_id,
        user_id=100,
        username="alex",
        display_name="Alex",
        text=text,
        timestamp=timestamp,
        is_bot_mentioned=mentioned,
        is_external_bot=external_bot,
    )


def engine_for(
    tmp_path: Path,
    llm,
    clock,
    *,
    policy: SocialPolicy | None = None,
    auto_schedule: bool = False,
) -> tuple[BotEngine, SQLiteStorage, ConsoleSink]:
    storage = SQLiteStorage(tmp_path / "stage3.db")
    personas = PersonaRegistry(Path("personas"))
    sink = ConsoleSink(printer=lambda _line: None)
    engine = BotEngine(
        storage,
        personas,
        llm,
        sink,
        clock,
        policy=policy,
        auto_schedule=auto_schedule,
    )
    return engine, storage, sink


@pytest.mark.asyncio
async def test_burst_debounce_batches_into_single_gatekeeper_call(
    tmp_path: Path,
) -> None:
    llm = FixtureLLMProvider([GatekeeperDecision(action="react", urge=7, emoji="🔥")])
    clock = FakeClock(initial_time=0.0)
    engine, storage, _ = engine_for(tmp_path, llm, clock)
    for offset, text in enumerate(["one", "two", "three", "four"]):
        clock.advance(offset * 2 - clock.now())
        await engine.enqueue_message(message(-1, offset + 1, text, clock.now()))
    clock.advance(10.0)
    await engine.flush_due()
    assert len(llm.gatekeeper_calls) == 0
    clock.advance(12.0)
    await engine.flush_due()
    assert len(llm.gatekeeper_calls) == 1
    assert len(llm.gatekeeper_calls[0].recent_messages) == 4
    storage.close()


@pytest.mark.asyncio
async def test_max_wait_cap_flushes_nonstop_chatter_at_60s(
    tmp_path: Path,
) -> None:
    llm = FixtureLLMProvider([GatekeeperDecision(action="ignore", urge=0)])
    clock = FakeClock(initial_time=0.0)
    engine, storage, _ = engine_for(tmp_path, llm, clock)
    for index in range(7):
        await engine.enqueue_message(message(-1, index + 1, f"chat {index}", clock.now()))
        await engine.flush_due()
        if index < 6:
            clock.advance(10.0)
    assert len(llm.gatekeeper_calls) == 1
    storage.close()


@pytest.mark.asyncio
async def test_low_signal_short_chatter_dropped_with_zero_llm_calls(
    tmp_path: Path,
) -> None:
    llm = FixtureLLMProvider()
    clock = FakeClock(initial_time=0.0)
    engine, storage, _ = engine_for(tmp_path, llm, clock)
    await engine.enqueue_message(message(-1, 1, "ok", 0.0))
    await engine.enqueue_message(message(-1, 2, "nice", 1.0))
    clock.advance(20.0)
    await engine.flush_due()
    assert llm.gatekeeper_calls == []
    state = engine.policy.get_state(-1)
    assert state.pending_count == 2
    assert state.evaluated_pending_count == 2
    storage.close()


@pytest.mark.asyncio
async def test_external_bot_only_chatter_makes_no_gatekeeper_calls(
    tmp_path: Path,
) -> None:
    llm = FixtureLLMProvider()
    clock = FakeClock(initial_time=0.0)
    engine, storage, _ = engine_for(tmp_path, llm, clock)
    for index in range(5):
        await engine.enqueue_message(
            message(
                -1, index + 1, f"automated update {index}", clock.now(),
                external_bot=True,
            )
        )
    clock.advance(20.0)
    await engine.flush_due()
    assert llm.gatekeeper_calls == []
    storage.close()


@pytest.mark.asyncio
async def test_bot_to_bot_turn_limit_resets_after_human_message(
    tmp_path: Path,
) -> None:
    llm = FixtureLLMProvider(
        [
            GatekeeperDecision(
                action="reply", urge=10, target_message_id=1
            ),
            GatekeeperDecision(
                action="reply", urge=10, target_message_id=4
            ),
        ],
        replies=["first reply", "reply after human"],
    )
    clock = FakeClock(initial_time=0.0)
    policy = SocialPolicy(PolicyConfig(max_bot_replies_without_human=1))
    engine, storage, _ = engine_for(tmp_path, llm, clock, policy=policy)

    await engine.enqueue_message(
        message(
            -1, 1, "@friend_dev_bot hello", clock.now(),
            mentioned=True, external_bot=True,
        )
    )
    assert len(llm.gatekeeper_calls) == 1
    assert policy.get_state(-1).bot_replies_since_human == 1

    await engine.enqueue_message(
        message(
            -1, 2, "@friend_dev_bot another ping", clock.now(),
            mentioned=True, external_bot=True,
        )
    )
    clock.advance(20.0)
    await engine.flush_due()
    assert len(llm.gatekeeper_calls) == 1

    await engine.enqueue_message(message(-1, 3, "human message", clock.now()))
    assert policy.get_state(-1).bot_replies_since_human == 0
    await engine.enqueue_message(
        message(
            -1, 4, "@friend_dev_bot ping after human", clock.now(),
            mentioned=True, external_bot=True,
        )
    )
    assert len(llm.gatekeeper_calls) == 2
    assert policy.get_state(-1).bot_replies_since_human == 1
    storage.close()


@pytest.mark.asyncio
async def test_hard_trigger_persona_name_flushes_buffered_batch_immediately(
    tmp_path: Path,
) -> None:
    llm = FixtureLLMProvider([GatekeeperDecision(action="react", urge=7, emoji="👀")])
    clock = FakeClock(initial_time=0.0)
    engine, storage, _ = engine_for(tmp_path, llm, clock)
    result = await engine.enqueue_message(message(-1, 1, "anyone hungry", 0.0))
    assert result is None
    decision = await engine.enqueue_message(message(-1, 2, "Medved are you in", 1.0))
    assert decision is not None
    assert len(llm.gatekeeper_calls) == 1
    assert len(llm.gatekeeper_calls[0].recent_messages) == 2
    stored = storage.get_message_by_id(-1, 2)
    assert stored is not None and not stored.is_bot_mentioned
    storage.close()


@pytest.mark.asyncio
async def test_hard_trigger_debounce_batches_following_line(tmp_path: Path) -> None:
    llm = FixtureLLMProvider([GatekeeperDecision(action="react", urge=7, emoji="👀")])
    clock = FakeClock(initial_time=0.0)
    policy = SocialPolicy(PolicyConfig(hard_trigger_debounce_seconds=2.5))
    engine, storage, _ = engine_for(tmp_path, llm, clock, policy=policy)

    await engine.enqueue_message(message(-1, 1, "Medved", 0.0))
    clock.advance(1.0)
    await engine.enqueue_message(message(-1, 2, "free at 8?", 1.0))
    clock.advance(2.4)
    await engine.flush_due()
    assert llm.gatekeeper_calls == []

    clock.advance(0.1)
    await engine.flush_due()
    assert len(llm.gatekeeper_calls) == 1
    assert len(llm.gatekeeper_calls[0].recent_messages) == 2
    storage.close()


def test_warm_window_allows_single_unmentioned_follow_up() -> None:
    policy = SocialPolicy()
    policy.record_bot_reply(-1, 100.0)
    policy.record_incoming(-1, message(-1, 1, "free at 8?", 120.0), 120.0, hard_trigger=False)

    assert policy.should_call_gatekeeper(-1, 135.0) == (True, "warm follow-up ready")


def test_sliding_chatter_window_keeps_messages_three_minutes_apart() -> None:
    policy = SocialPolicy()
    for message_id, now in enumerate((0.0, 180.0, 360.0), start=1):
        policy.record_incoming(
            -1,
            message(-1, message_id, f"chat {message_id}", now),
            now,
            hard_trigger=False,
        )
        policy.defer_or_clear_batch(
            -1,
            now,
            "below chatter threshold",
        )

    assert policy.get_state(-1).pending_count == 3
    assert policy.should_call_gatekeeper(-1, 360.0) == (
        True,
        "chatter batch ready",
    )


def test_post_silence_reentry_requires_two_messages_and_urge_four() -> None:
    policy = SocialPolicy()
    policy.seed_history(
        -1,
        last_message_at=0.0,
        last_bot_reply_at=0.0,
    )
    policy.record_incoming(
        -1,
        message(-1, 1, "new topic", 7200.0),
        7200.0,
        hard_trigger=False,
    )
    assert policy.is_reentry(-1, 7200.0)
    assert policy.should_call_gatekeeper(-1, 7200.0)[0] is False

    policy.record_incoming(
        -1,
        message(-1, 2, "someone has thoughts", 7201.0),
        7201.0,
        hard_trigger=False,
    )
    assert policy.should_call_gatekeeper(-1, 7201.0) == (
        True,
        "reentry chatter ready",
    )
    allowed = policy.apply_energy_gate(
        -1,
        GatekeeperDecision(action="reply", urge=4),
        7201.0,
        hard_trigger=False,
        reentry=True,
    )
    assert allowed.action == "reply"

    policy.record_bot_reply(-1, 7201.0)
    assert policy.get_state(-1).reentry_until is None


@pytest.mark.asyncio
async def test_slow_chatter_accumulates_across_quiet_periods(tmp_path: Path) -> None:
    llm = FixtureLLMProvider([GatekeeperDecision(action="ignore", urge=0)])
    clock = FakeClock(initial_time=0.0)
    engine, storage, _ = engine_for(tmp_path, llm, clock)

    for index in range(3):
        await engine.enqueue_message(message(-1, index + 1, f"chat {index}", clock.now()))
        if index < 2:
            clock.advance(15.0)
            await engine.flush_due()
            assert engine.policy.get_state(-1).pending_count == index + 1
            clock.advance(10.0)

    clock.advance(15.0)
    await engine.flush_due()

    assert len(llm.gatekeeper_calls) == 1
    assert engine.policy.get_state(-1).pending_count == 0
    storage.close()


@pytest.mark.asyncio
async def test_energy_exhaustion_downgrades_replies_and_recovers(
    tmp_path: Path,
) -> None:
    llm = DummyLLMProvider()
    clock = FakeClock(initial_time=0.0)
    engine, storage, _sink = engine_for(tmp_path, llm, clock)
    decisions = []
    for index in range(1, 8):
        clock.advance(1.0 if index > 1 else 0.0)
        decision = await engine.enqueue_message(
            message(
                -1,
                100 + index,
                f"question {index}?",
                clock.now(),
                mentioned=True,
            )
        )
        assert decision is not None
        decisions.append(decision)
    assert [decision.action for decision in decisions[:6]] == ["reply"] * 6
    assert decisions[6].action == "ignore"
    assert decisions[6].emoji is None
    assert engine.policy.get_state(-1).energy < 0.15
    clock.advance(600.0)
    decision = await engine.enqueue_message(
        message(-1, 8, "@bot still there?", clock.now(), mentioned=True)
    )
    assert decision is not None
    assert decision.action == "reply"
    assert engine.policy.get_state(-1).energy > 0.15
    storage.close()


@pytest.mark.asyncio
async def test_auto_schedule_background_timer(tmp_path: Path) -> None:
    llm = FixtureLLMProvider([GatekeeperDecision(action="react", urge=7, emoji="🔥")])
    clock = SystemClock()
    policy = SocialPolicy(PolicyConfig(debounce_seconds=0.04, min_chatter_messages=2))
    engine, storage, sink = engine_for(tmp_path, llm, clock, policy=policy, auto_schedule=True)
    await engine.enqueue_message(message(-1, 1, "one", clock.now()))
    await engine.enqueue_message(message(-1, 2, "two", clock.now()))
    await asyncio.sleep(0.09)
    assert len(llm.gatekeeper_calls) == 1
    assert sink.events[-1]["type"] == "reaction"
    await engine.aclose()
    storage.close()


@pytest.mark.asyncio
async def test_concurrent_flushes_for_chat_do_not_overlap_llm_calls(
    tmp_path: Path,
) -> None:
    class BlockingLLM(FixtureLLMProvider):
        def __init__(self) -> None:
            super().__init__()
            self.active_calls = 0
            self.max_active_calls = 0
            self.call_count = 0
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def decide_gatekeeper(self, ctx):
            self.call_count += 1
            self.active_calls += 1
            self.max_active_calls = max(self.max_active_calls, self.active_calls)
            self.started.set()
            try:
                await self.release.wait()
                return GatekeeperDecision(action="ignore", urge=0)
            finally:
                self.active_calls -= 1

    llm = BlockingLLM()
    engine, storage, _ = engine_for(tmp_path, llm, FakeClock())
    await engine.enqueue_message(message(-1, 1, "pending", 0.0))

    first = asyncio.create_task(engine.flush_chat(-1, force=True))
    await llm.started.wait()
    second = asyncio.create_task(
        engine.enqueue_message(message(-1, 2, "Medved are you in", 1.0))
    )
    await asyncio.sleep(0)
    assert llm.max_active_calls == 1
    assert llm.call_count == 1

    llm.release.set()
    await asyncio.gather(first, second)
    assert llm.max_active_calls == 1
    assert llm.call_count == 2
    await engine.aclose()
    storage.close()
