import json
import random
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest

from bot.clock import FakeClock
from bot.contracts import (
    GatekeeperDecision,
    IncomingMessage,
    SilenceCheckDecision,
)
from bot.engine import BotEngine
from bot.jobs import BotJobs, JobsConfig
from bot.llm_dummy import FixtureLLMProvider
from bot.llm_openrouter import OpenRouterLLMProvider
from bot.memory_store import MemoryStore
from bot.persona import PersonaRegistry
from bot.policy import SocialPolicy
from bot.storage import SQLiteStorage


def message(chat_id: int, message_id: int, text: str, timestamp: float) -> IncomingMessage:
    return IncomingMessage(
        chat_id=chat_id,
        message_id=message_id,
        user_id=100,
        username="alex",
        display_name="Alex",
        text=text,
        timestamp=timestamp,
    )


class ReturningSink:
    def __init__(self, sent_id: int | None) -> None:
        self.sent_id = sent_id

    async def send_typing(self, chat_id: int) -> None:
        _ = chat_id

    async def send_text(
        self, chat_id: int, text: str, reply_to_message_id: int | None = None, *,
        parse_mode: str | None = None, reply_markup=None,
    ) -> int | None:
        _ = (chat_id, text, reply_to_message_id, parse_mode, reply_markup)
        return self.sent_id

    async def send_photo(self, chat_id: int, photo_url: str, **kwargs) -> None:
        _ = (chat_id, photo_url, kwargs)

    async def send_chat_action(self, chat_id: int, action: str = "upload_photo") -> None:
        _ = (chat_id, action)

    async def send_reaction(
        self, chat_id: int, message_id: int, emoji: str
    ) -> None:
        _ = (chat_id, message_id, emoji)


@pytest.mark.asyncio
async def test_openrouter_reflection_failure_retries_without_decay_or_checkpoint(
    tmp_path: Path,
) -> None:
    zone = ZoneInfo("Europe/Helsinki")
    now = datetime(2026, 7, 1, 4, 0, tzinfo=zone).timestamp()
    clock = FakeClock(initial_time=now)
    storage = SQLiteStorage(tmp_path / "nightly-failure.db")
    memory_store = MemoryStore(storage.conn)
    memory_store.save_digests(
        1,
        weekly_digest="prior week",
        monthly_lore="Keep the group's long-running tradition",
        reflected_at=now - 86400.0,
    )
    storage.save_message(message(1, 12, "day message to reflect", now - 1800.0))
    memory_store.add_memory(1, "old memory", salience=8.0, now=now - 30 * 86400.0)
    requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(503, json={"error": "temporarily unavailable"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenRouterLLMProvider(api_key="test-key", http_client=client)
    jobs = BotJobs(
        storage=storage,
        memory_store=memory_store,
        persona_registry=PersonaRegistry(Path("personas")),
        llm=provider,
        sink=ReturningSink(None),
        clock=clock,
        policy=SocialPolicy(),
        config=JobsConfig(timezone="Europe/Helsinki", nightly_hour=3),
    )
    initial_digests = memory_store.get_digests(1)
    initial_salience = memory_store.get_all_memories(1)[0].salience

    await jobs.tick_chat(1)
    assert memory_store.get_digests(1) == initial_digests
    assert memory_store.get_all_memories(1)[0].salience == initial_salience
    await jobs.tick_chat(1)

    assert len(requests) == 2
    assert all(request["max_tokens"] == 8192 for request in requests)
    for request in requests:
        prompt = request["messages"]
        assert "day message to reflect" in prompt[1]["content"]
        assert "Keep the group's long-running tradition" in prompt[1]["content"]
        assert "Set monthly_lore to null" in prompt[0]["content"]
    assert memory_store.get_digests(1) == initial_digests
    assert memory_store.get_all_memories(1)[0].salience == initial_salience

    await provider.aclose()
    storage.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sent_id", "previous_id", "expected_bot_id", "should_speak"),
    [(105, 104, 105, True), (None, 105, -1, True), (0, 105, None, False)],
)
async def test_silence_breaker_uses_safe_message_ids(
    tmp_path: Path,
    sent_id: int | None,
    previous_id: int,
    expected_bot_id: int | None,
    should_speak: bool,
) -> None:
    zone = ZoneInfo("Europe/Helsinki")
    now = datetime(2026, 7, 1, 14, 0, tzinfo=zone).timestamp()
    clock = FakeClock(initial_time=now)
    storage = SQLiteStorage(tmp_path / f"silence-{sent_id}.db")
    storage.save_message(message(1, previous_id, "human hello", now - 16 * 3600.0))
    policy = SocialPolicy()
    llm = FixtureLLMProvider(silence_decisions=[
        SilenceCheckDecision(
            should_speak=True, urge=8, opening_text="anyone still around?"
        )
    ])
    jobs = BotJobs(
        storage=storage,
        memory_store=MemoryStore(storage.conn),
        persona_registry=PersonaRegistry(Path("personas")),
        llm=llm,
        sink=ReturningSink(sent_id),
        clock=clock,
        policy=policy,
        config=JobsConfig(min_quiet_hours=12.0, max_quiet_hours=14.0),
        rng=random.Random(42),
    )
    energy_before = policy.current_energy(1, now)

    decision = await jobs.check_silence_breaker(1)

    assert decision.should_speak is should_speak
    if expected_bot_id is None:
        assert decision.reason == "send_failed"
        assert storage.count_messages(1) == 1
        assert policy.current_energy(1, now) == energy_before
    else:
        assert storage.is_bot_message(1, expected_bot_id)
        assert storage.get_message_by_id(1, expected_bot_id) is not None
    assert storage.save_message(message(1, 106, "next real user message", now + 1))

    storage.close()


@pytest.mark.asyncio
async def test_engine_fallback_message_id_avoids_existing_bot_ids(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "engine-ids.db")
    storage.save_message(message(1, 105, "earlier user message", 90.0))
    storage.save_message(
        message(1, -1, "earlier bot message", 95.0), is_from_bot=True
    )
    engine = BotEngine(
        storage,
        PersonaRegistry(Path("personas")),
        FixtureLLMProvider(
            decisions=[GatekeeperDecision(action="reply", urge=9)],
            replies=["hello back"],
        ),
        ReturningSink(None),
        FakeClock(initial_time=100.0),
    )

    await engine.handle_message(message(1, 106, "hello?", 100.0))

    assert storage.is_bot_message(1, -2)
    assert storage.get_message_by_id(1, 106) is not None
    assert storage.count_messages(1) == 4
    storage.close()
