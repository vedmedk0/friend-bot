import asyncio
import sqlite3
from dataclasses import dataclass

import pytest

from bot.clock import FakeClock
from bot.rpg_contracts import (
    RpgEnterResult,
    RpgStartResult,
    RpgStatePatch,
    RpgTurnResult,
    RpgWorldState,
)
from bot.rpg_engine import RpgEngine, RpgEngineConfig
from bot.rpg_llm import RpgLLMError
from bot.rpg_messages import split_telegram_text
from bot.rpg_storage import RpgStorage


class FakeSink:
    def __init__(self) -> None:
        self.texts: list[tuple[int, str]] = []
        self.reactions: list[tuple[int, int, str]] = []
        self.typing: list[int] = []
        self.reaction_error: Exception | None = None

    async def send_typing(self, chat_id: int) -> None:
        self.typing.append(chat_id)

    async def send_text(
        self, chat_id: int, text: str, reply_to_message_id: int | None = None, *,
        parse_mode: str | None = None, reply_markup=None,
    ) -> int:
        self.texts.append((chat_id, text))
        return len(self.texts)

    async def send_photo(self, chat_id: int, photo_url: str, **kwargs) -> None:
        _ = (chat_id, photo_url, kwargs)

    async def send_chat_action(self, chat_id: int, action: str = "upload_photo") -> None:
        _ = (chat_id, action)

    async def send_reaction(self, chat_id: int, message_id: int, emoji: str) -> None:
        self.reactions.append((chat_id, message_id, emoji))
        if self.reaction_error is not None:
            raise self.reaction_error


class ScriptedProvider:
    def __init__(self, patch: RpgStatePatch | None = None) -> None:
        self.patch = patch or RpgStatePatch()
        self.calls = 0

    async def generate_world(self, setting_hint: str) -> RpgStartResult:
        self.calls += 1
        state = RpgWorldState.model_validate({
            "setting_title": "Test World",
            "setting_rules": "Survival is mandatory.",
            "chapter_goal": "Find the gate.",
            "doom_consequence": "The lights go out.",
            "default_location_id": "dock",
            "locations": {"dock": {"id": "dock", "name": "Dock", "vibe": "cold",
                                   "tags": [], "exits": []}},
        })
        return RpgStartResult(narration="The dock waits.", state=state)

    async def spawn_character(self, state: RpgWorldState, user_id: int,
                              display_name: str, raw_description: str,
                              target_location_id: str) -> RpgEnterResult:
        self.calls += 1
        from bot.rpg_contracts import PlayerSheet
        sheet = PlayerSheet(
            user_id=user_id, display_name=display_name, char_name=f"Hero {user_id}",
            concept=raw_description[:120], location_id=target_location_id,
            inventory=["coin"],
        )
        return RpgEnterResult(narration=f"{display_name} arrives.", sheet=sheet)

    async def resolve_turn(self, state: RpgWorldState, actions: list) -> RpgTurnResult:
        self.calls += 1
        return RpgTurnResult(narration="The turn resolves.", patch=self.patch)


@dataclass
class Harness:
    storage: RpgStorage
    provider: ScriptedProvider
    sink: FakeSink
    clock: FakeClock
    engine: RpgEngine

def make_engine(
    *, admins: frozenset[int] = frozenset(), config: RpgEngineConfig | None = None,
    patch: RpgStatePatch | None = None,
) -> Harness:
    storage = RpgStorage(sqlite3.connect(":memory:"))
    provider = ScriptedProvider(patch)
    sink, clock = FakeSink(), FakeClock()
    engine = RpgEngine(storage, provider, sink, clock, admin_user_ids=admins,
                       config=config, rng=__import__("random").Random(4))
    return Harness(storage, provider, sink, clock, engine)


async def settle() -> None:
    await asyncio.sleep(0)
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_start_permission_and_zero_players() -> None:
    h = make_engine(admins=frozenset({1}))
    await h.engine.start_game(-10, 1, "harbor")
    assert h.storage.get_session(-10).state.players == {}
    rejected = await h.engine.start_game(-10, 2, "new world")
    assert "only admins" in rejected.lower()
    h.clock.advance(12 * 3600)
    allowed = await h.engine.start_game(-10, 2, "new world")
    assert "The dock waits" in allowed
    assert h.provider.calls == 2
    await h.engine.aclose()


@pytest.mark.asyncio
async def test_late_enter_does_not_cancel_action_window() -> None:
    h = make_engine()
    await h.engine.start_game(-11, 1, "gate")
    await h.engine.enter_game(-11, 1, "A", "a careful scout")
    assert await h.engine.submit_action(-11, 101, 1, "look around")
    timer = h.engine._timers[-11]
    await h.engine.enter_game(-11, 2, "B", "a loud guard")
    assert h.engine._timers[-11] is timer
    await h.engine.submit_action(-11, 102, 2, "watch the gate")
    assert h.engine.pending_actions == {}
    await h.engine.aclose()


@pytest.mark.asyncio
async def test_timer_batches_three_and_overwrites_duplicate() -> None:
    h = make_engine(config=RpgEngineConfig(action_window_seconds=60))
    await h.engine.start_game(-12, 1, "dock")
    for uid, name in ((1, "A"), (2, "B"), (3, "C")):
        await h.engine.enter_game(-12, uid, name, "survivor")
    assert await h.engine.submit_action(-12, 201, 1, "old action")
    assert await h.engine.submit_action(-12, 202, 1, "new action")
    await h.engine.submit_action(-12, 203, 2, "hold")
    assert h.engine.pending_actions[1].action_text == "new action"
    assert h.sink.reactions[-1] == (-12, 203, "🎲")
    h.clock.advance(60)
    await settle()
    state = h.storage.get_session(-12).state
    assert state.turn_number == 1
    assert h.engine.pending_actions == {}
    assert h.engine.window_due_at is None
    await h.engine.aclose()


@pytest.mark.asyncio
async def test_early_flush_when_all_two_players_submit() -> None:
    h = make_engine()
    await h.engine.start_game(-13, 1, "town")
    await h.engine.enter_game(-13, 1, "A", "scout")
    await h.engine.enter_game(-13, 2, "B", "guard")
    await h.engine.submit_action(-13, 301, 1, "search")
    assert h.engine.pending_actions
    await h.engine.submit_action(-13, 302, 2, "guard")
    assert h.engine.pending_actions == {}
    assert h.storage.get_session(-13).state.turn_number == 1
    await h.engine.aclose()


@pytest.mark.asyncio
async def test_permadeath_corpse_block_and_reentry() -> None:
    patch = RpgStatePatch(killed_players=[{"user_id": 1, "epitaph": "Folded by fate"}])
    h = make_engine(patch=patch)
    await h.engine.start_game(-14, 1, "ruins")
    await h.engine.enter_game(-14, 1, "A", "rogue")
    await h.engine.submit_action(-14, 401, 1, "take a fatal risk")
    await h.engine.flush_turn(-14)
    state = h.storage.get_session(-14).state
    assert 1 not in state.players
    assert state.graveyard[0].epitaph == "Folded by fate"
    assert "coin" in state.entities["corpse_1"].state
    blocked = h.sink.texts[-1][1]
    await h.engine.submit_action(-14, 402, 1, "I am still here")
    assert "☠️ Hero 1 is dead (Folded by fate)" in h.sink.texts[-1][1]
    await h.engine.enter_game(-14, 1, "A", "new penniless survivor")
    assert 1 in h.storage.get_session(-14).state.players
    assert "still queued" not in blocked
    await h.engine.aclose()


@pytest.mark.asyncio
async def test_llm_error_preserves_actions_and_observers_are_zero_llm() -> None:
    h = make_engine()
    await h.engine.start_game(-15, 1, "museum")
    await h.engine.enter_game(-15, 1, "A", "curator")
    before = h.provider.calls
    status = h.engine.get_status_message(-15)
    lore = h.engine.get_lore_message(-15)
    assert "Test World" in status and "Test World" in lore
    assert h.provider.calls == before

    async def fail(state, actions):
        raise RpgLLMError("scripted failure")
    h.provider.resolve_turn = fail
    await h.engine.submit_action(-15, 501, 1, "open the exhibit")
    await h.engine.flush_turn(-15)
    assert h.engine.pending_actions[1].action_text == "open the exhibit"
    assert h.engine.window_due_at is None
    assert "still queued" in h.sink.texts[-1][1]
    await h.engine.aclose()


@pytest.mark.asyncio
async def test_reaction_failure_does_not_drop_action(caplog: pytest.LogCaptureFixture) -> None:
    h = make_engine()
    await h.engine.start_game(-16, 1, "museum")
    await h.engine.enter_game(-16, 1, "A", "curator")
    h.sink.reaction_error = RuntimeError("reactions are restricted")

    assert await h.engine.submit_action(-16, 601, 1, "open the exhibit")

    assert h.engine.pending_actions[1].action_text == "open the exhibit"
    assert "Failed to react to RPG action" in caplog.text
    await h.engine.aclose()


@pytest.mark.asyncio
async def test_rpg_messages_respect_telegram_limit() -> None:
    emoji_chunks = split_telegram_text("🎲" * 4097)
    assert "".join(emoji_chunks) == "🎲" * 4097
    assert all(len(chunk.encode("utf-16-le")) // 2 <= 4096 for chunk in emoji_chunks)

    h = make_engine()
    original_generate = h.provider.generate_world

    async def long_world(setting_hint):
        result = await original_generate(setting_hint)
        return result.model_copy(update={"narration": "s" * 9000})

    h.provider.generate_world = long_world
    await h.engine.start_game(-17, 1, "station")
    start_chunks = [text for chat_id, text in h.sink.texts if chat_id == -17]
    assert all(len(chunk) <= 4096 for chunk in start_chunks)
    assert "".join(start_chunks).startswith("s" * 9000)

    original_spawn = h.provider.spawn_character

    async def long_spawn(state, user_id, display_name, raw_description, target_location_id):
        result = await original_spawn(
            state, user_id, display_name, raw_description, target_location_id
        )
        return result.model_copy(update={"narration": "e" * 9000})

    h.provider.spawn_character = long_spawn
    await h.engine.enter_game(-17, 1, "A", "courier")
    enter_chunks = [text for chat_id, text in h.sink.texts if chat_id == -17][len(start_chunks):]
    assert enter_chunks
    assert all(len(chunk) <= 4096 for chunk in enter_chunks)
    assert "".join(enter_chunks).startswith("e" * 9000)

    async def long_turn(state, actions):
        return RpgTurnResult(narration="t" * 9000, patch=RpgStatePatch())

    h.provider.resolve_turn = long_turn
    await h.engine.submit_action(-17, 701, 1, "check the platform")
    await h.engine.flush_turn(-17)
    turn_chunks = [text for chat_id, text in h.sink.texts if chat_id == -17][
        len(start_chunks) + len(enter_chunks):
    ]
    assert turn_chunks
    assert all(len(chunk) <= 4096 for chunk in turn_chunks)
    assert "".join(turn_chunks).startswith("t" * 9000)

    state = h.storage.get_session(-17).state
    state.setting_title = "x" * 5000
    state.setting_rules = "y" * 5000
    h.storage.save_session(-17, state, now=h.clock.now())
    assert len(h.engine.get_status_message(-17)) <= 4096
    assert len(h.engine.get_lore_message(-17)) <= 4096
    await h.engine.aclose()
