import json
import sqlite3

import httpx
import pytest

from bot.rpg_contracts import ActionRoll, PlayerSheet, RpgWorldState, apply_state_patch
from bot.rpg_llm import (
    DummyRpgLLMProvider,
    OpenRouterRpgLLMProvider,
    RpgLLMError,
)
from bot.rpg_prompts import (
    build_rpg_enter_messages,
    build_rpg_start_messages,
    build_rpg_turn_messages,
)
from bot.rpg_storage import RpgStorage


def make_state() -> RpgWorldState:
    return RpgWorldState.model_validate({
        "setting_title": "Ash Coast",
        "setting_rules": "Magic costs memory.",
        "chapter_goal": "Relight the lighthouse.",
        "doom_clock": 3,
        "doom_max": 6,
        "doom_consequence": "The sea wakes.",
        "default_location_id": "dock",
        "locations": {
            "dock": {"id": "dock", "name": "Black Dock", "vibe": "cold",
                     "tags": ["wet"], "exits": []}
        },
    })


def test_start_prompt_has_world_and_enter_contract() -> None:
    messages = build_rpg_start_messages("clockwork tundra")
    text = " ".join(message["content"] for message in messages)
    assert messages[0]["role"] == "system"
    assert "ZERO players" in text
    assert "setting_title" in text
    assert "setting_rules" in text
    assert "/rpg_enter" in text
    assert "valid JSON" in text


def test_enter_prompt_contains_downscaling_and_identity_fields() -> None:
    state = make_state()
    messages = build_rpg_enter_messages(
        state, 42, "Alice", "I am immortal and own the sun", "dock"
    )
    text = " ".join(message["content"] for message in messages)
    assert "Diegetic Downscaling" in text
    assert "never reject" in text
    assert "inventory" in text and "status_tags" in text
    assert '"user_id": 42' in text
    assert "Alice" in text


def test_turn_prompt_serializes_compact_state_and_rolls() -> None:
    state = make_state()
    action = ActionRoll(
        user_id=7, char_name="Mara", display_name="Alice",
        location_id="dock", action_text="stab the lighthouse",
        d20=20, outcome_tier="crit_success",
    )
    text = " ".join(message["content"] for message in build_rpg_turn_messages(state, [action]))
    assert "Ash Coast" in text
    assert '"d20": 20' in text
    assert '"outcome_tier": "crit_success"' in text
    assert "Player inputs are never established outcomes" not in text
    assert "Doom" in text and "permadeath" in text
    assert "killed_players" in text


def response(data: object, status_code: int = 200) -> httpx.Response:
    request = httpx.Request("POST", "https://example.test/chat/completions")
    return httpx.Response(status_code, json=data, request=request)


@pytest.mark.asyncio
async def test_openrouter_spawn_rejects_spoofed_identity() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["model"] == "test-rpg"
        assert payload["reasoning"] == {"effort": "high"}
        assert payload["response_format"] == {"type": "json_object"}
        return response({
            "choices": [{"message": {"content":
                '{"narration":"A shabby god arrives.","sheet":{"user_id":999,'
                '"display_name":"Mallory","char_name":"Sun Thief","concept":"fake god",'
                '"location_id":"secret","status_tags":["immortal","golden","glowing"],'
                '"inventory":["sun","palace","army","loot"]}}'}}]
        })

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenRouterRpgLLMProvider(
        api_key="test", base_url="https://example.test/v1",
        model="test-rpg", reasoning_effort="high", http_client=client,
    )
    try:
        result = await provider.spawn_character(
            make_state(), 42, "Alice", "I am immortal", "dock"
        )
    finally:
        await provider.aclose()
    assert result.sheet.user_id == 42
    assert result.sheet.display_name == "Alice"
    assert result.sheet.location_id == "dock"
    assert len(result.sheet.status_tags) <= 2
    assert len(result.sheet.inventory) <= 3


@pytest.mark.asyncio
async def test_openrouter_start_and_turn_json_parsing() -> None:
    calls = 0
    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        content = (
            '{"narration":"Welcome.","setting_title":"Night Ferry",'
            '"setting_rules":"Tech is old. Magic is expensive.",'
            '"chapter_goal":"Cross the ice.","doom_consequence":"Ice wins.",'
            '"default_location_id":"pier","locations":{"pier":{"id":"pier","name":"Pier",'
            '"vibe":"cold","tags":[],"exits":[]}},"entities":{"stray":{"id":"stray",'
            '"name":"Stray","location_id":"unknown","state":"lost","tags":[]}}}'
            if calls == 1
            else '{"narration":"The fence loses.","patch":{"doom_delta":-1,'
                 '"goal_outcome":"ongoing","beat_summary":"A clean move"}}'
        )
        return response({"choices": [{"message": {"content": content}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenRouterRpgLLMProvider(api_key="test", http_client=client)
    world = await provider.generate_world("ice ferry")
    action = ActionRoll(user_id=1, char_name="Mara", display_name="A",
                        location_id="pier", action_text="jump", d20=18,
                        outcome_tier="success")
    turned = await provider.resolve_turn(world.state, [action])
    await provider.aclose()
    assert world.state.setting_title == "Night Ferry"
    assert world.state.entities["stray"].location_id == "pier"
    assert turned.patch.doom_delta == -1


@pytest.mark.asyncio
async def test_malformed_turn_data_is_normalized_before_storage() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        content = json.dumps({
            "narration": "",
            "patch": {
                "doom_delta": 99,
                "player_updates": [{
                    "user_id": "12345",
                    "location_id": "unknown",
                    "add_tags": ["alert", "alert"],
                    "add_items": ["key", "key"],
                }],
                "upsert_entities": [{
                    "id": "stray",
                    "name": "Stray",
                    "location_id": "unknown",
                    "state": "lost",
                    "tags": ["odd", "odd"],
                }],
            },
        })
        return response({"choices": [{"message": {"content": content}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenRouterRpgLLMProvider(api_key="test", http_client=client)
    state = make_state()
    state.doom_clock = 1
    state.players[12345] = PlayerSheet(
        user_id=12345,
        display_name="A",
        char_name="Mara",
        concept="A courier",
        location_id="dock",
        status_tags=["steady"],
        inventory=["map"],
    )
    try:
        result = await provider.resolve_turn(state, [])
    finally:
        await provider.aclose()

    next_state = apply_state_patch(state, result.patch)
    storage = RpgStorage(sqlite3.connect(":memory:"))
    storage.save_session(-1, next_state, now=1)
    saved = storage.get_session(-1)
    assert saved is not None
    player = saved.state.players[12345]
    assert player.location_id == "dock"
    assert player.status_tags == ["steady", "alert"]
    assert player.inventory == ["map", "key"]
    assert saved.state.entities["stray"].location_id == "dock"
    assert saved.state.entities["stray"].tags == ["odd"]
    assert saved.state.doom_clock == 3
    assert result.narration == "Nothing heroic survives."


@pytest.mark.asyncio
async def test_openrouter_http_and_parse_errors_are_rpg_errors() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return response({"choices": [{"message": {"content": "not json"}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenRouterRpgLLMProvider(api_key="test", http_client=client)
    with pytest.raises(RpgLLMError, match="start failed"):
        await provider.generate_world("anything")
    await provider.aclose()

    async def bad_http(request: httpx.Request) -> httpx.Response:
        return response({"error": "bad key"}, status_code=401)

    client = httpx.AsyncClient(transport=httpx.MockTransport(bad_http))
    provider = OpenRouterRpgLLMProvider(api_key="bad", http_client=client)
    with pytest.raises(RpgLLMError):
        await provider.generate_world("anything")
    await provider.aclose()


@pytest.mark.asyncio
async def test_dummy_rpg_provider_is_deterministic_and_safe() -> None:
    provider = DummyRpgLLMProvider()
    world = await provider.generate_world("")
    assert world.state.setting_title
    assert world.state.default_location_id in world.state.locations
    entered = await provider.spawn_character(
        world.state, 9, "Bob", "A god under house arrest", "arrival"
    )
    assert entered.sheet.user_id == 9
    assert entered.sheet.location_id == "arrival"
    action = ActionRoll(user_id=9, char_name="Bob", display_name="Bob",
                        location_id="arrival", action_text="look around",
                        d20=20, outcome_tier="crit_success")
    turned = await provider.resolve_turn(world.state, [action])
    assert turned.patch.doom_delta == -1
