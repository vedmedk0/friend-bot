import sqlite3

from bot.rpg_contracts import (
    DeadCharacter,
    LocationNode,
    PlayerSheet,
    RpgWorldState,
    SceneEntity,
)
from bot.rpg_storage import (
    RpgStorage,
    format_rpg_lore,
    format_rpg_status,
    format_turn_footer,
)


def make_state(**overrides: object) -> RpgWorldState:
    values = {
        "setting_title": "Ash Coast",
        "setting_rules": "Magic costs memory",
        "chapter_goal": "Reach the lighthouse",
        "doom_clock": 3,
        "doom_max": 6,
        "doom_consequence": "The sea rises",
        "default_location_id": "dock",
        "chapter": 2,
        "turn_number": 4,
        "heat": 7,
    }
    values.update(overrides)
    return RpgWorldState.model_validate(values)


def test_rpg_session_crud() -> None:
    conn = sqlite3.connect(":memory:")
    storage = RpgStorage(conn)
    state = make_state()

    assert storage.get_session(-100) is None
    storage.save_session(-100, state, now=100.0, created_by=42)
    saved = storage.get_session(-100)
    assert saved is not None
    assert saved.chat_id == -100
    assert saved.state == state
    assert saved.is_active is True
    assert saved.created_by == 42
    assert saved.created_at == 100.0
    assert saved.updated_at == 100.0

    assert storage.end_session(-100, now=150.0) is True
    ended = storage.get_session(-100)
    assert ended is not None
    assert ended.is_active is False
    assert ended.updated_at == 150.0
    assert storage.end_session(-999, now=151.0) is False
    conn.close()


def test_update_preserves_creation_fields() -> None:
    conn = sqlite3.connect(":memory:")
    storage = RpgStorage(conn)
    state = make_state(turn_number=1)
    storage.save_session(7, state, now=10.0, created_by=55)

    updated = make_state(turn_number=2)
    storage.save_session(7, updated, now=20.0, created_by=999)
    saved = storage.get_session(7)
    assert saved is not None
    assert saved.created_at == 10.0
    assert saved.created_by == 55
    assert saved.updated_at == 20.0
    assert saved.state.turn_number == 2
    conn.close()


def test_reset_replaces_creation_fields() -> None:
    conn = sqlite3.connect(":memory:")
    storage = RpgStorage(conn)
    storage.save_session(8, make_state(), now=10.0, created_by=55)
    storage.save_session(
        8,
        make_state(turn_number=9),
        now=30.0,
        created_by=66,
        is_active=True,
        reset=True,
    )
    saved = storage.get_session(8)
    assert saved is not None
    assert saved.created_at == 30.0
    assert saved.created_by == 66
    assert saved.updated_at == 30.0
    conn.close()


def test_empty_status_and_turn_footer() -> None:
    state = make_state(locations={
        "dock": LocationNode(
            id="dock",
            name="Dock",
            vibe="wet",
            tags=["fog"],
            exits=[],
        )
    })
    text = format_rpg_status(state)
    assert "Ash Coast" in text
    assert "Chapter 2 • Turn 4" in text
    assert "[■■■□□□] 3/6 -> The sea rises" in text
    assert "Heat: 7/10" in text
    assert "No survivors in the world yet — join with /rpg_enter <character>" in text
    assert "Pending actions: 0" in text
    assert len(text) < 3500
    assert format_turn_footer(state) == (
        "📖 Ch.2 | ⏳ Doom 3/6 | 🔥 Heat 7/10 | 🧍 0 alive"
    )


def test_populated_status_multi_location_timer_and_lore() -> None:
    state = make_state(
        locations={
            "dock": LocationNode(
                id="dock", name="Black Dock", vibe="cold",
                tags=["tide"], exits=["market"],
            ),
            "market": LocationNode(
                id="market", name="Hollow Market", vibe="crowded",
                tags=[], exits=["dock"],
            ),
        },
        players={
            1: PlayerSheet(
                user_id=1,
                display_name="Alice",
                char_name="Mara",
                concept="A tide reader",
                location_id="dock",
                username="alice_123",
                condition="battered",
                status_tags=["soaked"],
                inventory=["map", "knife"],
            ),
            2: PlayerSheet(
                user_id=2,
                display_name="Bob",
                char_name="Jax",
                concept="A former guard",
                location_id="market",
                inventory=[],
            ),
        },
        entities={
            "seer": SceneEntity(
                id="seer",
                name="The Tide Seer",
                location_id="dock",
                state="watching",
                tags=["oracle"],
            )
        },
        world_facts=["The lighthouse is dark", "Salt remembers names"],
        recent_beats=["Mara reached the pier", "A bell rang twice"],
        graveyard=[
            DeadCharacter(
                user_id=99,
                display_name="Nia",
                char_name="Cinder",
                chapter_died=1,
                epitaph="Lost to the undertow",
                username="nia_123",
            )
        ],
    )

    status = format_rpg_status(
        state,
        pending_user_ids={1},
        seconds_remaining=12.9,
    )
    assert "Black Dock [tide]" in status
    assert "Hollow Market (market)" in status
    assert "Mara (@alice_123) [battered, soaked] | Bag: map, knife [queued]" in status
    assert "Jax (Bob) [fine] | Bag: empty" in status
    assert "The Tide Seer [oracle] — watching" in status
    assert "Pending actions: 1 • Resolving in 13s" in status
    assert len(status) < 3500

    lore = format_rpg_lore(state)
    assert "Ash Coast" in lore
    assert "Magic costs memory" in lore
    assert "1. The lighthouse is dark" in lore
    assert "• Mara reached the pier" in lore
    assert "Cinder (@nia_123) — Ch.1: Lost to the undertow" in lore
    assert len(lore) < 3500
