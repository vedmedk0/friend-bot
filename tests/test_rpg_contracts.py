import pytest
from pydantic import ValidationError

from bot.rpg_contracts import (
    LocationNode,
    PlayerPatch,
    PlayerSheet,
    RpgStatePatch,
    RpgWorldState,
    SceneEntity,
    apply_state_patch,
    choose_spawn_location,
    classify_d20,
)


def make_state(**overrides: object) -> RpgWorldState:
    values = {
        "setting_title": "Ash Coast",
        "setting_rules": "Magic costs memory",
        "chapter_goal": "Reach the lighthouse",
        "doom_consequence": "The sea rises",
        "default_location_id": "dock",
    }
    values.update(overrides)
    return RpgWorldState.model_validate(values)


def make_location(location_id: str) -> LocationNode:
    return LocationNode(id=location_id, name=location_id.title(), vibe="grim", tags=[], exits=["dock"])


def make_player(user_id: int, location_id: str = "dock") -> PlayerSheet:
    return PlayerSheet(
        user_id=user_id,
        display_name=f"User {user_id}",
        char_name=f"Hero {user_id}",
        concept="A scarred wanderer",
        location_id=location_id,
    )


def test_d20_classification_boundaries() -> None:
    assert [classify_d20(roll) for roll in (1, 2, 7, 8, 14, 15, 19, 20)] == [
        "crit_fail", "fail", "fail", "partial", "partial", "success", "success", "crit_success"
    ]


def test_sheet_caps_and_concept_limit() -> None:
    sheet = PlayerSheet(
        user_id=1, display_name="D", char_name="C", concept="x" * 120, location_id="dock",
        status_tags=["a", "a", "b", "c", "d"], inventory=["1", "1", "2", "3", "4", "5"],
    )
    assert sheet.status_tags == ["a", "b", "c", "d"]
    assert sheet.inventory == ["1", "2", "3", "4", "5"]
    with pytest.raises(ValidationError):
        PlayerSheet(user_id=1, display_name="D", char_name="C", concept="x" * 121, location_id="dock")


def test_world_caps_are_applied_on_model_validation() -> None:
    locations = {str(i): make_location(str(i)) for i in range(8)}
    entities = {str(i): SceneEntity(id=str(i), name=str(i), location_id="dock", state="idle", tags=[]) for i in range(12)}
    state = make_state(
        world_facts=[str(i) for i in range(12)],
        locations=locations,
        entities=entities,
        recent_beats=[str(i) for i in range(5)],
    )
    assert len(state.world_facts) == 10
    assert len(state.locations) == 6
    assert len(state.entities) == 10
    assert len(state.recent_beats) == 3


def test_choose_spawn_location_by_population_then_default() -> None:
    state = make_state(
        locations={"dock": make_location("dock"), "market": make_location("market")},
        players={1: make_player(1, "market"), 2: make_player(2, "market"), 3: make_player(3, "dock")},
    )
    assert choose_spawn_location(state) == "market"
    empty = make_state(locations={"dock": make_location("dock"), "market": make_location("market")})
    assert choose_spawn_location(empty) == "dock"


def test_location_eviction_keeps_occupied_and_prunes_exits() -> None:
    locations = {f"l{i}": make_location(f"l{i}") for i in range(6)}
    state = make_state(locations=locations, players={1: make_player(1, "l1")}, default_location_id="l0")
    locations["l0"].exits = ["l1", "gone"]
    patch = RpgStatePatch(upsert_locations=[make_location("new")])
    result = apply_state_patch(state, patch)
    assert len(result.locations) == 6
    assert "l1" in result.locations
    assert "l0" in result.locations
    assert "l2" not in result.locations
    assert result.locations["l0"].exits == ["l1"]


def test_player_updates_move_deduplicate_and_bound() -> None:
    state = make_state(locations={"dock": make_location("dock"), "market": make_location("market")},
                       players={1: make_player(1)})
    player = state.players[1]
    player.status_tags = ["old", "x", "y"]
    player.inventory = ["map", "rope"]
    patch = RpgStatePatch(player_updates=[PlayerPatch(
        user_id=1, location_id="market", add_tags=["a", "a", "b", "c"], remove_tags=["old"],
        add_items=["coin", "coin", "key"], remove_items=["map"],
    )])
    result = apply_state_patch(state, patch)
    assert result.players[1].location_id == "market"
    assert result.players[1].status_tags == ["y", "a", "b", "c"]
    assert result.players[1].inventory == ["rope", "coin", "key"]


def test_permadeath_creates_loot_corpse_and_updates_graveyard() -> None:
    state = make_state(locations={"dock": make_location("dock")}, players={1: make_player(1)})
    state.players[1].inventory = ["coin", "knife"]
    state.players[1].username = "user_123"
    patch = RpgStatePatch(killed_players=[{"user_id": 1, "epitaph": "Gone below"}])
    result = apply_state_patch(state, patch)
    assert 1 not in result.players
    assert len(result.graveyard) == 1
    assert result.graveyard[0].username == "user_123"
    corpse = result.entities["corpse_1"]
    assert "coin" in corpse.state and "knife" in corpse.state
    assert "corpse" in corpse.tags


def test_corpse_respects_entity_cap_by_evicting_oldest_non_corpse() -> None:
    entities = {
        str(i): SceneEntity(id=str(i), name=f"E{i}", location_id="dock", state="idle", tags=[])
        for i in range(10)
    }
    state = make_state(locations={"dock": make_location("dock")}, entities=entities,
                       players={1: make_player(1)})
    state.players[1].inventory = ["coin"]
    result = apply_state_patch(state, RpgStatePatch(killed_players=[{"user_id": 1, "epitaph": "Dead"}]))
    assert len(result.entities) == 10
    assert "0" not in result.entities
    assert "corpse_1" in result.entities


def test_doom_clock_six_rolls_chapter_and_fact() -> None:
    state = make_state(doom_clock=5)
    result = apply_state_patch(state, RpgStatePatch(doom_delta=1))
    assert result.chapter == 2
    assert result.doom_clock == 0
    assert result.chapter_goal == "Survive the fallout of: The sea rises"
    assert result.doom_consequence == "Total collapse of local order"
    assert any("doom detonated" in fact for fact in result.world_facts)


def test_goal_success_rollover_uses_next_text() -> None:
    state = make_state()
    result = apply_state_patch(state, RpgStatePatch(
        goal_outcome="succeeded", beat_summary="Victory!", heat_delta=4,
        new_world_fact="The lighthouse is lit", next_chapter_goal="Cross the bridge",
        next_doom_consequence="Frost closes the pass",
    ))
    assert result.chapter == 2
    assert result.heat == 3
    assert result.recent_beats == ["Victory!"]
    assert result.world_facts[-1] == "The lighthouse is lit"
    assert result.chapter_goal == "Cross the bridge"
    assert result.doom_consequence == "Frost closes the pass"
