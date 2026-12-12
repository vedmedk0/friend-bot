from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

Condition = Literal["fine", "battered", "critical"]
def _dedupe(values: list[str], limit: int) -> list[str]: return list(dict.fromkeys(values))[-limit:]

class PlayerSheet(BaseModel):
    user_id: int
    display_name: str
    char_name: str
    concept: str = Field(max_length=120)
    location_id: str
    username: str = ""
    condition: Condition = "fine"
    status_tags: list[str] = Field(default_factory=list)
    inventory: list[str] = Field(default_factory=list)
    @field_validator("status_tags", "inventory")
    @classmethod
    def _bound_lists(cls, values: list[str], info) -> list[str]:
        return _dedupe(values, 4 if info.field_name == "status_tags" else 5)
class DeadCharacter(BaseModel):
    user_id: int
    display_name: str
    char_name: str
    chapter_died: int
    epitaph: str
    username: str = ""
class LocationNode(BaseModel):
    id: str
    name: str
    vibe: str
    tags: list[str] = Field(default_factory=list)
    exits: list[str] = Field(default_factory=list)
    @field_validator("tags")
    @classmethod
    def _bound_tags(cls, values: list[str]) -> list[str]: return _dedupe(values, 4)
class SceneEntity(BaseModel):
    id: str
    name: str
    location_id: str
    state: str
    tags: list[str] = Field(default_factory=list)
    @field_validator("tags")
    @classmethod
    def _bound_tags(cls, values: list[str]) -> list[str]: return _dedupe(values, 4)
class RpgWorldState(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chapter: int = 1
    turn_number: int = 0
    setting_title: str
    setting_rules: str
    chapter_goal: str
    doom_clock: int = 0
    doom_max: int = 6
    doom_consequence: str
    heat: int = 0
    world_facts: list[str] = Field(default_factory=list)
    locations: dict[str, LocationNode] = Field(default_factory=dict)
    default_location_id: str
    entities: dict[str, SceneEntity] = Field(default_factory=dict)
    players: dict[int, PlayerSheet] = Field(default_factory=dict)
    graveyard: list[DeadCharacter] = Field(default_factory=list)
    recent_beats: list[str] = Field(default_factory=list)
    @field_validator("heat", mode="before")
    @classmethod
    def _clamp_heat(cls, value: object) -> int:
        try: return max(0, min(10, int(value)))
        except (TypeError, ValueError): return 0
    @field_validator("world_facts", "graveyard", "recent_beats")
    @classmethod
    def _cap_lists(cls, values: list, info) -> list:
        return values[-({"world_facts": 10, "graveyard": 15, "recent_beats": 3}[info.field_name]):]
    @field_validator("locations", "entities")
    @classmethod
    def _cap_dicts(cls, values: dict, info) -> dict:
        limit = 6 if info.field_name == "locations" else 10
        return dict(list(values.items())[-limit:])
class PlayerPatch(BaseModel):
    user_id: int
    location_id: str | None = None
    condition: Condition | None = None
    add_tags: list[str] = Field(default_factory=list)
    remove_tags: list[str] = Field(default_factory=list)
    add_items: list[str] = Field(default_factory=list)
    remove_items: list[str] = Field(default_factory=list)
class PlayerDeath(BaseModel):
    user_id: int
    epitaph: str
class RpgStatePatch(BaseModel):
    beat_summary: str = ""
    doom_delta: int = 1
    heat_delta: int = 0
    goal_outcome: Literal["ongoing", "succeeded", "failed"] = "ongoing"
    new_world_fact: str | None = None
    next_chapter_goal: str | None = None
    next_doom_consequence: str | None = None
    upsert_locations: list[LocationNode] = Field(default_factory=list)
    remove_location_ids: list[str] = Field(default_factory=list)
    upsert_entities: list[SceneEntity] = Field(default_factory=list)
    remove_entity_ids: list[str] = Field(default_factory=list)
    player_updates: list[PlayerPatch] = Field(default_factory=list)
    killed_players: list[PlayerDeath] = Field(default_factory=list)
    @field_validator("doom_delta", "heat_delta", mode="before")
    @classmethod
    def _clamp_deltas(cls, value: object, info) -> int:
        low, high, default = (-1, 2, 1) if info.field_name == "doom_delta" else (-3, 3, 0)
        try: return max(low, min(high, int(value)))
        except (TypeError, ValueError): return default
class RpgStartResult(BaseModel):
    narration: str
    state: RpgWorldState
class RpgEnterResult(BaseModel):
    narration: str
    sheet: PlayerSheet
class RpgTurnResult(BaseModel):
    narration: str
    patch: RpgStatePatch
class ActionRoll(BaseModel):
    user_id: int
    char_name: str
    display_name: str
    location_id: str
    action_text: str
    d20: int
    outcome_tier: Literal["crit_fail", "fail", "partial", "success", "crit_success"]
@runtime_checkable
class RpgLLMProvider(Protocol):
    async def generate_world(self, setting_hint: str) -> RpgStartResult: ...
    async def spawn_character(self, state: RpgWorldState, user_id: int, display_name: str,
                              raw_description: str, target_location_id: str) -> RpgEnterResult: ...
    async def resolve_turn(self, state: RpgWorldState, actions: list[ActionRoll]) -> RpgTurnResult: ...
def classify_d20(roll: int) -> Literal["crit_fail", "fail", "partial", "success", "crit_success"]:
    return "crit_fail" if roll <= 1 else "fail" if roll <= 7 else "partial" if roll <= 14 else "success" if roll <= 19 else "crit_success"
def choose_spawn_location(state: RpgWorldState) -> str:
    counts = {key: sum(player.location_id == key for player in state.players.values())
              for key in state.locations}
    if counts:
        largest = max(counts.values())
        if largest: return next(key for key, count in counts.items() if count == largest)
    if state.default_location_id in state.locations: return state.default_location_id
    return next(iter(state.locations), "")
def _evict_entity(entities: dict[str, SceneEntity]) -> None:
    key = next((key for key, entity in entities.items() if "corpse" not in entity.tags),
               None)
    if key is not None: del entities[key]
def apply_state_patch(state: RpgWorldState, patch: RpgStatePatch) -> RpgWorldState:
    result = state.model_copy(deep=True); result.turn_number += 1
    occupied = {player.location_id for player in result.players.values()}
    for node in patch.upsert_locations: result.locations[node.id] = node.model_copy(deep=True)
    for key in patch.remove_location_ids:
        if key not in occupied: result.locations.pop(key, None)
    while len(result.locations) > 6:
        candidates = [key for key in result.locations if key != result.default_location_id and key not in occupied]
        if not candidates: break
        del result.locations[candidates[0]]
    valid = set(result.locations)
    for node in result.locations.values(): node.exits = [exit_id for exit_id in node.exits if exit_id in valid]
    for entity_id in patch.remove_entity_ids: result.entities.pop(entity_id, None)
    for entity in patch.upsert_entities:
        if entity.location_id not in valid: entity = entity.model_copy(update={"location_id": result.default_location_id})
        result.entities[entity.id] = entity.model_copy(deep=True)
        if len(result.entities) > 10: _evict_entity(result.entities)
    for update in patch.player_updates:
        player = result.players.get(update.user_id)
        if player is None: continue
        if update.location_id in valid: player.location_id = update.location_id
        if update.condition is not None: player.condition = update.condition
        tags = [tag for tag in player.status_tags if tag not in update.remove_tags] + update.add_tags
        items = [item for item in player.inventory if item not in update.remove_items] + update.add_items
        player.status_tags = _dedupe(tags, 4)
        player.inventory = _dedupe(items, 5)
    for death in patch.killed_players:
        player = result.players.pop(death.user_id, None)
        if player is None: continue
        dead = DeadCharacter(user_id=player.user_id, display_name=player.display_name, char_name=player.char_name,
                             chapter_died=result.chapter, epitaph=death.epitaph,
                             username=player.username)
        result.graveyard = (result.graveyard + [dead])[-15:]
        if player.inventory:
            corpse_id = f"corpse_{player.user_id}"
            loot = ", ".join(player.inventory)
            corpse = SceneEntity(id=corpse_id, name=f"Corpse of {player.char_name}", location_id=player.location_id,
                                 state=f"Dropped loot: {loot}", tags=["corpse", "loot"])
            if len(result.entities) >= 10: _evict_entity(result.entities)
            if len(result.entities) < 10: result.entities[corpse_id] = corpse
    result.heat = max(0, min(10, result.heat + patch.heat_delta))
    if patch.beat_summary.strip(): result.recent_beats = (result.recent_beats + [patch.beat_summary.strip()])[-3:]
    if patch.new_world_fact: result.world_facts = (result.world_facts + [patch.new_world_fact])[-10:]
    result.doom_clock = max(0, result.doom_clock + patch.doom_delta)
    rollover = patch.goal_outcome != "ongoing" or result.doom_clock >= result.doom_max
    if rollover:
        old = result.chapter
        result.chapter += 1
        if not patch.new_world_fact:
            fact = f"Chapter {old} doom detonated" if patch.goal_outcome == "ongoing" else f"Chapter {old} outcome: {patch.goal_outcome}"
            result.world_facts = (result.world_facts + [fact])[-10:]
        result.doom_clock = 0
        result.chapter_goal = patch.next_chapter_goal or f"Survive the fallout of: {state.doom_consequence}"
        result.doom_consequence = patch.next_doom_consequence or "Total collapse of local order"
    return result
