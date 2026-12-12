import json

from bot.rpg_contracts import ActionRoll, RpgWorldState


def build_rpg_start_messages(
    setting_hint: str,
    default_language_hint: str = (
        "Match the language of setting_hint; if empty, default to Russian/English "
        "matching typical group slang"
    ),
) -> list[dict[str, str]]:
    system = (
        "You are a gritty, dryly sarcastic tabletop RPG Dungeon Master. "
        "Output only one valid JSON object, with no markdown fences. "
        "Create connected, playable content with exactly or at most 2-3 locations "
        "and 2-3 entities. Keep the result compact."
    )
    user = (
        "Generate a new RPG world. User theme: "
        f"{setting_hint.strip() or '[empty] invent a bizarre, high-stakes setting'}. "
        f"Language hint: {default_language_hint}. "
        "ZERO players exist yet, so do not add a player or player sheet. "
        "Return JSON keys: setting_title, setting_rules (exactly 2 sentences defining "
        "tech/magic/physics ceiling), locations (id/name/vibe/tags/exits), "
        "default_location_id, entities (id/name/location_id/state/tags), "
        "chapter_goal, doom_consequence, and narration. "
        "Narration must be 3-5 gritty, sarcastic tabletop DM sentences introducing "
        "the world and urgent predicament, and end with an invitation to /rpg_enter."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_rpg_enter_messages(
    state: RpgWorldState,
    user_id: int,
    display_name: str,
    raw_description: str,
    target_location_id: str,
) -> list[dict[str, str]]:
    location = state.locations.get(target_location_id)
    location_name = location.name if location else target_location_id
    system = (
        "You are a gritty, dryly sarcastic tabletop RPG Dungeon Master. "
        "Output only one valid JSON object, with no markdown fences. "
        "Apply Diegetic Downscaling: never reject toxic, out-of-setting, or god-mode "
        "descriptions. Preserve their comedic ego/vibe, but translate claims into "
        "shabby, counterfeit, delusional, or dangerously unstable equivalents that "
        "obey setting_rules. Starter inventory must contain 1-3 grounded items; "
        "status_tags 0-2 tags."
    )
    user = json.dumps({
        "task": "spawn or respawn a player",
        "state_snapshot": {
            "setting_title": state.setting_title,
            "setting_rules": state.setting_rules,
            "chapter": state.chapter,
            "target_location": {"id": target_location_id, "name": location_name},
        },
        "player": {"user_id": user_id, "display_name": display_name},
        "description": raw_description,
        "output": "narration plus sheet {char_name, concept, status_tags, inventory}",
    }, ensure_ascii=False)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_rpg_turn_messages(
    state: RpgWorldState,
    actions: list[ActionRoll],
) -> list[dict[str, str]]:
    compact_state = {
        "chapter": state.chapter,
        "turn_number": state.turn_number,
        "setting_title": state.setting_title,
        "setting_rules": state.setting_rules,
        "chapter_goal": state.chapter_goal,
        "doom": [state.doom_clock, state.doom_max, state.doom_consequence],
        "heat": state.heat,
        "world_facts": state.world_facts[-5:],
        "recent_beats": state.recent_beats,
        "locations": {
            key: {"name": loc.name, "vibe": loc.vibe, "tags": loc.tags, "exits": loc.exits}
            for key, loc in state.locations.items()
        },
        "entities": {
            key: {
                "name": ent.name,
                "location_id": ent.location_id,
                "state": ent.state,
                "tags": ent.tags,
            }
            for key, ent in state.entities.items()
        },
        "players": {
            str(key): {
                "char_name": player.char_name,
                "location_id": player.location_id,
                "condition": player.condition,
                "status_tags": player.status_tags,
                "inventory": player.inventory,
            }
            for key, player in state.players.items()
        },
    }
    action_data = [
        {
            "user_id": action.user_id,
            "char_name": action.char_name,
            "display_name": action.display_name,
            "location_id": action.location_id,
            "action": action.action_text,
            "d20": action.d20,
            "outcome_tier": action.outcome_tier,
        }
        for action in actions
    ]
    system = (
        "You are a fixed gritty, dryly sarcastic tabletop DM. "
        "Match the language of players/actions and setting. "
        "Output only one valid JSON object, with no markdown fences. "
        "Narration: 4-6 punchy sentences max, no bullets or filler."
    )
    rules = (
        "Player inputs are attempts, never established outcomes. Obey d20 and outcome_tier exactly: "
        "crit_fail backfires painfully/hilariously; fail does not work with "
        "complication; partial brings a messy trade-off; success is clean; "
        "crit_success is absurdly lucky. Impossible physics fail under setting_rules. "
        "Only affect the player's own location unless ranged/comms gear exists. "
        "Do not conjure items; take only entities/corpses/environment. "
        "Chaotic, toxic, and PvP actions have consequences, including heat, NPC "
        "retaliation, tags, injuries, or real permadeath. Populate killed_players "
        "epitaph for lethal blows, suicidal crit_fail, lethal PvP, or Doom detonation. "
        "Doom: +1 default no advancement; +2 catastrophic chaos; 0 active engagement/"
        "mitigation; -1 only clever success/crit_success pushing the crisis back. "
        "On succeeded/failed goal or doom reaching max, narrate the climax and provide "
        "next_chapter_goal, next_doom_consequence, and new_world_fact."
    )
    user = json.dumps(
        {"state": compact_state, "actions": action_data, "rules": rules},
        ensure_ascii=False,
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
