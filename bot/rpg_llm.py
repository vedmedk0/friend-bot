import logging
from typing import Any

import httpx
from pydantic import ValidationError

from bot.config import ReasoningEffort
from bot.llm_openrouter import extract_json_object
from bot.rpg_contracts import (
    ActionRoll,
    PlayerSheet,
    RpgEnterResult,
    RpgStartResult,
    RpgStatePatch,
    RpgTurnResult,
    RpgWorldState,
)
from bot.rpg_prompts import (
    build_rpg_enter_messages,
    build_rpg_start_messages,
    build_rpg_turn_messages,
)

logger = logging.getLogger(__name__)
HTTP_ERRORS = (httpx.HTTPError, ValueError, TypeError, ValidationError, KeyError, IndexError)
class RpgLLMError(RuntimeError): ...
class OpenRouterRpgLLMProvider:
    def __init__(self, *, api_key: str,
                 base_url: str = "https://openrouter.ai/api/v1",
                 model: str = "deepseek/deepseek-v4.1-flash-1017",
                 reasoning_effort: ReasoningEffort = "medium",
                 timeout_seconds: float = 60.0,
                 http_client: httpx.AsyncClient | None = None) -> None:
        self.api_key, self.base_url = api_key, base_url
        self.model, self.reasoning_effort = model, reasoning_effort
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=timeout_seconds)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
    async def _chat(self, messages: list[dict[str, str]]) -> str:
        payload: dict[str, Any] = {
            "model": self.model, "messages": messages,
            "temperature": 0.75, "max_tokens": 4096,
            "response_format": {"type": "json_object"},
            "reasoning": {"enabled": False} if self.reasoning_effort == "none"
                         else {"effort": self.reasoning_effort},
        }
        if "openrouter.ai" in self.base_url.lower(): payload["plugins"] = [{"id":"response-healing"}]
        headers = {"Authorization":f"Bearer {self.api_key}", "Content-Type":"application/json", "X-Title":"friend-bot"}
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        response = await self._client.post(url, headers=headers, json=payload)
        if response.status_code in {400, 404} and self.reasoning_effort != "none":
            fallback = payload.copy()
            fallback.pop("response_format")
            response = await self._client.post(url, headers=headers, json=fallback)
        if response.status_code == 402:
            logger.warning("OpenRouter RPG credit/key spend limit reached (HTTP 402)")
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise TypeError("OpenRouter returned invalid response payload")
        if "error" in data:
            raise ValueError(f"OpenRouter upstream error: {data['error']}")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices: raise ValueError("OpenRouter returned empty choices")
        choice = choices[0]
        if not isinstance(choice, dict): raise TypeError("OpenRouter returned invalid choice")
        message = choice.get("message") or {}
        content = message.get("content") if isinstance(message, dict) else ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(part.get("text", "") for part in content
                           if isinstance(part, dict)
                           and isinstance(part.get("text"), str)
                           and part.get("type") == "text")
        raise ValueError("OpenRouter returned no text content")

    async def generate_world(self, setting_hint: str) -> RpgStartResult:
        try:
            data = extract_json_object(await self._chat(build_rpg_start_messages(setting_hint)))
            state = _normalize_start_state(data)
            return RpgStartResult(narration=_text(data.get("narration"), "The world opens badly."),
                                  state=RpgWorldState.model_validate(state))
        except HTTP_ERRORS as exc:
            raise RpgLLMError(f"OpenRouter RPG start failed: {exc}") from exc

    async def spawn_character(self, state: RpgWorldState, user_id: int,
                              display_name: str, raw_description: str,
                              target_location_id: str) -> RpgEnterResult:
        try:
            data = extract_json_object(await self._chat(build_rpg_enter_messages(
                state, user_id, display_name, raw_description, target_location_id)))
            raw_sheet = data.get("sheet") if isinstance(data.get("sheet"), dict) else data
            sheet = _normalize_sheet(raw_sheet, user_id, display_name, target_location_id)
            return RpgEnterResult(narration=_text(data.get("narration"), f"{display_name} arrives."),
                                  sheet=PlayerSheet.model_validate(sheet))
        except HTTP_ERRORS as exc:
            raise RpgLLMError(f"OpenRouter RPG enter failed: {exc}") from exc

    async def resolve_turn(self, state: RpgWorldState,
                           actions: list[ActionRoll]) -> RpgTurnResult:
        try:
            data = extract_json_object(await self._chat(build_rpg_turn_messages(state, actions)))
            raw_patch = data.get("patch") if isinstance(data.get("patch"), dict) else data
            return RpgTurnResult(narration=_text(data.get("narration"), "Nothing heroic survives."),
                                 patch=RpgStatePatch.model_validate(raw_patch))
        except HTTP_ERRORS as exc:
            raise RpgLLMError(f"OpenRouter RPG turn failed: {exc}") from exc
def _text(value: object, default: str) -> str:
    return value.strip() if isinstance(value, str) and value.strip() else default
def _strings(value: object, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(str(v).strip() for v in value if str(v).strip()))[:limit]


def _normalize_start_state(data: dict[str, Any]) -> dict[str, Any]:
    state = dict(data.get("state") if isinstance(data.get("state"), dict) else data)
    state.pop("narration", None)
    raw_locations = state.get("locations")
    if isinstance(raw_locations, list):
        raw_locations = {str(n.get("id", f"location_{i}")): n
                         for i, n in enumerate(raw_locations, 1) if isinstance(n, dict)}
    locations: dict[str, Any] = {}
    if isinstance(raw_locations, dict):
        for i, (key, node) in enumerate(raw_locations.items(), 1):
            if isinstance(node, dict):
                loc_id = _text(key, f"location_{i}")
                locations[loc_id] = {"id": loc_id,
                    "name": _text(node.get("name"), loc_id),
                    "vibe": _text(node.get("vibe"), "ominous"),
                    "tags": _strings(node.get("tags"), 4),
                    "exits": _strings(node.get("exits"), 6)}
    if not locations:
        locations["arrival"] = {"id":"arrival","name":"Arrival","vibe":"ominous","tags":[],"exits":[]}
    default_id = _text(state.get("default_location_id"), next(iter(locations)))
    if default_id not in locations:
        default_id = next(iter(locations))
    raw_entities = state.get("entities")
    entities: dict[str, Any] = {}
    items = raw_entities.items() if isinstance(raw_entities, dict) else (
        ((str(n.get("id", f"entity_{i}")), n) for i,n in enumerate(raw_entities or [],1))
        if isinstance(raw_entities, list) else ()
    )
    for key, entity in items:
        if isinstance(entity, dict):
            eid, location_id = str(entity.get("id") or key), _text(entity.get("location_id"), default_id)
            entities[eid] = {"id":eid,"name":_text(entity.get("name"),eid),
                "location_id": location_id if location_id in locations else default_id,
                "state":_text(entity.get("state"),"waiting"),"tags":_strings(entity.get("tags"),4)}
    state.update({"locations": locations, "entities": entities,
                  "default_location_id": default_id,
                  "setting_title": _text(state.get("setting_title"), "The Unfortunate World"),
                  "setting_rules": _text(state.get("setting_rules"), "Normal people die normally."),
                  "chapter_goal": _text(state.get("chapter_goal"), "Survive the opening chapter."),
                  "doom_consequence": _text(state.get("doom_consequence"), "Everything collapses."),
                  "chapter":1,"turn_number":0,"doom_clock":0,"doom_max":6,"heat":0,
                  "world_facts":[],"players":{},"graveyard":[],"recent_beats":[]})
    return state
def _normalize_sheet(data: dict[str, Any], user_id: int,
                     display_name: str, location_id: str) -> dict[str, Any]:
    return {"user_id":user_id,"display_name":display_name,
            "char_name":_text(data.get("char_name"),display_name),
            "concept":_text(data.get("concept"),"A shabby person with portable problems.")[:120],
            "location_id":location_id,"condition":"fine",
            "status_tags":_strings(data.get("status_tags"),2),
            "inventory":_strings(data.get("inventory"),3)}
class DummyRpgLLMProvider:
    async def generate_world(self, setting_hint: str) -> RpgStartResult:
        theme = setting_hint.strip() or "A bureaucratic moon where gravity is on leave"
        state = RpgWorldState.model_validate({
            "setting_title": f"Incident: {theme[:60]}",
            "setting_rules": "Physics holds unless loudly challenged. Magic and machinery share an unstable fuse.",
            "chapter_goal": "Find the missing emergency before it finds you.",
            "doom_consequence": "The district is deleted into yesterday.",
            "default_location_id": "arrival",
            "locations":{"arrival":{"id":"arrival","name":"The Arrival","vibe":"rain","tags":[],"exits":[]}},
            "entities":{"clerk":{"id":"clerk","name":"A tired reality clerk","location_id":"arrival","state":"holding the queue","tags":["talkative"]}},
        })
        return RpgStartResult(narration="The paperwork is already on fire. Try not to become a footnote; join /rpg_enter.", state=state)

    async def spawn_character(self, state: RpgWorldState, user_id: int,
                              display_name: str, raw_description: str,
                              target_location_id: str) -> RpgEnterResult:
        location = target_location_id if target_location_id in state.locations else state.default_location_id
        sheet = PlayerSheet(user_id=user_id, display_name=display_name, char_name=display_name,
                            concept=raw_description[:120], location_id=location, inventory=["stained map"][:1])
        return RpgEnterResult(narration=f"{display_name} arrives in {state.locations[location].name}.", sheet=sheet)

    async def resolve_turn(self, state: RpgWorldState, actions: list[ActionRoll]) -> RpgTurnResult:
        tiers = [action.outcome_tier for action in actions]
        doom_delta = -1 if "crit_success" in tiers or "success" in tiers else (2 if "crit_fail" in tiers else 1)
        heat_delta = 1 if "crit_fail" in tiers or "fail" in tiers else 0
        beat = "The dummy DM stamps the action as resolved."
        patch = RpgStatePatch(beat_summary=beat, doom_delta=doom_delta, heat_delta=heat_delta)
        return RpgTurnResult(narration=beat, patch=patch)
