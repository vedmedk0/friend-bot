import json
import logging
import re
from collections.abc import Sequence
from typing import Any

import httpx
from pydantic import ValidationError

from bot.contracts import (
    ChatContext,
    GatekeeperDecision,
    IncomingMessage,
    MemoryItem,
    NightlyReflectionResult,
    PersonaConfig,
    SilenceCheckDecision,
    StanceRecord,
)
from bot.prompts import (
    build_actor_messages,
    build_gatekeeper_messages,
    build_reflection_messages,
    build_silence_messages,
)
from bot.reactions import normalize_reaction
from bot.text_match import loose_label_pattern

logger = logging.getLogger(__name__)
HTTP_ERRORS = (httpx.HTTPError, ValueError, ValidationError, KeyError, IndexError)
def extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for index, char in enumerate(raw):
        if char == "{":
            try:
                value, _ = decoder.raw_decode(raw[index:])
                if isinstance(value, dict):
                    return value
            except json.JSONDecodeError:
                pass
    raise ValueError("No valid JSON object found")
def clean_actor_reply(
    raw: str, persona_name: str, bot_username: str = "",
    aliases: Sequence[str] = (),
) -> str:
    text = raw.strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    text = re.sub(
        r"^(?:\[msg#-?\d+\]\s*(?:\(reply->msg#-?\d+\)\s*)?"
        r"(?:\[MENTIONED_YOU\]\s*)?)+",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    raw_names = sorted({n.strip() for n in (persona_name, *aliases) if n and n.strip()}, key=len, reverse=True)
    name_pats = [loose_label_pattern(n) for n in raw_names]
    colon_labels: list[str] = []
    for pat in name_pats:
        colon_labels.append(rf"(?:\[{pat}\]|{pat})(?:\s+\(YOU\)|\s+\(@[\w]+\))?")
    colon_labels.append("YOU")
    if bot_username.strip().lstrip("@"):
        esc_bot = re.escape(bot_username.strip().lstrip("@"))
        colon_labels.append(rf"@?{esc_bot}")
    text = re.sub(
        rf"^(?:\[\d{{1,2}}:\d{{2}}\]\s*)?(?:{'|'.join(colon_labels)})\s*:\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    if name_pats:
        text = re.sub(
            rf"^(?:\[\d{{1,2}}:\d{{2}}\]\s*)?\[(?:{'|'.join(name_pats)})\]\s+",
            "",
            text,
            flags=re.IGNORECASE,
        )
    while len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text.strip()
class OpenRouterLLMProvider:
    def __init__(self, *, api_key: str,
                 base_url: str = "https://openrouter.ai/api/v1",
                 gatekeeper_model: str = "deepseek/deepseek-v4.1-flash-1017",
                 actor_model: str = "deepseek/deepseek-v4.1-flash-1017",
                 timeout_seconds: float = 25.0,
                 http_client: httpx.AsyncClient | None = None) -> None:
        self.api_key, self.base_url = api_key, base_url
        self.gatekeeper_model, self.actor_model = gatekeeper_model, actor_model
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=timeout_seconds)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _chat(self, *, model: str, messages: list[dict[str, Any]],
                    temperature: float, max_tokens: int, json_mode: bool) -> str:
        payload = {"model": model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}",
                   "Content-Type": "application/json", "X-Title": "friend-bot"}
        response = await self._client.post(
            f"{self.base_url.rstrip('/')}/chat/completions",
            headers=headers, json=payload)
        if response.status_code == 402:
            logger.warning("OpenRouter credit/key spend limit reached (HTTP 402)")
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        return content if isinstance(content, str) else ""

    async def decide_gatekeeper(self, ctx: ChatContext) -> GatekeeperDecision:
        if not ctx.recent_messages:
            return GatekeeperDecision(action="ignore", urge=0, reason="empty context")
        try:
            raw = await self._chat(model=self.gatekeeper_model,
                messages=build_gatekeeper_messages(ctx), temperature=0.3,
                max_tokens=450 if ctx.visual_inputs else 250, json_mode=True)
            decision = GatekeeperDecision.model_validate(extract_json_object(raw))
            emoji = normalize_reaction(decision.emoji)
            if decision.action == "react" and emoji is None:
                return GatekeeperDecision(action="ignore", urge=decision.urge,
                                          reason="dropped non-standard reaction")
            return decision.model_copy(update={"emoji": emoji})
        except HTTP_ERRORS as exc:
            logger.warning("OpenRouter gatekeeper failed closed: %s", exc)
            return GatekeeperDecision(action="ignore", urge=0, reason="openrouter_error")

    async def generate_reply(self, ctx: ChatContext,
                             decision: GatekeeperDecision) -> str:
        try:
            raw = await self._chat(model=self.actor_model,
                messages=build_actor_messages(ctx, decision), temperature=0.85,
                max_tokens=180, json_mode=False)
            reply = clean_actor_reply(raw, ctx.persona.name, ctx.bot_username, ctx.persona.aliases)
            if "forgot json" in reply.lower():
                return ""
            return reply
        except HTTP_ERRORS as exc:
            logger.warning("OpenRouter reply failed closed: %s", exc)
            return ""

    async def decide_silence_breaker(
        self, ctx: ChatContext, hours_quiet: float) -> SilenceCheckDecision:
        try:
            raw = await self._chat(model=self.gatekeeper_model,
                messages=build_silence_messages(ctx, hours_quiet),
                temperature=0.5, max_tokens=220, json_mode=True)
            return SilenceCheckDecision.model_validate(extract_json_object(raw))
        except HTTP_ERRORS as exc:
            logger.warning("OpenRouter silence check failed closed: %s", exc)
            return SilenceCheckDecision(should_speak=False, urge=0,
                                        reason="openrouter_error")

    async def reflect_nightly(self, persona: PersonaConfig,
        day_messages: list[IncomingMessage], current_weekly_digest: str,
        current_stances: list[StanceRecord], *,
        current_monthly_lore: str = "",
        existing_memories: list[MemoryItem] | None = None) -> NightlyReflectionResult:
        if not day_messages:
            return NightlyReflectionResult(weekly_digest=current_weekly_digest)
        try:
            raw = await self._chat(model=self.actor_model,
                messages=build_reflection_messages(persona, day_messages,
                    current_weekly_digest, current_stances,
                    current_monthly_lore=current_monthly_lore,
                    existing_memories=existing_memories),
                temperature=0.3, max_tokens=1800, json_mode=True)
            return NightlyReflectionResult.model_validate(extract_json_object(raw))
        except HTTP_ERRORS as exc:
            logger.warning("OpenRouter reflection failed closed: %s", exc)
            return NightlyReflectionResult(
                weekly_digest=current_weekly_digest, reflection_failed=True
            )
