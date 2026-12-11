from collections import deque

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
from bot.policy import SocialPolicy


class DummyLLMProvider:
    HOT_KEYWORDS = ("sauna", "beer", "kebab", "coffee", "pizza")

    async def decide_gatekeeper(self, ctx: ChatContext) -> GatekeeperDecision:
        if not ctx.recent_messages:
            return GatekeeperDecision(action="ignore", urge=0, reason="empty context")
        last = ctx.recent_messages[-1]
        lower = last.text.lower()
        image_descriptions = {
            visual.message_id: f"dummy vision summary for msg#{visual.message_id}"
            for visual in ctx.visual_inputs
        }
        addressed = SocialPolicy().detect_hard_trigger(
            last, ctx.persona.name, ctx.bot_username, ctx.persona.aliases
        )
        if (ctx.visual_inputs and last.photo_file_id
                and not (addressed or "?" in last.text)):
            return GatekeeperDecision(
                action="react", urge=6, emoji="👀",
                target_message_id=last.message_id,
                image_descriptions=image_descriptions,
                reason="photo attention",
                direct_address=False,
            )
        if addressed or "?" in last.text:
            return GatekeeperDecision(
                action="reply",
                urge=9,
                target_message_id=last.message_id,
                memory_query=last.text,
                image_descriptions=image_descriptions,
                reason="mention, reply-to-bot, or question",
                direct_address=addressed,
            )
        if "!" in last.text or any(word in lower for word in self.HOT_KEYWORDS):
            return GatekeeperDecision(
                action="react",
                urge=6,
                emoji="👀",
                target_message_id=last.message_id,
                image_descriptions=image_descriptions,
                reason="exclamation or hot keyword",
                direct_address=False,
            )
        return GatekeeperDecision(
            action="ignore",
            urge=1,
            image_descriptions=image_descriptions,
            reason="ordinary chatter",
            direct_address=False,
        )

    async def generate_reply(
        self, ctx: ChatContext, decision: GatekeeperDecision
    ) -> str:
        if ctx.recent_messages:
            last = ctx.recent_messages[-1]
            who = f"@{last.username}" if last.username else last.display_name
            snippet = last.text[:40]
            return f"[{ctx.persona.name}/dummy] {who} fair point about '{snippet}'"
        return f"[{ctx.persona.name}/dummy] hey"

    async def decide_silence_breaker(
        self, ctx: ChatContext, hours_quiet: float
    ) -> SilenceCheckDecision:
        if hours_quiet >= 12.0:
            return SilenceCheckDecision(
                should_speak=True,
                urge=8,
                opening_text=f"[{ctx.persona.name}/dummy] dead quiet in here, everyone alive?",
                reason="quiet >= 12h",
            )
        return SilenceCheckDecision(
            should_speak=False, urge=2, reason="quiet window too short"
        )

    async def reflect_nightly(
        self,
        persona: PersonaConfig,
        day_messages: list[IncomingMessage],
        current_weekly_digest: str,
        current_stances: list[StanceRecord],
        *,
        current_monthly_lore: str = "",
        existing_memories: list[MemoryItem] | None = None,
    ) -> NightlyReflectionResult:
        return NightlyReflectionResult(
            weekly_digest=current_weekly_digest
            or f"Dummy weekly digest ({len(day_messages)} msgs)"
        )


class FixtureLLMProvider:
    def __init__(
        self,
        decisions: list[GatekeeperDecision] | None = None,
        replies: list[str] | None = None,
        silence_decisions: list[SilenceCheckDecision] | None = None,
        reflections: list[NightlyReflectionResult] | None = None,
    ) -> None:
        self._decisions = deque(decisions or [])
        self._replies = deque(replies or [])
        self._silences = deque(silence_decisions or [])
        self._reflections = deque(reflections or [])
        self.gatekeeper_calls: list[ChatContext] = []
        self.reply_calls: list[tuple[ChatContext, GatekeeperDecision]] = []

    async def decide_gatekeeper(self, ctx: ChatContext) -> GatekeeperDecision:
        self.gatekeeper_calls.append(ctx)
        if self._decisions:
            return self._decisions.popleft()
        return GatekeeperDecision(action="ignore", urge=0, reason="fixture exhausted")

    async def generate_reply(
        self, ctx: ChatContext, decision: GatekeeperDecision
    ) -> str:
        self.reply_calls.append((ctx, decision))
        return self._replies.popleft() if self._replies else "[fixture-empty]"

    async def decide_silence_breaker(
        self, ctx: ChatContext, hours_quiet: float
    ) -> SilenceCheckDecision:
        if self._silences:
            return self._silences.popleft()
        return SilenceCheckDecision(
            should_speak=False, urge=0, reason="fixture exhausted"
        )

    async def reflect_nightly(
        self,
        persona: PersonaConfig,
        day_messages: list[IncomingMessage],
        current_weekly_digest: str,
        current_stances: list[StanceRecord],
        *,
        current_monthly_lore: str = "",
        existing_memories: list[MemoryItem] | None = None,
    ) -> NightlyReflectionResult:
        if self._reflections:
            return self._reflections.popleft()
        return NightlyReflectionResult(weekly_digest=current_weekly_digest)
