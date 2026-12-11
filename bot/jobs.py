import asyncio
import logging
import random
from collections.abc import Iterable
from datetime import datetime
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict

from bot.contracts import (
    ChatContext,
    ChatSink,
    Clock,
    IncomingMessage,
    LLMProvider,
    NightlyReflectionResult,
    SilenceCheckDecision,
)
from bot.llm_openrouter import clean_actor_reply
from bot.memory_store import MemoryStore
from bot.persona import PersonaRegistry
from bot.policy import SocialPolicy
from bot.storage import SQLiteStorage

logger = logging.getLogger(__name__)


class JobsConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    timezone: str = "Europe/Helsinki"
    waking_start_hour: int = 10
    waking_end_hour: int = 23
    nightly_hour: int = 3
    min_quiet_hours: float = 10.0
    max_quiet_hours: float = 22.0
    min_silence_urge: int = 7
    check_interval_seconds: float = 1800.0


class BotJobs:
    def __init__(self, *, storage: SQLiteStorage, memory_store: MemoryStore, persona_registry: PersonaRegistry, llm: LLMProvider, sink: ChatSink, clock: Clock, policy: SocialPolicy, config: JobsConfig | None = None, bot_user_id: int = 0, bot_username: str = "friend_dev_bot", rng: random.Random | None = None) -> None:
        self.storage, self.memory_store = storage, memory_store
        self.persona_registry, self.llm = persona_registry, llm
        self.sink, self.clock, self.policy = sink, clock, policy
        self.config, self.bot_user_id = config or JobsConfig(), bot_user_id
        self.bot_username = bot_username.lstrip("@")
        self._rng = rng or random.Random()
        self._next_quiet_target: dict[int, float] = {}
        self._last_nightly_date: dict[int, str] = {}
        self._loop_task: asyncio.Task[None] | None = None
        self._chat_ids: set[int] = set()

    def _quiet_target(self, chat_id: int) -> float:
        if chat_id not in self._next_quiet_target:
            self._next_quiet_target[chat_id] = self._rng.uniform(
                self.config.min_quiet_hours, self.config.max_quiet_hours
            )
        return self._next_quiet_target[chat_id]

    async def run_nightly_consolidation(self, chat_id: int) -> NightlyReflectionResult:
        now = self.clock.now()
        persona = self.persona_registry.get_for_chat(chat_id)
        self.memory_store.seed_initial_stances(chat_id, persona, now)
        weekly, monthly, last_reflected = self.memory_store.get_digests(chat_id)
        since = last_reflected if last_reflected > 0 else now - 86400.0
        day_messages = self.storage.get_messages_since(chat_id, since)
        if not day_messages:
            self.memory_store.decay_memories(chat_id, now)
            self.memory_store.save_digests(chat_id, weekly_digest=weekly, monthly_lore=None, reflected_at=now)
            return NightlyReflectionResult(weekly_digest=weekly, monthly_lore=monthly or None)
        stances = self.memory_store.get_all_stances(chat_id, persona.slug)
        result = await self.llm.reflect_nightly(
            persona, day_messages, weekly, stances,
            current_monthly_lore=monthly,
            existing_memories=sorted(
                self.memory_store.get_all_memories(chat_id),
                key=lambda memory: memory.salience,
                reverse=True,
            )[:50],
        )
        if result.reflection_failed:
            logger.warning("Nightly reflection failed for chat %s; leaving messages unreflected", chat_id)
            return result
        self.memory_store.decay_memories(chat_id, now)
        cleaned_monthly = (result.monthly_lore or "").strip() or None
        self.memory_store.save_digests(
            chat_id, weekly_digest=result.weekly_digest,
            monthly_lore=cleaned_monthly, reflected_at=now,
        )
        for candidate in result.new_memories:
            if candidate.supersedes_memory_id is not None:
                self.memory_store.replace_memory(
                    chat_id, candidate.supersedes_memory_id, candidate.text,
                    salience=candidate.salience, now=now,
                )
            else:
                self.memory_store.add_memory(
                    chat_id, candidate.text, salience=candidate.salience, now=now
                )
        for stance in result.stance_updates:
            self.memory_store.apply_stance_update(chat_id, persona.slug, stance, now)
        return result

    async def check_silence_breaker(self, chat_id: int) -> SilenceCheckDecision:
        now = self.clock.now()
        local = datetime.fromtimestamp(now, tz=ZoneInfo(self.config.timezone))
        if not self.config.waking_start_hour <= local.hour < self.config.waking_end_hour:
            return SilenceCheckDecision(should_speak=False, urge=0, reason="outside waking hours")
        last = self.storage.get_last_message_info(chat_id)
        if last is None:
            return SilenceCheckDecision(should_speak=False, urge=0, reason="no chat history")
        last_ts, last_from_bot = last
        if last_from_bot:
            return SilenceCheckDecision(should_speak=False, urge=0, reason="bot spoke last")
        hours_quiet = max(0.0, (now - last_ts) / 3600.0)
        target = self._quiet_target(chat_id)
        if hours_quiet < target:
            return SilenceCheckDecision(should_speak=False, urge=0, reason=f"quiet {hours_quiet:.1f}h < target {target:.1f}h")
        persona = self.persona_registry.get_for_chat(chat_id)
        recent = self.storage.get_recent_messages(chat_id, 30)
        weekly, monthly, _ = self.memory_store.get_digests(chat_id)
        stances = self.memory_store.get_relevant_stances(chat_id, persona.slug, recent)
        ctx = ChatContext(chat_id=chat_id, persona=persona, bot_username=self.bot_username, timezone=self.config.timezone, now_ts=now, recent_messages=recent, weekly_digest=weekly, monthly_lore=monthly, relevant_stances=stances, stances_seeded=True, energy=self.policy.current_energy(chat_id, now))
        decision = await self.llm.decide_silence_breaker(ctx, hours_quiet)
        self._next_quiet_target[chat_id] = self._rng.uniform(self.config.min_quiet_hours, self.config.max_quiet_hours)
        text = clean_actor_reply(decision.opening_text or "", persona.name, self.bot_username, persona.aliases)
        if not decision.should_speak or decision.urge < self.config.min_silence_urge or not text:
            return SilenceCheckDecision(should_speak=False, urge=decision.urge, reason=decision.reason or "urge below silence threshold")
        await self.sink.send_typing(chat_id)
        await self.clock.sleep(min(3.0, max(0.4, len(text) * 0.03)))
        sent_id = await self.sink.send_text(chat_id, text)
        if sent_id == 0:
            return SilenceCheckDecision(
                should_speak=False, urge=decision.urge, reason="send_failed"
            )
        self.policy.record_bot_reply(chat_id, self.clock.now())
        mid = sent_id if isinstance(sent_id, int) and sent_id > 0 else self.storage.next_negative_message_id(chat_id)
        outgoing = IncomingMessage(chat_id=chat_id, message_id=mid, user_id=self.bot_user_id, username=self.bot_username, display_name=persona.name, text=text, timestamp=self.clock.now())
        self.storage.save_message(outgoing, is_from_bot=True)
        state = self.policy.get_state(chat_id)
        energy = self.policy.current_energy(chat_id, now)
        state.energy = round(max(0.0, energy - self.policy.config.reply_energy_cost), 4)
        return decision

    async def tick_chat(self, chat_id: int) -> None:
        tz = ZoneInfo(self.config.timezone)
        now_dt = datetime.fromtimestamp(self.clock.now(), tz=tz)
        date = now_dt.strftime("%Y-%m-%d")
        _, _, last_reflected_ts = self.memory_store.get_digests(chat_id)
        last_reflected_date = (
            datetime.fromtimestamp(last_reflected_ts, tz=tz).strftime("%Y-%m-%d")
            if last_reflected_ts > 0
            else ""
        )
        if (
            now_dt.hour >= self.config.nightly_hour
            and self._last_nightly_date.get(chat_id) != date
            and last_reflected_date != date
        ):
            self._last_nightly_date[chat_id] = date
            result = await self.run_nightly_consolidation(chat_id)
            if result.reflection_failed:
                self._last_nightly_date.pop(chat_id, None)
        await self.check_silence_breaker(chat_id)

    def start_background(self, chat_ids: Iterable[int]) -> None:
        self._chat_ids.update(chat_ids)
        if self._loop_task is None:
            self._loop_task = asyncio.create_task(self._loop())

    def register_chat(self, chat_id: int) -> None:
        self._chat_ids.add(chat_id)

    async def _loop(self) -> None:
        while True:
            await self.clock.sleep(self.config.check_interval_seconds)
            for chat_id in list(self._chat_ids):
                try:
                    await self.tick_chat(chat_id)
                except Exception:
                    logger.exception("Background chat job failed for %s", chat_id)

    async def aclose(self) -> None:
        if self._loop_task is not None:
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
            self._loop_task = None

