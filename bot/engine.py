import asyncio  # isort: skip_file
import logging

from bot.contracts import (AudioTranscriber, ChatContext, ChatSink, Clock,
                           GatekeeperDecision, IncomingMessage, LLMProvider,
                           MediaFetcher)
from bot.media_stt import hydrate_media_transcripts
from bot.memory_store import MemoryStore
from bot.persona import PersonaRegistry
from bot.policy import SocialPolicy
from bot.storage import SQLiteStorage
from bot.vision import hydrate_visual_inputs

logger = logging.getLogger(__name__)


class BotEngine:
    def __init__(self, storage: SQLiteStorage, persona_registry: PersonaRegistry, llm: LLMProvider, sink: ChatSink, clock: Clock, *, bot_user_id: int = 0, bot_username: str = "friend_dev_bot", timezone: str = "Europe/Helsinki", context_limit: int = 40, memory_recall_limit: int = 8, policy: SocialPolicy | None = None, auto_schedule: bool = False, memory_store: MemoryStore | None = None, media_fetcher: MediaFetcher | None = None, transcriber: AudioTranscriber | None = None) -> None:
        self.storage, self.persona_registry = storage, persona_registry
        self.llm, self.sink, self.clock = llm, sink, clock
        self.bot_user_id, self.bot_username = bot_user_id, bot_username.lstrip("@")
        self.timezone = timezone
        self.context_limit = context_limit
        self.memory_recall_limit = memory_recall_limit
        self.policy = policy or SocialPolicy()
        self.auto_schedule = auto_schedule
        self.memory_store = memory_store
        self.media_fetcher = media_fetcher
        self.transcriber = transcriber
        self._timers: dict[int, asyncio.Task[None]] = {}
        self._flush_locks: dict[int, asyncio.Lock] = {}

    async def enqueue_message(self, msg: IncomingMessage) -> GatekeeperDecision | None:
        now = self.clock.now()
        if not self._ingest_incoming(msg, now): return None
        if self.policy.is_due(msg.chat_id, now):
            self._cancel_timer(msg.chat_id)
            return await self.flush_chat(msg.chat_id)
        if self.auto_schedule:
            self._cancel_timer(msg.chat_id)
            self._timers[msg.chat_id] = asyncio.create_task(self._timer_loop(msg.chat_id))
        return None
    def _cancel_timer(self, chat_id: int) -> None:
        task = self._timers.pop(chat_id, None)
        if task is not None and task is not asyncio.current_task(): task.cancel()
    async def _timer_loop(self, chat_id: int) -> None:
        try:
            while True:
                rem = self.policy.seconds_until_due(chat_id, self.clock.now())
                if rem is None or rem <= 0: break
                await self.clock.sleep(rem)
            if self.policy.is_due(chat_id, self.clock.now()):
                await self.flush_chat(chat_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Timer flush failed for chat %s: %s", chat_id, exc)
        finally:
            if self._timers.get(chat_id) is asyncio.current_task():
                self._timers.pop(chat_id, None)
    async def flush_due(self) -> dict[int, GatekeeperDecision]:
        now = self.clock.now()
        chat_ids = [cid for cid in list(self.policy._states) if self.policy.is_due(cid, now)]
        results: dict[int, GatekeeperDecision] = {}
        for cid in chat_ids: results[cid] = await self.flush_chat(cid)
        return results
    async def handle_message(self, msg: IncomingMessage) -> GatekeeperDecision:
        if not self._ingest_incoming(msg, self.clock.now()):
            return GatekeeperDecision(action="ignore", urge=0, reason="duplicate message")
        return await self.flush_chat(msg.chat_id, force=True)
    def _ingest_incoming(self, msg: IncomingMessage, now: float) -> bool:
        persona = self.persona_registry.get_for_chat(msg.chat_id)
        allow_external_trigger = (
            not msg.is_external_bot
            or self.policy.can_external_bot_trigger(msg.chat_id)
        )
        protocol = (
            self.policy.detect_protocol_mention(msg, self.bot_username)
            if allow_external_trigger
            else False
        )
        if protocol and not (msg.is_bot_mentioned or msg.is_reply_to_bot):
            msg = msg.model_copy(update={"is_bot_mentioned": True})
        hard = (
            protocol
            or self.policy.detect_hard_trigger(
                msg, persona.name, self.bot_username, persona.aliases
            )
        ) if allow_external_trigger else False
        last = self.storage.get_last_message_info(msg.chat_id)
        last_message_at = last[0] if last is not None else None
        self.policy.seed_history(
            msg.chat_id,
            last_message_at=last_message_at,
            last_bot_reply_at=self.storage.get_last_bot_message_ts(msg.chat_id),
        )
        if not self.storage.save_message(msg, is_from_bot=False): return False
        self.policy.record_incoming(msg.chat_id, msg, now, hard_trigger=hard)
        return True
    async def flush_chat(self, chat_id: int, *, force: bool = False) -> GatekeeperDecision:
        self._cancel_timer(chat_id)
        lock = self._flush_locks.setdefault(chat_id, asyncio.Lock())
        async with lock:
            decision = await self._flush_chat_locked(chat_id, force=force)
            if (
                self.auto_schedule
                and self.policy.get_state(chat_id).pending_count > 0
                and chat_id not in self._timers
            ):
                self._timers[chat_id] = asyncio.create_task(self._timer_loop(chat_id))
            return decision

    async def _flush_chat_locked(
        self, chat_id: int, *, force: bool = False
    ) -> GatekeeperDecision:
        state = self.policy.get_state(chat_id)
        if state.pending_count == 0 and not force:
            return GatekeeperDecision(action="ignore", urge=0, reason="nothing pending")
        now = self.clock.now()
        hard, protocol_direct, fallback = state.has_hard_trigger, state.has_protocol_mention, state.last_pending_message_id
        if not force:
            allowed, reason = self.policy.should_call_gatekeeper(chat_id, now)
            if not allowed:
                self.policy.defer_or_clear_batch(chat_id, now, reason)
                return GatekeeperDecision(action="ignore", urge=0, reason=reason)
        unread_ids = frozenset(state.pending_message_ids)
        batch_had_human = state.human_pending_count > 0
        reentry_active = self.policy.is_reentry(chat_id, now)
        hours_since_bot_spoke = self.policy.hours_since_bot_reply(chat_id, now)
        self.policy.clear_batch(chat_id)
        persona = self.persona_registry.get_for_chat(chat_id)
        recent = self.storage.get_recent_messages(chat_id, self.context_limit)
        if not unread_ids and recent:
            unread_ids = frozenset({recent[-1].message_id})
        if recent:
            seen_ids = {message.message_id for message in recent}
            parents: list[IncomingMessage] = []
            for message in reversed(recent[-10:]):
                parent_id = message.reply_to_message_id
                if parent_id is not None and parent_id not in seen_ids:
                    parent = self.storage.get_message_by_id(chat_id, parent_id)
                    if parent is not None:
                        parents.append(parent)
                        seen_ids.add(parent_id)
                if len(parents) >= 4:
                    break
            if parents:
                recent = sorted(
                    [*parents, *recent],
                    key=lambda message: (message.timestamp, message.message_id),
                )
        recent = await hydrate_media_transcripts(
            chat_id, recent, self.storage, self.media_fetcher, self.transcriber
        )
        visuals = await hydrate_visual_inputs(recent, self.media_fetcher)
        weekly_digest, monthly_lore, relevant = "", "", []
        if self.memory_store is not None:
            self.memory_store.seed_initial_stances(chat_id, persona, now)
            weekly_digest, monthly_lore, _ = self.memory_store.get_digests(chat_id)
            relevant = self.memory_store.get_relevant_stances(chat_id, persona.slug, recent)
        ctx = ChatContext(
            chat_id=chat_id,
            persona=persona,
            bot_username=self.bot_username,
            timezone=self.timezone,
            now_ts=now,
            recent_messages=recent,
            unread_message_ids=unread_ids,
            weekly_digest=weekly_digest,
            monthly_lore=monthly_lore,
            relevant_stances=relevant,
            stances_seeded=self.memory_store is not None,
            energy=self.policy.current_energy(chat_id, now),
            visual_inputs=visuals,
            hours_since_bot_spoke=hours_since_bot_spoke,
            reentry_active=reentry_active,
        )
        raw = await self.llm.decide_gatekeeper(ctx)
        updates = {mid: desc for mid, desc in raw.image_descriptions.items() if self.storage.update_image_summary(chat_id, mid, desc)}
        if updates:
            recent = [m.model_copy(update={"image_summary": updates[m.message_id]}) if m.message_id in updates else m for m in recent]
            if self.memory_store is not None:
                relevant = self.memory_store.get_relevant_stances(
                    chat_id, persona.slug, recent
                )
            ctx = ctx.model_copy(
                update={"recent_messages": recent, "relevant_stances": relevant}
            )
        effective_hard = hard if raw.direct_address is None else (protocol_direct or raw.direct_address)
        decision = self.policy.apply_energy_gate(
            chat_id,
            raw,
            self.clock.now(),
            hard_trigger=effective_hard,
            reentry=reentry_active,
        )
        target = decision.target_message_id if decision.target_message_id is not None else fallback
        await self._execute(
            chat_id, ctx, decision, target, batch_had_human=batch_had_human
        )
        return decision
    async def _execute(
        self,
        chat_id: int,
        ctx: ChatContext,
        decision: GatekeeperDecision,
        target: int | None,
        *,
        batch_had_human: bool,
    ) -> None:
        valid_target = target if target is not None and target > 0 else None
        target_msg = (
            self.storage.get_message_by_id(chat_id, valid_target)
            if valid_target is not None and valid_target > 0
            else None
        )
        if decision.action == "react" and (
            target_msg is None or target_msg.is_from_bot
        ):
            return
        if decision.action == "reply" and (
            valid_target is None or target_msg is None or target_msg.is_from_bot
        ):
            valid_target = next(
                (
                    message.message_id
                    for message in reversed(ctx.recent_messages)
                    if message.message_id > 0 and not message.is_from_bot
                ),
                None,
            )
            target_msg = (
                self.storage.get_message_by_id(chat_id, valid_target)
                if valid_target is not None
                else None
            )
        if decision.action == "react" and decision.emoji and valid_target is not None:
            await self.sink.send_reaction(chat_id, valid_target, decision.emoji)
            if not batch_had_human or (
                target_msg is not None and target_msg.is_external_bot
            ):
                self.policy.record_bot_to_bot_turn(chat_id)
        elif decision.action == "reply":
            if (
                self.memory_store is not None
                and decision.memory_query
                and decision.memory_query.strip()
            ):
                recalled = self.memory_store.recall_memories(
                    chat_id,
                    decision.memory_query.strip(),
                    now=self.clock.now(),
                    limit=self.memory_recall_limit,
                )
                ctx = ctx.model_copy(update={"recalled_memories": recalled})
            text = (await self.llm.generate_reply(ctx, decision)).strip()
            if not text:
                return
            await self.sink.send_typing(chat_id)
            await self.clock.sleep(min(3.0, max(0.4, len(text) * 0.03)))
            sent_id = await self.sink.send_text(
                chat_id, text, reply_to_message_id=valid_target
            )
            if sent_id == 0:
                return
            if not batch_had_human or (
                target_msg is not None and target_msg.is_external_bot
            ):
                self.policy.record_bot_to_bot_turn(chat_id)
            self.policy.record_bot_reply(chat_id, self.clock.now())
            if isinstance(sent_id, int) and sent_id > 0:
                msg_id = sent_id
            else:
                msg_id = self.storage.next_negative_message_id(chat_id)
            bot_msg = IncomingMessage(chat_id=chat_id, message_id=msg_id, user_id=self.bot_user_id, username=self.bot_username, display_name=ctx.persona.name, text=text, timestamp=self.clock.now(), reply_to_message_id=valid_target)
            self.storage.save_message(bot_msg, is_from_bot=True)
    async def aclose(self) -> None:
        tasks = list(self._timers.values())
        self._timers.clear()
        for task in tasks: task.cancel()
        for task in tasks:
            try: await task
            except asyncio.CancelledError: pass
