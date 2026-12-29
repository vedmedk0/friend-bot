import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict

from bot.contracts import GatekeeperDecision, IncomingMessage
from bot.reactions import normalize_reaction
from bot.text_match import matches_any_phrase


class PolicyConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    debounce_seconds: float = 15.0
    max_wait_seconds: float = 60.0
    min_chatter_messages: int = 3
    energy_regen_per_minute: float = 0.04
    reply_energy_cost: float = 0.15
    react_energy_cost: float = 0.05
    min_reply_energy: float = 0.15
    min_react_energy: float = 0.05
    base_chatter_reply_urge: int = 7
    base_direct_reply_urge: int = 4
    min_react_urge: int = 4
    hard_trigger_debounce_seconds: float = 0.0
    warm_window_seconds: float = 60.0
    chatter_window_seconds: float = 300.0
    max_bot_replies_without_human: int = 1
    reentry_min_messages: int = 2
    reentry_chat_quiet_seconds: float = 7200.0
    reentry_bot_silence_seconds: float = 10800.0
    reentry_window_seconds: float = 900.0
    reentry_urge_discount: int = 1

@dataclass
class ChatBufferState:
    pending_count: int = 0
    pending_message_ids: set[int] = field(default_factory=set)
    first_pending_at: float | None = None
    last_pending_at: float | None = None
    has_hard_trigger: bool = False
    has_protocol_mention: bool = False
    last_pending_message_id: int | None = None
    energy: float = 1.0
    last_energy_ts: float | None = None
    evaluated_pending_count: int = 0
    last_hard_trigger_at: float | None = None
    last_bot_reply_at: float | None = None
    human_pending_count: int = 0
    bot_replies_since_human: int = 0
    last_seen_message_at: float | None = None
    reentry_until: float | None = None
    history_seeded: bool = False

class SocialPolicy:
    def __init__(self, config: PolicyConfig | None = None) -> None:
        self.config = config or PolicyConfig()
        self._states: dict[int, ChatBufferState] = {}
    def get_state(self, chat_id: int) -> ChatBufferState:
        return self._states.setdefault(chat_id, ChatBufferState())
    def record_bot_reply(self, chat_id: int, now: float) -> None:
        state = self.get_state(chat_id)
        state.last_bot_reply_at = now
        state.reentry_until = None
    def seed_history(
        self,
        chat_id: int,
        *,
        last_message_at: float | None,
        last_bot_reply_at: float | None,
    ) -> None:
        state = self.get_state(chat_id)
        if state.history_seeded:
            return
        state.history_seeded = True
        if state.last_seen_message_at is None:
            state.last_seen_message_at = last_message_at
        if state.last_bot_reply_at is None:
            state.last_bot_reply_at = last_bot_reply_at
    def can_external_bot_trigger(self, chat_id: int) -> bool:
        return (
            self.get_state(chat_id).bot_replies_since_human
            < self.config.max_bot_replies_without_human
        )
    def record_bot_to_bot_turn(self, chat_id: int) -> None:
        self.get_state(chat_id).bot_replies_since_human += 1
    def is_warm(self, chat_id: int, now: float) -> bool:
        last = self.get_state(chat_id).last_bot_reply_at
        return last is not None and 0.0 <= (now - last) <= self.config.warm_window_seconds
    def hours_since_bot_reply(self, chat_id: int, now: float) -> float | None:
        last = self.get_state(chat_id).last_bot_reply_at
        return None if last is None else max(0.0, (now - last) / 3600.0)
    def is_reentry(self, chat_id: int, now: float) -> bool:
        if self.is_warm(chat_id, now):
            return False
        state = self.get_state(chat_id)
        window_active = state.reentry_until is not None and now <= state.reentry_until
        bot_silent = (
            state.last_bot_reply_at is not None
            and (now - state.last_bot_reply_at) >= self.config.reentry_bot_silence_seconds
        )
        return window_active or bot_silent
    def detect_protocol_mention(self, msg: IncomingMessage, bot_username: str) -> bool:
        if msg.is_bot_mentioned or msg.is_reply_to_bot:
            return True
        clean_user = bot_username.strip().lstrip("@")
        handles = ["bot", re.escape(clean_user)] if clean_user else ["bot"]
        return bool(re.search(rf"(?<!\w)@(?:{'|'.join(handles)})(?!\w)", msg.text, re.IGNORECASE))
    def detect_hard_trigger(self, msg: IncomingMessage, persona_name: str, bot_username: str, aliases: Sequence[str] = ()) -> bool:
        if self.detect_protocol_mention(msg, bot_username):
            return True
        clean_user = bot_username.strip().lstrip("@")
        if clean_user and re.search(rf"(?<!\w){re.escape(clean_user)}(?!\w)", msg.text, re.IGNORECASE):
            return True
        return matches_any_phrase(msg.text, (persona_name, *aliases), min_stem=2)
    def current_energy(self, chat_id: int, now: float) -> float:
        state = self.get_state(chat_id)
        if state.last_energy_ts is None:
            state.last_energy_ts = now
        if now > state.last_energy_ts:
            elapsed = (now - state.last_energy_ts) / 60.0
            state.energy = round(min(1.0, state.energy + elapsed * self.config.energy_regen_per_minute), 4)
            state.last_energy_ts = now
        return state.energy
    def record_incoming(self, chat_id: int, msg: IncomingMessage, now: float, *, hard_trigger: bool) -> ChatBufferState:
        self.current_energy(chat_id, now)
        state = self.get_state(chat_id)
        if (
            state.last_pending_at is not None
            and not state.has_hard_trigger
            and now - state.last_pending_at > self.config.chatter_window_seconds
        ):
            self.clear_batch(chat_id)
            state = self.get_state(chat_id)
        if (
            not msg.is_external_bot
            and state.last_seen_message_at is not None
            and now - state.last_seen_message_at >= self.config.reentry_chat_quiet_seconds
        ):
            state.reentry_until = now + self.config.reentry_window_seconds
        state.last_seen_message_at = now
        allow_trigger = (
            not msg.is_external_bot
            or state.bot_replies_since_human
            < self.config.max_bot_replies_without_human
        )
        if not msg.is_external_bot:
            state.bot_replies_since_human = 0
            state.human_pending_count += 1
        effective_hard = hard_trigger and allow_trigger
        state.pending_count += 1
        state.pending_message_ids.add(msg.message_id)
        if state.first_pending_at is None:
            state.first_pending_at = now
        state.last_pending_at = now
        state.last_pending_message_id = msg.message_id
        state.has_hard_trigger = state.has_hard_trigger or effective_hard
        if allow_trigger:
            state.has_protocol_mention = (
                state.has_protocol_mention
                or msg.is_bot_mentioned
                or msg.is_reply_to_bot
            )
        if effective_hard:
            state.last_hard_trigger_at = now
        return state
    def seconds_until_due(self, chat_id: int, now: float) -> float | None:
        state = self.get_state(chat_id)
        if state.pending_count == 0 or state.first_pending_at is None or state.last_pending_at is None:
            return None
        if state.pending_count <= state.evaluated_pending_count and not state.has_hard_trigger:
            return None
        if state.has_hard_trigger:
            if self.config.hard_trigger_debounce_seconds <= 0 or state.last_hard_trigger_at is None:
                return 0.0
            return max(
                0.0,
                min(
                    state.last_pending_at + self.config.hard_trigger_debounce_seconds - now,
                    state.first_pending_at + self.config.max_wait_seconds - now,
                ),
            )
        quiet = state.last_pending_at + self.config.debounce_seconds - now
        cap = state.first_pending_at + self.config.max_wait_seconds - now
        if state.evaluated_pending_count > 0:
            return max(0.0, quiet)
        return max(0.0, min(quiet, cap))
    def is_due(self, chat_id: int, now: float) -> bool:
        rem = self.seconds_until_due(chat_id, now)
        return rem is not None and rem <= 0.0
    def should_call_gatekeeper(self, chat_id: int, now: float) -> tuple[bool, str]:
        energy = self.current_energy(chat_id, now)
        state = self.get_state(chat_id)
        if state.has_hard_trigger:
            if energy < self.config.min_react_energy:
                return False, "exhausted: cooling down"
            return True, "hard trigger"
        if state.human_pending_count == 0:
            return False, "bot-only chatter ignored"
        if self.is_warm(chat_id, now):
            required_msgs = 1
            reentry = False
        elif self.is_reentry(chat_id, now):
            required_msgs = self.config.reentry_min_messages
            reentry = True
        else:
            required_msgs = self.config.min_chatter_messages
            reentry = False
        if state.pending_count < required_msgs: return False, "below chatter threshold"
        if energy < self.config.min_reply_energy: return False, "low energy: skipping unmentioned chatter"
        if reentry:
            return True, "reentry chatter ready"
        return True, "warm follow-up ready" if required_msgs == 1 else "chatter batch ready"
    def apply_energy_gate(self, chat_id: int, decision: GatekeeperDecision, now: float, *, hard_trigger: bool, reentry: bool = False) -> GatekeeperDecision:
        energy = self.current_energy(chat_id, now)
        state = self.get_state(chat_id)
        valid_emoji = normalize_reaction(decision.emoji)
        if decision.action == "ignore": return decision
        if decision.action == "react":
            if valid_emoji is None:
                return GatekeeperDecision(action="ignore", urge=decision.urge, target_message_id=decision.target_message_id, reason="ignored non-standard or empty reaction emoji")
            if decision.urge < self.config.min_react_urge or energy < self.config.min_react_energy:
                return GatekeeperDecision(action="ignore", urge=decision.urge, target_message_id=decision.target_message_id, reason="reaction filtered by urge or energy")
            state.energy = round(max(0.0, energy - self.config.react_energy_cost), 4)
            return decision.model_copy(update={"emoji": valid_emoji})
        if energy < self.config.min_reply_energy:
            if hard_trigger and valid_emoji is not None and energy >= self.config.min_react_energy:
                state.energy = round(max(0.0, energy - self.config.react_energy_cost), 4)
                return GatekeeperDecision(
                    action="react",
                    urge=decision.urge,
                    emoji=valid_emoji,
                    target_message_id=decision.target_message_id,
                    reason="exhausted: downgraded reply to reaction",
                )
            return GatekeeperDecision(action="ignore", urge=decision.urge, target_message_id=decision.target_message_id, reason="exhausted: cooling down")
        direct_or_reentry = hard_trigger or reentry
        base = (
            self.config.base_direct_reply_urge
            if direct_or_reentry
            else self.config.base_chatter_reply_urge
        )
        fatigue_scale = 3 if direct_or_reentry else 5
        required = min(10, base + round((1.0 - energy) * fatigue_scale))
        if not hard_trigger and reentry:
            required = max(
                self.config.base_direct_reply_urge,
                required - self.config.reentry_urge_discount,
            )
        if decision.urge < required:
            if valid_emoji is not None and decision.urge >= self.config.min_react_urge and energy >= self.config.min_react_energy:
                state.energy = round(max(0.0, energy - self.config.react_energy_cost), 4)
                return GatekeeperDecision(action="react", urge=decision.urge, emoji=valid_emoji, target_message_id=decision.target_message_id, reason=f"urge {decision.urge} < {required}: downgraded to react")
            return GatekeeperDecision(action="ignore", urge=decision.urge, target_message_id=decision.target_message_id, reason=f"urge {decision.urge} below threshold {required}")
        state.energy = round(max(0.0, energy - self.config.reply_energy_cost), 4)
        return decision.model_copy(update={"emoji": valid_emoji})
    def clear_batch(self, chat_id: int) -> None:
        state = self.get_state(chat_id)
        state.pending_count = 0
        state.pending_message_ids.clear()
        state.evaluated_pending_count = 0
        state.first_pending_at = None
        state.last_pending_at = None
        state.has_hard_trigger = False
        state.has_protocol_mention = False
        state.last_hard_trigger_at = None
        state.last_pending_message_id = None
        state.human_pending_count = 0
    def defer_or_clear_batch(self, chat_id: int, now: float, reason: str) -> None:
        state = self.get_state(chat_id)
        if (
            reason == "below chatter threshold"
            and state.last_pending_at is not None
            and now - state.last_pending_at <= self.config.chatter_window_seconds
        ):
            state.evaluated_pending_count = state.pending_count
            return
        self.clear_batch(chat_id)
