import re
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from bot.contracts import GatekeeperDecision, IncomingMessage
from bot.reactions import normalize_reaction


class PolicyConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    debounce_seconds: float = 15.0
    max_wait_seconds: float = 60.0
    min_chatter_messages: int = 4
    energy_regen_per_minute: float = 0.05
    reply_energy_cost: float = 0.30
    react_energy_cost: float = 0.10
    min_reply_energy: float = 0.25
    min_react_energy: float = 0.10
    base_chatter_reply_urge: int = 6
    base_direct_reply_urge: int = 4
    min_react_urge: int = 4

@dataclass
class ChatBufferState:
    pending_count: int = 0
    first_pending_at: float | None = None
    last_pending_at: float | None = None
    has_hard_trigger: bool = False
    last_pending_message_id: int | None = None
    energy: float = 1.0
    last_energy_ts: float | None = None

class SocialPolicy:
    def __init__(self, config: PolicyConfig | None = None) -> None:
        self.config = config or PolicyConfig()
        self._states: dict[int, ChatBufferState] = {}
    def get_state(self, chat_id: int) -> ChatBufferState:
        return self._states.setdefault(chat_id, ChatBufferState())
    def detect_hard_trigger(self, msg: IncomingMessage, persona_name: str, bot_username: str) -> bool:
        if msg.is_bot_mentioned or msg.is_reply_to_bot or "@bot" in msg.text.lower():
            return True
        for token in (persona_name.strip(), bot_username.strip().lstrip("@")):
            if token and re.search(rf"\b{re.escape(token)}\b", msg.text, re.IGNORECASE):
                return True
        return False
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
        state.pending_count += 1
        if state.first_pending_at is None:
            state.first_pending_at = now
        state.last_pending_at = now
        state.last_pending_message_id = msg.message_id
        state.has_hard_trigger = state.has_hard_trigger or hard_trigger
        return state
    def seconds_until_due(self, chat_id: int, now: float) -> float | None:
        state = self.get_state(chat_id)
        if state.pending_count == 0 or state.first_pending_at is None or state.last_pending_at is None:
            return None
        if state.has_hard_trigger:
            return 0.0
        quiet = state.last_pending_at + self.config.debounce_seconds - now
        cap = state.first_pending_at + self.config.max_wait_seconds - now
        return max(0.0, min(quiet, cap))
    def is_due(self, chat_id: int, now: float) -> bool:
        rem = self.seconds_until_due(chat_id, now)
        return rem is not None and rem <= 0.0
    def should_call_gatekeeper(self, chat_id: int, now: float) -> tuple[bool, str]:
        energy = self.current_energy(chat_id, now)
        state = self.get_state(chat_id)
        if state.has_hard_trigger: return True, "hard trigger"
        if state.pending_count < self.config.min_chatter_messages: return False, "below chatter threshold"
        if energy < self.config.min_reply_energy: return False, "low energy: skipping unmentioned chatter"
        return True, "chatter batch ready"
    def apply_energy_gate(self, chat_id: int, decision: GatekeeperDecision, now: float, *, hard_trigger: bool) -> GatekeeperDecision:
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
        base = self.config.base_direct_reply_urge if hard_trigger else self.config.base_chatter_reply_urge
        required = min(10, base + round((1.0 - energy) * 5))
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
        state.first_pending_at = None
        state.last_pending_at = None
        state.has_hard_trigger = False
        state.last_pending_message_id = None
