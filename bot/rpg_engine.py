import asyncio
import random
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from bot.contracts import ChatSink, Clock
from bot.rpg_contracts import (
    ActionRoll,
    RpgLLMProvider,
    apply_state_patch,
    choose_spawn_location,
    classify_d20,
)
from bot.rpg_llm import RpgLLMError
from bot.rpg_messages import send_rpg_reaction, send_rpg_text
from bot.rpg_storage import RpgStorage, format_rpg_lore, format_rpg_status, format_turn_footer


class RpgEngineConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    action_window_seconds: float = 60.0
    idle_reset_hours: float = 12.0
    typing_delay_max_seconds: float = 2.0

@dataclass
class PendingAction:
    user_id: int
    message_id: int
    action_text: str
    queued_at: float
class RpgEngine:
    def __init__(self, rpg_storage: RpgStorage, llm: RpgLLMProvider, sink: ChatSink,
                 clock: Clock, *, admin_user_ids: frozenset[int] = frozenset(),
                 config: RpgEngineConfig | None = None, rng: random.Random | None = None,
                 on_campaign_started: Callable[[int, str, float], None] | None = None) -> None:
        self.rpg_storage, self.llm, self.sink, self.clock = rpg_storage, llm, sink, clock
        self.admin_user_ids, self.config = admin_user_ids, config or RpgEngineConfig()
        self._rng, self.on_campaign_started = rng or random.Random(), on_campaign_started
        self._locks: dict[int, asyncio.Lock] = {}
        self._timers: dict[int, asyncio.Task[None]] = {}
        self.pending_actions: dict[int, PendingAction] = {}
        self.window_due_at: float | None = None

    def _cancel_timer(self, chat_id: int) -> None:
        if (task := self._timers.pop(chat_id, None)) is not None and task is not asyncio.current_task():
            task.cancel()
    async def _timer_loop(self, chat_id: int) -> None:
        try:
            await self.clock.sleep(self.config.action_window_seconds)
            await self.flush_turn(chat_id)
        finally:
            if self._timers.get(chat_id) is asyncio.current_task():
                self._timers.pop(chat_id, None)

    def _sheet(self, sheet: object) -> str:
        identity = f"@{sheet.username}" if sheet.username else sheet.display_name
        return f"{sheet.char_name} ({identity}) — {sheet.condition} | {sheet.concept} | {sheet.location_id}"

    async def start_game(self, chat_id: int, user_id: int, setting_hint: str) -> str:
        now = self.clock.now()
        record = self.rpg_storage.get_session(chat_id)
        if record is not None and record.is_active and (
            now - record.updated_at < self.config.idle_reset_hours * 3600
            and self.admin_user_ids and user_id not in self.admin_user_ids
        ):
            return "An active game is running. Only admins can reset it early."
        self._cancel_timer(chat_id)
        self.pending_actions, self.window_due_at = {}, None
        lock = self._locks.setdefault(chat_id, asyncio.Lock())
        async with lock:
            await self.sink.send_typing(chat_id)
            result = await self.llm.generate_world(setting_hint)
            now = self.clock.now()
            self.rpg_storage.save_session(chat_id, result.state, now=now, created_by=user_id, reset=True)
            if self.on_campaign_started:
                self.on_campaign_started(chat_id, result.state.setting_title, now)
            text = f"{result.narration.strip()}\n\n{format_turn_footer(result.state)}"
            await send_rpg_text(self.sink, chat_id, text)
            return text
    async def enter_game(
        self, chat_id: int, user_id: int, display_name: str, raw_description: str,
        *, username: str = "",
    ) -> str:
        record = self.rpg_storage.get_session(chat_id)
        if record is None or not record.is_active:
            return "No active RPG. Start one with /rpg_start [world]"
        state = record.state
        if not raw_description.strip():
            await send_rpg_text(self.sink, chat_id, "Usage: /rpg_enter <character description>")
            return "Usage: /rpg_enter <character description>"
        if user_id in state.players:
            return f"You are already alive as {self._sheet(state.players[user_id])}"
        lock = self._locks.setdefault(chat_id, asyncio.Lock())
        async with lock:
            record = self.rpg_storage.get_session(chat_id)
            if record is None or not record.is_active:
                return "No active RPG. Start one with /rpg_start [world]"
            state = record.state
            target = choose_spawn_location(state)
            result = await self.llm.spawn_character(state, user_id, display_name, raw_description, target)
            sheet = result.sheet.model_copy(update={"username": username.lstrip("@")})
            state.players[user_id] = sheet
            self.rpg_storage.save_session(chat_id, state, now=self.clock.now())
            text = f"{result.narration.strip()}\n\n{self._sheet(sheet)}"
            await send_rpg_text(self.sink, chat_id, text)
            return text

    async def submit_action(self, chat_id: int, message_id: int, user_id: int, action_text: str) -> bool:
        record = self.rpg_storage.get_session(chat_id)
        if record is None or not record.is_active:
            await self.sink.send_text(chat_id, "No active RPG. Start one with /rpg_start [world]")
            return False
        state = record.state
        if user_id not in state.players:
            dead = next((x for x in state.graveyard if x.user_id == user_id), None)
            text = (f"☠️ {dead.char_name} is dead ({dead.epitaph}). Roll a new survivor with /rpg_enter <description>"
                    if dead is not None else "Join the adventure with /rpg_enter <description> first")
            await self.sink.send_text(chat_id, text)
            return False
        if not action_text.strip():
            await self.sink.send_text(chat_id, "Usage: /act <what your character does>")
            return False
        action = PendingAction(user_id, message_id, action_text.strip(), self.clock.now())
        self.pending_actions[user_id] = action
        if message_id > 0:
            await send_rpg_reaction(self.sink, chat_id, message_id)
        if len(state.players) >= 2 and set(state.players).issubset(self.pending_actions):
            self._cancel_timer(chat_id)
            await self.flush_turn(chat_id)
        elif chat_id not in self._timers:
            self.window_due_at = self.clock.now() + self.config.action_window_seconds
            self._timers[chat_id] = asyncio.create_task(self._timer_loop(chat_id))
        return True

    async def flush_turn(self, chat_id: int) -> str | None:
        self._cancel_timer(chat_id)
        lock = self._locks.setdefault(chat_id, asyncio.Lock())
        async with lock:
            record = self.rpg_storage.get_session(chat_id)
            if record is None or not record.is_active:
                self.pending_actions, self.window_due_at = {}, None
                return None
            state = record.state
            snapshot = sorted(
                (x for x in self.pending_actions.values() if x.user_id in state.players),
                key=lambda x: x.queued_at,
            )
            if not snapshot:
                self.window_due_at = None
                return None
            rolls = []
            for action in snapshot:
                player = state.players[action.user_id]
                value = self._rng.randint(1, 20)
                rolls.append(ActionRoll(
                    user_id=action.user_id, char_name=player.char_name,
                    display_name=player.display_name, location_id=player.location_id,
                    action_text=action.action_text, d20=value, outcome_tier=classify_d20(value),
                ))
            try:
                result = await self.llm.resolve_turn(state, rolls)
            except RpgLLMError:
                self.window_due_at = None
                await send_rpg_text(self.sink, chat_id, "🎲 The DM spilled coffee (LLM error) — "
                                    "your actions are still queued; send /act or /rpg_flush to retry")
                return None
            for action in snapshot:
                if self.pending_actions.get(action.user_id) is action:
                    self.pending_actions.pop(action.user_id, None)
            self.window_due_at = None
            new_state = apply_state_patch(state, result.patch)
            self.rpg_storage.save_session(chat_id, new_state, now=self.clock.now())
            await self.sink.send_typing(chat_id)
            narration = result.narration.strip()
            delay = min(self.config.typing_delay_max_seconds, max(0.1, len(narration) * 0.01))
            await self.clock.sleep(delay)
            text = f"{narration}\n\n{format_turn_footer(new_state)}"
            await send_rpg_text(self.sink, chat_id, text)
            return text

    def get_status_message(self, chat_id: int) -> str:
        record = self.rpg_storage.get_session(chat_id)
        if record is None or not record.is_active:
            return "No active RPG."
        remaining = max(0.0, self.window_due_at - self.clock.now()) if self.window_due_at is not None else None
        return format_rpg_status(record.state, pending_user_ids=self.pending_actions.keys(),
                                 seconds_remaining=remaining)

    def get_lore_message(self, chat_id: int) -> str:
        record = self.rpg_storage.get_session(chat_id)
        return "No active RPG." if record is None or not record.is_active else format_rpg_lore(record.state)

    async def aclose(self) -> None:
        tasks = list(self._timers.values())
        self._timers.clear()
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
