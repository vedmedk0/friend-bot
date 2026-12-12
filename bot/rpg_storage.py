import math
import sqlite3
from collections.abc import Collection
from dataclasses import dataclass

from bot.rpg_contracts import RpgWorldState


@dataclass(frozen=True)
class RpgSessionRecord:
    chat_id: int
    state: RpgWorldState
    is_active: bool
    created_by: int
    created_at: float
    updated_at: float
class RpgStorage:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS rpg_sessions("
            "chat_id INTEGER PRIMARY KEY,"
            "state_json TEXT NOT NULL,"
            "is_active INTEGER NOT NULL DEFAULT 1,"
            "created_by INTEGER NOT NULL DEFAULT 0,"
            "created_at REAL NOT NULL,"
            "updated_at REAL NOT NULL)"
        )
        self._conn.commit()
    def get_session(self, chat_id: int) -> RpgSessionRecord | None:
        row = self._conn.execute(
            "SELECT * FROM rpg_sessions WHERE chat_id=?", (chat_id,)
        ).fetchone()
        if row is None:
            return None
        return RpgSessionRecord(
            chat_id=int(row["chat_id"]),
            state=RpgWorldState.model_validate_json(row["state_json"]),
            is_active=bool(row["is_active"]),
            created_by=int(row["created_by"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def save_session(
        self,
        chat_id: int,
        state: RpgWorldState,
        *,
        now: float,
        created_by: int | None = None,
        is_active: bool = True,
        reset: bool = False,
    ) -> None:
        existing = self._conn.execute(
            "SELECT created_by,created_at FROM rpg_sessions WHERE chat_id=?", (chat_id,)
        ).fetchone()
        if existing is None or reset:
            original_created_by = 0 if created_by is None else created_by
            original_created_at = now
        else:
            original_created_by = int(existing["created_by"])
            original_created_at = float(existing["created_at"])

        self._conn.execute(
            "INSERT INTO rpg_sessions("
            "chat_id,state_json,is_active,created_by,created_at,updated_at"
            ") VALUES(?,?,?,?,?,?) "
            "ON CONFLICT(chat_id) DO UPDATE SET "
            "state_json=excluded.state_json,is_active=excluded.is_active,"
            "created_by=excluded.created_by,created_at=excluded.created_at,"
            "updated_at=excluded.updated_at",
            (
                chat_id,
                state.model_dump_json(),
                int(is_active),
                original_created_by,
                original_created_at,
                now,
            ),
        )
        self._conn.commit()
    def end_session(self, chat_id: int, *, now: float) -> bool:
        cursor = self._conn.execute(
            "UPDATE rpg_sessions SET is_active=0,updated_at=? WHERE chat_id=?",
            (now, chat_id),
        )
        self._conn.commit()
        return cursor.rowcount > 0
def _doom_bar(current: int, maximum: int) -> str:
    max_value = max(1, maximum)
    filled = max(0, min(max_value, current))
    return "[" + ("■" * filled) + ("□" * (max_value - filled)) + "]"
def _exit_label(state: RpgWorldState, exit_id: str) -> str:
    destination = state.locations.get(exit_id)
    if destination is None:
        return exit_id
    return f"{destination.name} ({destination.id})" if destination.name != exit_id else exit_id
def _limit(text: str) -> str:
    if len(text) <= 3500:
        return text
    return text[:3497].rstrip() + "..."
def _player_identity(display_name: str, username: str) -> str:
    return f"@{username}" if username else display_name
def format_rpg_status(
    state: RpgWorldState,
    *,
    pending_user_ids: Collection[int] = (),
    seconds_remaining: float | None = None,
) -> str:
    pending = set(pending_user_ids)
    lines = [
        f"🎲 {state.setting_title}",
        f"Chapter {state.chapter} • Turn {state.turn_number}",
        f"🎯 Predicament: {state.chapter_goal}",
        (
            f"{_doom_bar(state.doom_clock, state.doom_max)} "
            f"{state.doom_clock}/{state.doom_max} -> {state.doom_consequence}"
        ),
        f"🔥 Heat: {state.heat}/10",
        "",
    ]
    for location in state.locations.values():
        tags = f" [{', '.join(location.tags)}]" if location.tags else ""
        exits = ", ".join(_exit_label(state, exit_id) for exit_id in location.exits) or "(none)"
        lines.append(f"📍 {location.name}{tags}")
        lines.append(f"  Exits: {exits}")
        players = [p for p in state.players.values() if p.location_id == location.id]
        for player in players:
            details = [player.condition]
            details.extend(player.status_tags)
            bag = ", ".join(player.inventory) if player.inventory else "empty"
            queued = " [queued]" if player.user_id in pending else ""
            lines.append(
                f"  🧍 {player.char_name} "
                f"({_player_identity(player.display_name, player.username)}) "
                f"[{', '.join(details)}] | Bag: {bag}{queued}"
            )
        entities = [e for e in state.entities.values() if e.location_id == location.id]
        for entity in entities:
            tags_text = f" [{', '.join(entity.tags)}]" if entity.tags else ""
            lines.append(f"  👾 {entity.name}{tags_text} — {entity.state}")
    if not state.players:
        lines.extend([
            "",
            "No survivors in the world yet — join with /rpg_enter <character>",
        ])
    lines.append("")
    footer = f"⏳ Pending actions: {len(pending)}"
    if seconds_remaining is not None:
        seconds = max(0, math.ceil(seconds_remaining))
        footer += f" • Resolving in {seconds}s"
    lines.append(footer)
    return _limit("\n".join(lines).strip())
def format_rpg_lore(state: RpgWorldState) -> str:
    lines = [
        f"📜 {state.setting_title}",
        f"⚖️ Setting rules: {state.setting_rules}",
        "",
        "📚 World facts:",
    ]
    if state.world_facts:
        lines.extend(
            f"{index}. {fact}"
            for index, fact in enumerate(state.world_facts, start=1)
        )
    else:
        lines.append("(none yet)")

    lines.extend(["", "🕯️ Recent beats:"])
    if state.recent_beats:
        lines.extend(f"• {beat}" for beat in state.recent_beats[-3:])
    else:
        lines.append("(none yet)")

    lines.extend(["", "⚰️ Graveyard:"])
    if state.graveyard:
        lines.extend(
            (
                f"{dead.char_name} "
                f"({_player_identity(dead.display_name, dead.username)}) — "
                f"Ch.{dead.chapter_died}: {dead.epitaph}"
            )
            for dead in state.graveyard
        )
    else:
        lines.append("(no casualties yet)")
    return _limit("\n".join(lines).strip())
def format_turn_footer(state: RpgWorldState) -> str:
    return (
        f"📖 Ch.{state.chapter} | ⏳ Doom {state.doom_clock}/{state.doom_max} "
        f"| 🔥 Heat {state.heat}/10 | 🧍 {len(state.players)} alive"
    )
