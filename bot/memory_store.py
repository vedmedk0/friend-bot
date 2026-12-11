import math
import sqlite3

from bot.contracts import IncomingMessage, MemoryItem, PersonaConfig, StanceRecord
from bot.text_match import build_fts_query, fold_text, phrase_matches


def sanitize_fts_query(raw: str | None) -> str:
    return build_fts_query(raw)


class MemoryStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript("""
CREATE TABLE IF NOT EXISTS digests(chat_id INTEGER PRIMARY KEY, weekly_digest TEXT NOT NULL DEFAULT '', monthly_lore TEXT NOT NULL DEFAULT '', last_reflected_at REAL NOT NULL DEFAULT 0.0);
CREATE TABLE IF NOT EXISTS stances(chat_id INTEGER NOT NULL, persona_slug TEXT NOT NULL, entity TEXT NOT NULL, entity_type TEXT NOT NULL DEFAULT 'topic', affinity REAL NOT NULL DEFAULT 0.0, opinion TEXT NOT NULL, flexibility REAL NOT NULL DEFAULT 0.5, updated_at REAL NOT NULL DEFAULT 0.0, PRIMARY KEY(chat_id,persona_slug,entity));
CREATE TABLE IF NOT EXISTS memories(id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, text TEXT NOT NULL, salience REAL NOT NULL DEFAULT 5.0, peak_salience REAL NOT NULL DEFAULT 5.0, created_at REAL NOT NULL, last_recalled_at REAL NOT NULL, last_decayed_at REAL NOT NULL DEFAULT 0.0, recall_count INTEGER NOT NULL DEFAULT 0);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(text, chat_id UNINDEXED);
""")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_chat ON memories(chat_id)")

    def get_digests(self, chat_id: int) -> tuple[str, str, float]:
        row = self._conn.execute("SELECT * FROM digests WHERE chat_id=?", (chat_id,)).fetchone()
        return ("", "", 0.0) if row is None else (row["weekly_digest"], row["monthly_lore"], float(row["last_reflected_at"]))

    def save_digests(self, chat_id: int, *, weekly_digest: str, monthly_lore: str | None = None, reflected_at: float) -> None:
        if monthly_lore is None:
            self._conn.execute("INSERT INTO digests(chat_id,weekly_digest,last_reflected_at) VALUES(?,?,?) ON CONFLICT(chat_id) DO UPDATE SET weekly_digest=excluded.weekly_digest,last_reflected_at=excluded.last_reflected_at", (chat_id, weekly_digest, reflected_at))
        else:
            self._conn.execute("INSERT INTO digests(chat_id,weekly_digest,monthly_lore,last_reflected_at) VALUES(?,?,?,?) ON CONFLICT(chat_id) DO UPDATE SET weekly_digest=excluded.weekly_digest,monthly_lore=excluded.monthly_lore,last_reflected_at=excluded.last_reflected_at", (chat_id, weekly_digest, monthly_lore, reflected_at))
        self._conn.commit()

    def seed_initial_stances(self, chat_id: int, persona: PersonaConfig, now: float) -> None:
        for entity, opinion in persona.initial_stances.items():
            key = entity.strip().lower().lstrip("@")
            self._conn.execute("INSERT OR IGNORE INTO stances(chat_id,persona_slug,entity,entity_type,affinity,opinion,flexibility,updated_at) VALUES(?,?,?, 'topic',0.0,?,0.5,?)", (chat_id, persona.slug, key, opinion, now))
        self._conn.commit()

    def apply_stance_update(self, chat_id: int, persona_slug: str, update: StanceRecord, now: float) -> StanceRecord:
        key = update.entity.strip().lower().lstrip("@")
        row = self._conn.execute("SELECT affinity,flexibility,opinion FROM stances WHERE chat_id=? AND persona_slug=? AND entity=?", (chat_id, persona_slug, key)).fetchone()
        if row is None:
            affinity = round(update.affinity, 3)
            opinion = update.opinion
        else:
            old_affinity, flexibility = float(row["affinity"]), float(row["flexibility"])
            affinity = round(max(-1.0, min(1.0, old_affinity + flexibility * (update.affinity - old_affinity))), 3)
            old_opinion = str(row["opinion"])
            opinion = update.opinion if abs(update.affinity - old_affinity) >= 0.1 or flexibility >= 0.3 or old_affinity * update.affinity >= 0 else old_opinion
        result = StanceRecord(entity=key, entity_type=update.entity_type, affinity=affinity, opinion=opinion, flexibility=update.flexibility)
        self._conn.execute("INSERT INTO stances(chat_id,persona_slug,entity,entity_type,affinity,opinion,flexibility,updated_at) VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(chat_id,persona_slug,entity) DO UPDATE SET entity_type=excluded.entity_type,affinity=excluded.affinity,opinion=excluded.opinion,flexibility=excluded.flexibility,updated_at=excluded.updated_at", (chat_id, persona_slug, key, result.entity_type, result.affinity, result.opinion, result.flexibility, now))
        self._conn.commit()
        return result

    def get_all_stances(self, chat_id: int, persona_slug: str) -> list[StanceRecord]:
        rows = self._conn.execute("SELECT entity,entity_type,affinity,opinion,flexibility FROM stances WHERE chat_id=? AND persona_slug=? ORDER BY ABS(affinity) DESC,entity ASC", (chat_id, persona_slug)).fetchall()
        return [StanceRecord.model_validate(dict(row)) for row in rows]

    def get_relevant_stances(
        self,
        chat_id: int,
        persona_slug: str,
        recent_messages: list[IncomingMessage],
        limit: int = 8,
        human_window: int = 8,
    ) -> list[StanceRecord]:
        human_messages = [
            m for m in recent_messages
            if not m.is_from_bot and not m.is_external_bot
        ][-human_window:]
        if not human_messages:
            return []

        placeholders = {
            "[photo]", "[voice]", "[voice message]", "[audio]",
            "[video]", "[video message]", "[gif]",
        }

        def match_inputs(messages: list[IncomingMessage]) -> tuple[str, set[str]]:
            chunks: list[str] = []
            speakers: set[str] = set()
            for msg in messages:
                if msg.text.strip().lower() not in placeholders:
                    chunks.append(msg.text.lower())
                if msg.media_transcript:
                    chunks.append(msg.media_transcript.lower())
                if msg.image_summary:
                    chunks.append(msg.image_summary.lower())
                speakers.update(
                    fold_text(value).lstrip("@")
                    for value in (
                        msg.username,
                        msg.display_name,
                        msg.display_name.split()[0] if msg.display_name.split() else "",
                    )
                    if value
                )
            return fold_text(" ".join(chunks)), speakers

        folded_text, speakers = match_inputs(human_messages)
        recent_text, recent_speakers = match_inputs(human_messages[-2:])
        all_stances = self.get_all_stances(chat_id, persona_slug)
        matched: list[StanceRecord] = []
        recent_entities: set[str] = set()
        for stance in all_stances:
            entity = fold_text(stance.entity)
            is_match = entity in speakers or phrase_matches(
                folded_text, stance.entity,
                min_stem=2 if stance.entity_type == "user" else 3,
                prefolded=True,
            )
            if not is_match:
                continue
            matched.append(stance)
            if entity in recent_speakers or phrase_matches(
                recent_text, stance.entity,
                min_stem=2 if stance.entity_type == "user" else 3,
                prefolded=True,
            ):
                recent_entities.add(stance.entity)
        matched.sort(
            key=lambda stance: (
                stance.entity not in recent_entities,
                -abs(stance.affinity),
            )
        )
        return matched[:limit]

    def add_memory(self, chat_id: int, text: str, *, salience: float = 5.0, now: float) -> MemoryItem:
        salience = max(0.0, min(10.0, salience))
        norm = " ".join(text.lower().split())
        existing = self._conn.execute("SELECT id,salience,peak_salience,created_at,recall_count FROM memories WHERE chat_id=? AND lower(replace(text, '[fuzzy] ', ''))=?", (chat_id, norm)).fetchone()
        if existing is not None:
            memory_id = int(existing["id"])
            updated_salience = max(float(existing["salience"]), salience)
            self._conn.execute("UPDATE memories SET text=?,salience=MAX(salience,?),peak_salience=MAX(peak_salience,?),last_recalled_at=? WHERE id=?", (text, salience, salience, now, memory_id))
            self._conn.execute("UPDATE memories_fts SET text=? WHERE rowid=?", (text, memory_id))
            self._conn.commit()
            return MemoryItem(
                id=memory_id,
                text=text,
                salience=updated_salience,
                created_at=float(existing["created_at"]),
                last_recalled_at=now,
                recall_count=int(existing["recall_count"]),
            )
        cursor = self._conn.execute("INSERT INTO memories(chat_id,text,salience,peak_salience,created_at,last_recalled_at,last_decayed_at,recall_count) VALUES(?,?,?,?,?,?,?,0)", (chat_id, text, salience, salience, now, now, now))
        rowid = int(cursor.lastrowid)
        self._conn.execute("INSERT INTO memories_fts(rowid,text,chat_id) VALUES(?,?,?)", (rowid, text, str(chat_id)))
        self._conn.commit()
        return MemoryItem(id=rowid, text=text, salience=salience, created_at=now, last_recalled_at=now, recall_count=0)

    def replace_memory(self, chat_id: int, memory_id: int, text: str, *, salience: float = 5.0, now: float) -> MemoryItem:
        row = self._conn.execute("SELECT id,peak_salience,created_at,recall_count FROM memories WHERE id=? AND chat_id=?", (memory_id, chat_id)).fetchone()
        if row is None:
            return self.add_memory(chat_id, text, salience=salience, now=now)
        salience = max(0.0, min(10.0, salience))
        self._conn.execute("UPDATE memories SET text=?,salience=?,peak_salience=MAX(peak_salience,?),last_recalled_at=?,last_decayed_at=? WHERE id=?", (text, salience, salience, now, now, memory_id))
        self._conn.execute("UPDATE memories_fts SET text=? WHERE rowid=?", (text, memory_id))
        self._conn.commit()
        return MemoryItem(
            id=int(row["id"]),
            text=text,
            salience=salience,
            created_at=float(row["created_at"]),
            last_recalled_at=now,
            recall_count=int(row["recall_count"]),
        )

    def get_all_memories(self, chat_id: int) -> list[MemoryItem]:
        rows = self._conn.execute("SELECT id,text,salience,created_at,last_recalled_at,recall_count FROM memories WHERE chat_id=? ORDER BY id ASC", (chat_id,)).fetchall()
        return [MemoryItem.model_validate(dict(row)) for row in rows]

    def recall_memories(self, chat_id: int, query: str | None, *, now: float, limit: int = 8, touch: bool = True) -> list[MemoryItem]:
        fts_q = sanitize_fts_query(query)
        if not fts_q:
            return []
        sql = "SELECT m.id,m.text,m.salience,m.created_at,m.last_recalled_at,m.recall_count FROM memories_fts f JOIN memories m ON m.id=f.rowid WHERE f.memories_fts MATCH ? AND m.chat_id=? ORDER BY ((-bm25(memories_fts)*4.0)+(m.salience*0.25)) DESC,m.id DESC LIMIT ?"
        rows = self._conn.execute(sql, (fts_q, chat_id, limit)).fetchall()
        if touch and rows:
            for row in rows:
                self._conn.execute("UPDATE memories SET recall_count=recall_count+1,last_recalled_at=?,salience=MIN(10.0,salience+0.3),peak_salience=MAX(peak_salience,MIN(10.0,salience+0.3)) WHERE id=?", (now, row["id"]))
            self._conn.commit()
            return [MemoryItem(id=row["id"], text=row["text"], salience=min(10.0, float(row["salience"]) + 0.3), created_at=float(row["created_at"]), last_recalled_at=now, recall_count=int(row["recall_count"]) + 1) for row in rows]
        return [MemoryItem.model_validate(dict(row)) for row in rows]

    def decay_memories(self, chat_id: int, now: float, *, delete_below: float = 1.5, blur_below: float = 3.0) -> tuple[int, int]:
        deleted = blurred = 0
        rows = self._conn.execute("SELECT * FROM memories WHERE chat_id=?", (chat_id,)).fetchall()
        for row in rows:
            anchor = max(float(row["last_recalled_at"]), float(row["last_decayed_at"]))
            days_idle = max(0.0, (now - anchor) / 86400.0)
            if days_idle <= 0:
                continue
            half_life = 14.0 * (1.0 + 0.5 * int(row["recall_count"]))
            salience = round(float(row["salience"]) * math.exp(-(math.log(2.0) / half_life) * days_idle), 3)
            if float(row["peak_salience"]) >= 8.5 and int(row["recall_count"]) >= 3:
                salience = max(5.0, salience)
            if salience < delete_below:
                self._conn.execute("DELETE FROM memories WHERE id=?", (row["id"],))
                self._conn.execute("DELETE FROM memories_fts WHERE rowid=?", (row["id"],))
                deleted += 1
            elif salience < blur_below:
                text = str(row["text"])
                if not text.startswith("[fuzzy] "):
                    text = "[fuzzy] " + text
                    blurred += 1
                self._conn.execute("UPDATE memories SET text=?,salience=?,last_decayed_at=? WHERE id=?", (text, salience, now, row["id"]))
                self._conn.execute("UPDATE memories_fts SET text=? WHERE rowid=?", (text, row["id"]))
            else:
                self._conn.execute("UPDATE memories SET salience=?,last_decayed_at=? WHERE id=?", (salience, now, row["id"]))
        self._conn.commit()
        return deleted, blurred

    def clear_chat_state(self, chat_id: int, *, persona_slug: str | None = None, shared_lore: bool = False) -> None:
        if persona_slug:
            self._conn.execute("DELETE FROM stances WHERE chat_id=? AND persona_slug=?", (chat_id, persona_slug))
        if shared_lore:
            self._conn.execute("DELETE FROM memories_fts WHERE rowid IN (SELECT id FROM memories WHERE chat_id=?)", (chat_id,))
            self._conn.execute("DELETE FROM memories WHERE chat_id=?", (chat_id,))
            self._conn.execute("DELETE FROM digests WHERE chat_id=?", (chat_id,))
        self._conn.commit()
