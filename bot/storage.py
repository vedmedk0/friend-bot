import sqlite3
from pathlib import Path

from bot.contracts import IncomingMessage

PIKCHA_TTL_SECONDS: float = 7 * 24 * 60 * 60


class SQLiteStorage:
    def __init__(self, db_path: Path | str) -> None:
        memory = str(db_path) == ":memory:"
        target = ":memory:" if memory else str(Path(db_path))
        if not memory:
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(target, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS messages("
            "id INTEGER PRIMARY KEY AUTOINCREMENT,chat_id INTEGER NOT NULL,"
            "message_id INTEGER NOT NULL,user_id INTEGER NOT NULL,"
            "username TEXT NOT NULL,display_name TEXT NOT NULL,text TEXT NOT NULL,"
            "timestamp REAL NOT NULL,reply_to_message_id INTEGER,"
            "is_bot_mentioned INTEGER NOT NULL DEFAULT 0,"
            "is_reply_to_bot INTEGER NOT NULL DEFAULT 0,"
            "is_from_bot INTEGER NOT NULL DEFAULT 0,"
            "is_external_bot INTEGER NOT NULL DEFAULT 0,"
            "forwarded_from TEXT,"
            "photo_file_id TEXT,image_summary TEXT,"
            "media_kind TEXT,media_file_id TEXT,media_duration INTEGER,"
            "media_format TEXT,media_transcript TEXT,"
            "UNIQUE(chat_id,message_id))"
        )
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS pikcha_queries("
            "query_key TEXT PRIMARY KEY,count INTEGER NOT NULL,"
            "updated_at REAL NOT NULL)"
        )
        columns = {row["name"] for row in self._conn.execute("PRAGMA table_info(messages)")}
        migrations = {
            "photo_file_id": "TEXT", "image_summary": "TEXT",
            "media_kind": "TEXT", "media_file_id": "TEXT",
            "media_duration": "INTEGER", "media_format": "TEXT",
            "media_transcript": "TEXT",
            "is_external_bot": "INTEGER NOT NULL DEFAULT 0",
        }
        for name, sql_type in migrations.items():
            if name not in columns:
                self._conn.execute(f"ALTER TABLE messages ADD COLUMN {name} {sql_type}")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_chat_ts "
            "ON messages(chat_id, timestamp DESC, id DESC)"
        )
        self._conn.commit()

    @staticmethod
    def _normalize_pikcha_key(query: str) -> str:
        return " ".join(query.strip().lower().split())

    def peek_pikcha_count(
        self, query: str, now: float, ttl_seconds: float = PIKCHA_TTL_SECONDS
    ) -> int:
        key = self._normalize_pikcha_key(query)
        if not key:
            return 1
        row = self._conn.execute(
            "SELECT count, updated_at FROM pikcha_queries WHERE query_key = ?", (key,)
        ).fetchone()
        if row is None or now - float(row["updated_at"]) >= ttl_seconds:
            return 1
        return int(row["count"]) + 1

    def commit_pikcha_count(
        self, query: str, count: int, now: float, ttl_seconds: float = PIKCHA_TTL_SECONDS
    ) -> None:
        key = self._normalize_pikcha_key(query)
        if not key:
            return
        self._conn.execute(
            "DELETE FROM pikcha_queries WHERE updated_at <= ?", (now - ttl_seconds,)
        )
        self._conn.execute(
            "INSERT OR REPLACE INTO pikcha_queries (query_key, count, updated_at) "
            "VALUES (?, ?, ?)",
            (key, int(count), float(now)),
        )
        self._conn.commit()

    def save_message(self, msg: IncomingMessage, *, is_from_bot: bool = False) -> bool:
        cursor = self._conn.execute(
            "INSERT OR IGNORE INTO messages (chat_id,message_id,user_id,username,"
            "display_name,text,timestamp,reply_to_message_id,is_bot_mentioned,"
            "is_reply_to_bot,is_from_bot,is_external_bot,forwarded_from,photo_file_id,image_summary,"
            "media_kind,media_file_id,media_duration,media_format,media_transcript) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (msg.chat_id, msg.message_id, msg.user_id, msg.username, msg.display_name,
             msg.text, msg.timestamp, msg.reply_to_message_id,
             int(msg.is_bot_mentioned), int(msg.is_reply_to_bot),
             int(is_from_bot or msg.is_from_bot), int(msg.is_external_bot),
             msg.forwarded_from,
             msg.photo_file_id, msg.image_summary,
             msg.media_kind, msg.media_file_id, msg.media_duration,
             msg.media_format, msg.media_transcript),
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def get_recent_messages(self, chat_id: int, limit: int = 40) -> list[IncomingMessage]:
        if limit <= 0:
            return []
        rows = self._conn.execute(
            "SELECT * FROM messages WHERE chat_id=? "
            "ORDER BY timestamp DESC,id DESC LIMIT ?", (chat_id, limit)
        ).fetchall()
        return [self._map_row(row) for row in reversed(rows)]

    def get_messages_since(
        self, chat_id: int, since_ts: float, limit: int = 600
    ) -> list[IncomingMessage]:
        if limit <= 0:
            return []
        rows = self._conn.execute(
            "SELECT * FROM messages WHERE chat_id=? AND timestamp>? "
            "ORDER BY timestamp DESC,id DESC LIMIT ?", (chat_id, since_ts, limit)
        ).fetchall()
        return [self._map_row(row) for row in reversed(rows)]

    def get_last_message_info(self, chat_id: int) -> tuple[float, bool] | None:
        row = self._conn.execute(
            "SELECT timestamp,is_from_bot FROM messages WHERE chat_id=? "
            "ORDER BY timestamp DESC,id DESC LIMIT 1", (chat_id,)
        ).fetchone()
        return None if row is None else (float(row["timestamp"]), bool(row["is_from_bot"]))

    def get_last_bot_message_ts(self, chat_id: int) -> float | None:
        row = self._conn.execute(
            "SELECT timestamp FROM messages "
            "WHERE chat_id=? AND is_from_bot=1 "
            "ORDER BY timestamp DESC,id DESC LIMIT 1",
            (chat_id,),
        ).fetchone()
        return None if row is None else float(row["timestamp"])

    def _map_row(self, row: sqlite3.Row) -> IncomingMessage:
        return IncomingMessage(
            chat_id=row["chat_id"], message_id=row["message_id"],
            user_id=row["user_id"], username=row["username"],
            display_name=row["display_name"], text=row["text"],
            timestamp=row["timestamp"], reply_to_message_id=row["reply_to_message_id"],
            is_bot_mentioned=bool(row["is_bot_mentioned"]),
            is_reply_to_bot=bool(row["is_reply_to_bot"]),
            is_from_bot=bool(row["is_from_bot"]),
            is_external_bot=bool(row["is_external_bot"]),
            forwarded_from=row["forwarded_from"],
            photo_file_id=row["photo_file_id"], image_summary=row["image_summary"],
            media_kind=row["media_kind"], media_file_id=row["media_file_id"],
            media_duration=row["media_duration"], media_format=row["media_format"],
            media_transcript=row["media_transcript"],
        )

    def get_message_by_id(self, chat_id: int, message_id: int) -> IncomingMessage | None:
        row = self._conn.execute(
            "SELECT * FROM messages WHERE chat_id=? AND message_id=?",
            (chat_id, message_id),
        ).fetchone()
        return self._map_row(row) if row is not None else None

    def update_image_summary(self, chat_id: int, message_id: int, summary: str) -> bool:
        cleaned = summary.strip()[:400]
        if not cleaned:
            return False
        cursor = self._conn.execute(
            "UPDATE messages SET image_summary=? WHERE chat_id=? AND message_id=?",
            (cleaned, chat_id, message_id),
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def update_media_transcript(self, chat_id: int, message_id: int, transcript: str) -> bool:
        cleaned = transcript.strip()[:1200]
        if not cleaned:
            return False
        cursor = self._conn.execute(
            "UPDATE messages SET media_transcript=? WHERE chat_id=? AND message_id=?",
            (cleaned, chat_id, message_id),
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def is_bot_message(self, chat_id: int, message_id: int) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM messages WHERE chat_id=? AND message_id=? AND is_from_bot=1",
            (chat_id, message_id),
        ).fetchone()
        return row is not None

    def count_messages(self, chat_id: int) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS count FROM messages WHERE chat_id=?", (chat_id,)
        ).fetchone()
        return int(row["count"])

    def next_synthetic_message_id(self, chat_id: int) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(message_id),0)+1 AS next_id "
            "FROM messages WHERE chat_id=?", (chat_id,)
        ).fetchone()
        return int(row["next_id"])

    def next_negative_message_id(self, chat_id: int) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MIN(message_id), 0) AS min_id FROM messages WHERE chat_id=?",
            (chat_id,),
        ).fetchone()
        min_id = int(row["min_id"])
        return (min_id - 1) if min_id < 0 else -1

    def get_known_chat_ids(self) -> list[int]:
        rows = self._conn.execute(
            "SELECT DISTINCT chat_id FROM messages ORDER BY chat_id ASC"
        ).fetchall()
        return [int(row["chat_id"]) for row in rows]

    @property
    def conn(self) -> sqlite3.Connection:
        return self._conn

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode").fetchone()
        return str(row[0]).lower()

    def close(self) -> None:
        self._conn.close()
