import sqlite3
from pathlib import Path

from bot.contracts import IncomingMessage


class SQLiteStorage:
    def __init__(self, db_path: Path | str) -> None:
        memory = str(db_path) == ":memory:"
        target = ":memory:" if memory else str(Path(db_path))
        if not memory:
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(target, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                message_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                username TEXT NOT NULL,
                display_name TEXT NOT NULL,
                text TEXT NOT NULL,
                timestamp REAL NOT NULL,
                reply_to_message_id INTEGER,
                is_bot_mentioned INTEGER NOT NULL DEFAULT 0,
                is_reply_to_bot INTEGER NOT NULL DEFAULT 0,
                is_from_bot INTEGER NOT NULL DEFAULT 0,
                UNIQUE(chat_id, message_id)
            )
            """
        )
        self._conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_messages_chat_ts
                ON messages(chat_id, timestamp DESC, id DESC)
            """
        )
        self._conn.commit()

    def save_message(
        self, msg: IncomingMessage, *, is_from_bot: bool = False
    ) -> bool:
        cursor = self._conn.execute(
            """
            INSERT OR IGNORE INTO messages (
                chat_id, message_id, user_id, username, display_name, text,
                timestamp, reply_to_message_id, is_bot_mentioned,
                is_reply_to_bot, is_from_bot
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                msg.chat_id,
                msg.message_id,
                msg.user_id,
                msg.username,
                msg.display_name,
                msg.text,
                msg.timestamp,
                msg.reply_to_message_id,
                int(bool(msg.is_bot_mentioned)),
                int(bool(msg.is_reply_to_bot)),
                int(bool(is_from_bot)),
            ),
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def get_recent_messages(
        self, chat_id: int, limit: int = 20
    ) -> list[IncomingMessage]:
        if limit <= 0:
            return []
        rows = self._conn.execute(
            """
            SELECT * FROM messages
            WHERE chat_id = ?
            ORDER BY timestamp DESC, id DESC
            LIMIT ?
            """,
            (chat_id, limit),
        ).fetchall()
        messages = [self._map_row(row) for row in reversed(rows)]
        return messages

    def _map_row(self, row: sqlite3.Row) -> IncomingMessage:
        return IncomingMessage(
            chat_id=row["chat_id"],
            message_id=row["message_id"],
            user_id=row["user_id"],
            username=row["username"],
            display_name=row["display_name"],
            text=row["text"],
            timestamp=row["timestamp"],
            reply_to_message_id=row["reply_to_message_id"],
            is_bot_mentioned=bool(row["is_bot_mentioned"]),
            is_reply_to_bot=bool(row["is_reply_to_bot"]),
        )

    def is_bot_message(self, chat_id: int, message_id: int) -> bool:
        row = self._conn.execute(
            """
            SELECT 1 FROM messages
            WHERE chat_id = ? AND message_id = ? AND is_from_bot = 1
            """,
            (chat_id, message_id),
        ).fetchone()
        return row is not None

    def count_messages(self, chat_id: int) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS count FROM messages WHERE chat_id = ?",
            (chat_id,),
        ).fetchone()
        return int(row["count"])

    def next_synthetic_message_id(self, chat_id: int) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(message_id), 0) + 1 AS next_id "
            "FROM messages WHERE chat_id = ?",
            (chat_id,),
        ).fetchone()
        return int(row["next_id"])

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower()

    def close(self) -> None:
        self._conn.close()
