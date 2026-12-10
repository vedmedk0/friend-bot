from pathlib import Path

from bot.contracts import IncomingMessage
from bot.storage import SQLiteStorage


def make_message(chat_id: int, message_id: int, text: str, timestamp: float) -> IncomingMessage:
    return IncomingMessage(
        chat_id=chat_id,
        message_id=message_id,
        user_id=100,
        username="alex",
        display_name="Alex",
        text=text,
        timestamp=timestamp,
    )


def test_sqlite_storage(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "test.db")
    assert storage.journal_mode() == "wal"
    storage.save_message(make_message(-1, 3, "third", 300.0))
    storage.save_message(make_message(-1, 1, "first", 100.0))
    storage.save_message(make_message(-1, 2, "second", 200.0))

    assert storage.count_messages(-1) == 3
    recent = storage.get_recent_messages(-1, 2)
    assert [msg.text for msg in recent] == ["second", "third"]
    assert storage.save_message(make_message(-1, 3, "third", 300.0)) is False
    assert storage.count_messages(-1) == 3

    bot_msg = make_message(-1, 4, "bot", 400.0)
    assert storage.save_message(bot_msg, is_from_bot=True) is True
    assert storage.is_bot_message(-1, 4) is True
    assert storage.is_bot_message(-1, 3) is False
    assert storage.next_synthetic_message_id(-1) == 5
    storage.close()
