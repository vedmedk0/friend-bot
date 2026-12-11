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


def test_storage_preserves_forwarding_and_bot_fields() -> None:
    storage = SQLiteStorage(":memory:")
    message = make_message(10, 1, "forwarded", 100.0).model_copy(
        update={"is_from_bot": True, "forwarded_from": "Alice"}
    )

    assert storage.save_message(message)
    loaded = storage.get_message_by_id(10, 1)
    assert loaded is not None
    assert loaded.is_from_bot is True
    assert loaded.forwarded_from == "Alice"
    storage.close()


def test_get_messages_since_returns_most_recent_limit_in_order() -> None:
    storage = SQLiteStorage(":memory:")
    for message_id in range(1, 306):
        storage.save_message(make_message(10, message_id, str(message_id), float(message_id)))

    messages = storage.get_messages_since(10, 0.0, limit=300)
    assert [message.message_id for message in messages] == list(range(6, 306))
    assert storage.get_messages_since(10, 0.0, limit=0) == []
    storage.close()


def test_negative_message_ids_and_known_chats() -> None:
    storage = SQLiteStorage(":memory:")
    for expected in (-1, -2, -3):
        message = make_message(10, storage.next_negative_message_id(10), str(expected), 1.0)
        assert message.message_id == expected
        assert storage.save_message(message)

    storage.save_message(make_message(2, 1, "other chat", 1.0))
    assert storage.get_known_chat_ids() == [2, 10]
    storage.close()
