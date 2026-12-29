from bot.storage import PIKCHA_TTL_SECONDS, SQLiteStorage


def test_pikcha_count_increments_after_commits() -> None:
    storage = SQLiteStorage(":memory:")

    assert storage.peek_pikcha_count("cats", 0.0) == 1
    storage.commit_pikcha_count("cats", 1, 0.0)
    assert storage.peek_pikcha_count("cats", 1.0) == 2
    storage.commit_pikcha_count("cats", 2, 1.0)
    assert storage.peek_pikcha_count("cats", 2.0) == 3

    storage.close()


def test_pikcha_queries_share_normalized_key() -> None:
    storage = SQLiteStorage(":memory:")
    storage.commit_pikcha_count("Котики", 1, 0.0)

    assert storage.peek_pikcha_count("  котики  ", 1.0) == 2

    storage.close()


def test_pikcha_activity_slides_inactivity_expiration() -> None:
    storage = SQLiteStorage(":memory:")
    five_days = 5 * 24 * 60 * 60
    eleven_days = 11 * 24 * 60 * 60
    storage.commit_pikcha_count("cats", 1, 0.0)
    storage.commit_pikcha_count("cats", 2, float(five_days))

    assert storage.peek_pikcha_count("cats", float(eleven_days)) == 3

    storage.close()


def test_pikcha_count_expires_after_seven_inactive_days() -> None:
    storage = SQLiteStorage(":memory:")
    storage.commit_pikcha_count("cats", 1, 0.0)

    assert storage.peek_pikcha_count("cats", PIKCHA_TTL_SECONDS) == 1

    storage.close()
