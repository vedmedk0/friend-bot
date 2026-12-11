from pathlib import Path

import pytest

from bot.contracts import IncomingMessage, StanceRecord
from bot.memory_store import MemoryStore, sanitize_fts_query
from bot.storage import SQLiteStorage


def msg(chat_id: int, mid: int, text: str, timestamp: float, *, username: str = "alex") -> IncomingMessage:
    return IncomingMessage(chat_id=chat_id, message_id=mid, user_id=100, username=username, display_name=username.title(), text=text, timestamp=timestamp)


def test_fts5_recall_sanitizes_punctuation_and_reinforces(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "memory.db")
    store = MemoryStore(storage.conn)
    first = store.add_memory(1, "Alex lost 20 euros betting on sauna endurance", now=100.0)
    store.add_memory(1, "Maria hates pineapple pizza", now=100.0)
    recalled = store.recall_memories(1, "Alex's sauna-bet?! @bot", now=200.0)
    assert recalled and "sauna" in recalled[0].text
    assert recalled[0].recall_count == 1
    assert recalled[0].salience == pytest.approx(first.salience + 0.3)
    assert store.recall_memories(1, "??? !!!", now=200.0) == []
    storage.close()


def test_forgetting_curve_blurs_and_deletes(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "decay.db")
    store = MemoryStore(storage.conn)
    store.add_memory(1, "trivia", salience=2.2, now=100.0)
    store.add_memory(1, "old planning note", salience=3.6, now=100.0)
    store.add_memory(1, "core joke", salience=9.0, now=100.0)
    row = storage.conn.execute("UPDATE memories SET recall_count=4 WHERE text='core joke'")
    assert row.rowcount == 1
    deleted, blurred = store.decay_memories(1, 100.0 + 14 * 86400.0)
    assert deleted == 1 and blurred == 1
    assert store.recall_memories(1, "trivia", now=100.0 + 14 * 86400.0) == []
    memories = store.get_all_memories(1)
    medium_item = next(item for item in memories if "planning" in item.text)
    assert 1.5 <= medium_item.salience < 3.0
    assert medium_item.text.startswith("[fuzzy] ")
    core = next(item for item in memories if "core joke" in item.text)
    assert core.salience >= 5.0 and not core.text.startswith("[fuzzy] ")
    storage.close()


def test_decay_keeps_core_floor_and_recall_time(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "core-decay.db")
    store = MemoryStore(storage.conn)
    memory = store.add_memory(1, "core memory", salience=8.6, now=100.0)
    storage.conn.execute("UPDATE memories SET recall_count=3 WHERE id=?", (memory.id,))
    first_decay = 100.0 + 2 * 3600
    store.decay_memories(1, first_decay)
    for day in range(1, 201):
        store.decay_memories(1, first_decay + day * 86400)

    row = storage.conn.execute("SELECT * FROM memories WHERE id=?", (memory.id,)).fetchone()
    assert row["salience"] >= 5.0
    assert row["peak_salience"] == pytest.approx(8.6)
    assert row["last_recalled_at"] == 100.0
    assert row["last_decayed_at"] == first_decay + 200 * 86400
    storage.close()


def test_blurred_memory_syncs_fts_and_remains_searchable(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "blurred-fts.db")
    store = MemoryStore(storage.conn)
    store.add_memory(1, "turtle crossed the garden", salience=3.6, now=100.0)
    store.decay_memories(1, 100.0 + 14 * 86400)

    memory_row = storage.conn.execute(
        "SELECT id,text FROM memories WHERE chat_id=1"
    ).fetchone()
    fts_row = storage.conn.execute(
        "SELECT text FROM memories_fts WHERE rowid=?", (memory_row["id"],)
    ).fetchone()
    assert fts_row["text"] == memory_row["text"]
    fuzzy_recalled = store.recall_memories(1, "fuzzy", now=100.0)
    assert fuzzy_recalled and fuzzy_recalled[0].text.startswith("[fuzzy] ")
    recalled = store.recall_memories(1, "turtle", now=100.0, touch=False)
    assert recalled and recalled[0].text.startswith("[fuzzy] ")
    storage.close()


def test_fts_prefix_query_matches_cyrillic_inflection(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "cyrillic-fts.db")
    store = MemoryStore(storage.conn)
    store.add_memory(1, "Поход в сауна отменили", now=100.0)

    assert store.recall_memories(1, "сауну", now=100.0, touch=False)
    assert store.recall_memories(1, "сауна", now=100.0, touch=False)
    assert sanitize_fts_query("сауну") == '"саун"*'
    storage.close()


def test_add_memory_deduplicates_and_replace_preserves_id(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "memory-replace.db")
    store = MemoryStore(storage.conn)
    original = store.add_memory(1, "Sam owes Alex kebabs", salience=4.0, now=100.0)
    duplicate = store.add_memory(
        1, "sam owes alex kebabs", salience=7.0, now=200.0
    )

    assert duplicate.id == original.id
    assert len(store.get_all_memories(1)) == 1
    assert duplicate.salience == 7.0
    replaced = store.replace_memory(
        1, original.id or 0, "Sam paid Alex back", salience=12.0, now=300.0
    )
    memory_row = storage.conn.execute(
        "SELECT id,text,salience,peak_salience,created_at,last_decayed_at "
        "FROM memories WHERE chat_id=1"
    ).fetchone()
    fts_row = storage.conn.execute(
        "SELECT text FROM memories_fts WHERE rowid=?", (original.id,)
    ).fetchone()

    assert replaced.id == original.id
    assert replaced.salience == 10.0
    assert memory_row["text"] == "Sam paid Alex back"
    assert memory_row["salience"] == 10.0
    assert memory_row["peak_salience"] == 10.0
    assert memory_row["created_at"] == 100.0
    assert memory_row["last_decayed_at"] == 300.0
    assert fts_row["text"] == memory_row["text"]
    assert len(store.get_all_memories(1)) == 1
    storage.close()


def test_stance_topic_matches_word_boundaries(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "stance-boundaries.db")
    store = MemoryStore(storage.conn)
    store.apply_stance_update(1, "default", StanceRecord(entity="ai", opinion="AI", affinity=0.1), 1.0)
    store.apply_stance_update(1, "default", StanceRecord(entity="go", opinion="Go", affinity=0.1), 1.0)
    store.apply_stance_update(
        1, "default",
        StanceRecord(entity="absent-user", entity_type="user", opinion="unknown"),
        1.0,
    )

    assert store.get_relevant_stances(1, "default", [msg(1, 1, "wait, said we're going", 2.0)]) == []
    matched = store.get_relevant_stances(1, "default", [msg(1, 2, "AI and Go", 3.0)])
    assert {stance.entity for stance in matched} == {"ai", "go"}
    storage.close()


def test_stance_matches_display_first_name_without_absent_user_padding(
    tmp_path: Path,
) -> None:
    storage = SQLiteStorage(tmp_path / "stance-first-name.db")
    store = MemoryStore(storage.conn)
    store.apply_stance_update(
        1, "default", StanceRecord(entity="alex", entity_type="user", opinion="friend"), 1.0
    )
    store.apply_stance_update(
        1, "default", StanceRecord(entity="sam", entity_type="user", opinion="absent"), 1.0
    )
    named_message = msg(1, 1, "hello", 2.0, username="").model_copy(
        update={"display_name": "Alex Johnson"}
    )

    matched = store.get_relevant_stances(1, "default", [named_message])

    assert [stance.entity for stance in matched] == ["alex"]
    storage.close()


def test_stance_update_preserves_opinion_on_weak_cross_sign_change(
    tmp_path: Path,
) -> None:
    storage = SQLiteStorage(tmp_path / "stance-opinion.db")
    store = MemoryStore(storage.conn)
    store.apply_stance_update(
        1, "default",
        StanceRecord(entity="topic", opinion="old view", affinity=-0.04, flexibility=0.1),
        1.0,
    )

    updated = store.apply_stance_update(
        1, "default",
        StanceRecord(entity="topic", opinion="new view", affinity=0.04, flexibility=0.1),
        2.0,
    )

    assert updated.opinion == "old view"
    storage.close()


def test_stance_matches_voice_transcript(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "stance-transcript.db")
    store = MemoryStore(storage.conn)
    store.apply_stance_update(
        1, "default", StanceRecord(entity="sauna", opinion="likes saunas"), 1.0
    )
    voice = msg(1, 1, "[voice]", 2.0).model_copy(
        update={"media_kind": "voice", "media_transcript": "Let's go to the sauna"}
    )

    matched = store.get_relevant_stances(1, "default", [voice])

    assert [stance.entity for stance in matched] == ["sauna"]
    storage.close()


def test_stances_ignore_bot_self_echo_and_stale_human_messages(
    tmp_path: Path,
) -> None:
    storage = SQLiteStorage(tmp_path / "stance-human-window.db")
    store = MemoryStore(storage.conn)
    store.apply_stance_update(
        1, "default", StanceRecord(entity="sauna", opinion="likes saunas"), 1.0
    )
    bot_echo = msg(1, 1, "I still think sauna is great", 2.0).model_copy(
        update={"is_from_bot": True}
    )
    movie_messages = [
        msg(1, mid, "We watched a great movie", float(mid))
        for mid in (2, 3)
    ]

    assert store.get_relevant_stances(
        1, "default", [bot_echo, *movie_messages]
    ) == []

    stale_messages = [
        msg(1, 10, "sauna was fun", 10.0),
        *[
            msg(1, mid, "Let's talk about movies", float(mid))
            for mid in range(11, 23)
        ],
    ]
    assert store.get_relevant_stances(
        1, "default", stale_messages, human_window=8
    ) == []
    storage.close()


def test_recently_mentioned_stances_rank_ahead_of_older_ones(
    tmp_path: Path,
) -> None:
    storage = SQLiteStorage(tmp_path / "stance-recency.db")
    store = MemoryStore(storage.conn)
    store.apply_stance_update(
        1, "default", StanceRecord(entity="sauna", opinion="old", affinity=0.9), 1.0
    )
    store.apply_stance_update(
        1, "default", StanceRecord(entity="movies", opinion="new", affinity=0.1), 1.0
    )
    messages = [
        msg(1, 1, "Let's talk about sauna", 1.0),
        msg(1, 2, "Let's pick something to watch", 2.0),
        msg(1, 3, "I watched movies yesterday", 3.0),
    ]

    assert [
        stance.entity
        for stance in store.get_relevant_stances(1, "default", messages)
    ] == ["movies", "sauna"]
    storage.close()


def test_memory_schema_includes_decay_fields_and_chat_index(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "memory-schema.db")
    MemoryStore(storage.conn)
    columns = {row["name"] for row in storage.conn.execute("PRAGMA table_info(memories)")}
    indexes = {row["name"] for row in storage.conn.execute("PRAGMA index_list(memories)")}
    assert {"peak_salience", "last_decayed_at"} <= columns
    assert "idx_memories_chat" in indexes
    storage.close()


def test_clear_chat_state_can_clear_persona_or_shared_lore(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "clear-memory.db")
    store = MemoryStore(storage.conn)
    for persona in ("default", "cynic"):
        store.apply_stance_update(1, persona, StanceRecord(entity="sam", opinion=persona), 1.0)
    store.add_memory(1, "shared fact", now=1.0)
    store.save_digests(1, weekly_digest="weekly", monthly_lore="lore", reflected_at=1.0)

    store.clear_chat_state(1, persona_slug="default")
    assert store.get_all_stances(1, "default") == []
    assert store.get_all_stances(1, "cynic")
    assert store.get_all_memories(1)
    store.clear_chat_state(1, shared_lore=True)
    assert store.get_all_memories(1) == []
    assert store.get_digests(1) == ("", "", 0.0)
    assert store.get_all_stances(1, "cynic")
    storage.close()


def test_stance_drift_and_persona_isolation(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "stances.db")
    store = MemoryStore(storage.conn)
    crypto = StanceRecord(entity="crypto", entity_type="topic", affinity=-0.6, opinion="skeptical", flexibility=0.1)
    alex = StanceRecord(entity="alex", entity_type="user", affinity=0.0, opinion="neutral", flexibility=0.8)
    store.apply_stance_update(1, "default", crypto, 200.0)
    store.apply_stance_update(1, "default", alex, 200.0)
    store.apply_stance_update(1, "default", StanceRecord(entity="crypto", affinity=1.0, opinion="bullish", flexibility=0.1), 300.0)
    store.apply_stance_update(1, "default", StanceRecord(entity="alex", affinity=1.0, opinion="friendly", flexibility=0.8), 300.0)
    by_entity = {item.entity: item for item in store.get_all_stances(1, "default")}
    assert by_entity["crypto"].affinity == pytest.approx(-0.44)
    assert by_entity["alex"].affinity == pytest.approx(0.8)
    assert store.get_all_stances(1, "cynic") == []
    storage.close()
