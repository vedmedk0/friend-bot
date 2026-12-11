from pathlib import Path

from bot.contracts import IncomingMessage, StanceRecord
from bot.llm_openrouter import clean_actor_reply
from bot.memory_store import MemoryStore
from bot.policy import SocialPolicy
from bot.storage import SQLiteStorage
from bot.text_match import fold_text, phrase_matches


def incoming(text: str) -> IncomingMessage:
    return IncomingMessage(
        chat_id=1, message_id=1, user_id=2, username="alex",
        display_name="Alex", text=text, timestamp=1.0,
    )


def test_russian_and_protocol_wake_triggers() -> None:
    policy = SocialPolicy()
    aliases = ["Серый", "Сергей"]
    for text in ("Серег, идешь?", "Спроси у Серёги", "Отдай Серому", "Пошли с Сергеем"):
        assert policy.detect_hard_trigger(incoming(text), "Серёга", "friend_dev_bot", aliases)
    assert policy.detect_hard_trigger(incoming("Максу привет"), "Макс", "friend_dev_bot")
    assert policy.detect_hard_trigger(incoming("с Максом"), "Макс", "friend_dev_bot")
    assert not policy.detect_hard_trigger(incoming("максимум усилий"), "Макс", "friend_dev_bot")
    assert policy.detect_hard_trigger(incoming("Аню позови"), "Аня", "friend_dev_bot")
    assert policy.detect_hard_trigger(incoming("Ане сказали"), "Аня", "friend_dev_bot")
    assert policy.detect_hard_trigger(incoming("Ань, ты тут?"), "Аня", "friend_dev_bot")
    assert not policy.detect_protocol_mention(incoming("@botanical"), "friend_dev_bot")
    assert policy.detect_protocol_mention(incoming("@bot привет"), "friend_dev_bot")


def test_stance_matching_and_four_char_fts(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "match.db")
    store = MemoryStore(storage.conn)
    store.apply_stance_update(
        1, "default",
        StanceRecord(entity="баня", entity_type="topic", opinion="like"),
        1.0,
    )
    store.apply_stance_update(
        1, "default",
        StanceRecord(entity="крафтовое пиво", entity_type="topic", opinion="like"),
        1.0,
    )
    store.apply_stance_update(
        1, "default",
        StanceRecord(entity="артём", entity_type="user", opinion="friend"),
        1.0,
    )
    recent = [incoming("пошли в баню"), incoming("взяли крафтового пива"), incoming("Позвали Артема")]
    matched = store.get_relevant_stances(1, "default", recent)
    assert {stance.entity for stance in matched} >= {"баня", "крафтовое пиво", "артём"}
    memory = store.add_memory(1, "Ходили в баню и пили пиво с Артёмом", now=1.0)
    for query in ("баня", "пивом", "Артем"):
        assert memory in store.recall_memories(1, query, now=2.0, touch=False)
    storage.close()


def test_alias_reply_cleanup() -> None:
    assert clean_actor_reply("Серега: привет", "Серёга", "friend_dev_bot", ["Саня"]) == "привет"
    assert clean_actor_reply("[Саня] привет", "Серёга", "friend_dev_bot", ["Саня"]) == "привет"
    assert clean_actor_reply("[14:20] Серёга (YOU): привет", "Серёга", "friend_dev_bot", ["Саня"]) == "привет"
    assert clean_actor_reply("@friend_dev_bot: привет", "Серёга", "friend_dev_bot", ["Саня"]) == "привет"
    assert fold_text("Ёж йог") == "еж йог"
    assert phrase_matches("пошли в баню", "баня", min_stem=2, prefolded=False)
