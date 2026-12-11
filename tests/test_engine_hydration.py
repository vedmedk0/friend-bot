from pathlib import Path

import pytest

from bot.clock import FakeClock
from bot.contracts import GatekeeperDecision, IncomingMessage, StanceRecord
from bot.engine import BotEngine
from bot.llm_dummy import FixtureLLMProvider
from bot.memory_store import MemoryStore
from bot.persona import PersonaRegistry
from bot.storage import SQLiteStorage
from cli_chat import ConsoleSink


def message(
    message_id: int,
    text: str,
    timestamp: float,
    *,
    reply_to_message_id: int | None = None,
) -> IncomingMessage:
    return IncomingMessage(
        chat_id=-1,
        message_id=message_id,
        user_id=100,
        username="alex",
        display_name="Alex",
        text=text,
        timestamp=timestamp,
        reply_to_message_id=reply_to_message_id,
    )


@pytest.mark.asyncio
async def test_flush_hydrates_plain_text_reply_parent_outside_recent_window(
    tmp_path: Path,
) -> None:
    storage = SQLiteStorage(tmp_path / "reply-parent.db")
    fixture = FixtureLLMProvider([GatekeeperDecision(action="ignore")])
    engine = BotEngine(
        storage,
        PersonaRegistry(Path("personas")),
        fixture,
        ConsoleSink(printer=lambda _line: None),
        FakeClock(initial_time=200.0),
    )
    storage.save_message(message(1, "pineapple belongs on pizza", 1.0))
    for message_id in range(2, 27):
        storage.save_message(message(message_id, "unrelated chat", float(message_id)))
    storage.save_message(message(27, "@bot thoughts?", 27.0, reply_to_message_id=1))

    await engine.flush_chat(-1, force=True)

    recent = fixture.gatekeeper_calls[0].recent_messages
    assert any(msg.message_id == 1 for msg in recent)
    assert recent[0].text == "pineapple belongs on pizza"
    storage.close()


@pytest.mark.asyncio
async def test_image_description_refreshes_actor_relevant_stances(
    tmp_path: Path,
) -> None:
    storage = SQLiteStorage(tmp_path / "image-stance.db")
    memory = MemoryStore(storage.conn)
    memory.apply_stance_update(
        -1, "default", StanceRecord(entity="sauna", opinion="likes saunas"), 100.0
    )
    fixture = FixtureLLMProvider(
        [
            GatekeeperDecision(
                action="reply",
                urge=9,
                target_message_id=1,
                image_descriptions={1: "A sauna"},
            )
        ],
        replies=["I have thoughts."],
    )
    engine = BotEngine(
        storage,
        PersonaRegistry(Path("personas")),
        fixture,
        ConsoleSink(printer=lambda _line: None),
        FakeClock(initial_time=100.0),
        memory_store=memory,
    )
    photo = message(1, "@friend_dev_bot?", 100.0).model_copy(
        update={
            "photo_file_id": "photo-id",
            "media_kind": "photo",
            "is_bot_mentioned": True,
        }
    )

    await engine.handle_message(photo)

    actor_ctx = fixture.reply_calls[0][0]
    assert actor_ctx.recent_messages[0].image_summary == "A sauna"
    assert [stance.entity for stance in actor_ctx.relevant_stances] == ["sauna"]
    storage.close()
