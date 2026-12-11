import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from bot.clock import FakeClock
from bot.contracts import (
    ChatContext,
    GatekeeperDecision,
    IncomingMessage,
    VisualInput,
)
from bot.engine import BotEngine
from bot.llm_dummy import FixtureLLMProvider
from bot.llm_openrouter import OpenRouterLLMProvider
from bot.persona import PersonaRegistry
from bot.policy import PolicyConfig, SocialPolicy
from bot.prompts import format_transcript
from bot.storage import SQLiteStorage
from bot.telegram_io import map_telegram_message
from bot.vision import (
    DummyMediaFetcher,
    hydrate_visual_inputs,
    pick_telegram_photo_file_id,
)
from cli_chat import ConsoleSink


def message(message_id: int, text: str = "hello", **kwargs: object) -> IncomingMessage:
    return IncomingMessage(chat_id=-1, message_id=message_id, user_id=100,
                           username="alex", display_name="Alex", text=text,
                           timestamp=float(message_id), **kwargs)


def test_pick_telegram_photo_prefers_medium_800px() -> None:
    photos = [SimpleNamespace(file_id=name, width=w, height=h)
              for name, w, h in
              (("tiny", 90, 90), ("med", 320, 240),
               ("med_id", 800, 600), ("full", 2560, 1920))]
    assert pick_telegram_photo_file_id(photos) == "med_id"


def test_map_telegram_bare_photo_captioned_photo_and_sticker() -> None:
    user = SimpleNamespace(id=7, is_bot=False, username="alex",
                           first_name="Alex", last_name="")
    base = {"chat": SimpleNamespace(id=-1), "from_user": user,
            "date": 1700000000, "reply_to_message": None, "entities": [],
            "caption_entities": []}
    photo = [SimpleNamespace(file_id="med_id", width=800, height=600)]
    bare = SimpleNamespace(**base, message_id=1, text=None, caption=None,
                           photo=photo, sticker=None)
    mapped = map_telegram_message(bare, bot_id=777, bot_username="friend_dev_bot")
    assert mapped.text == "[photo]" and mapped.photo_file_id == "med_id"
    captioned = SimpleNamespace(**base, message_id=2,
                                text=None, caption="@friend_dev_bot rate my dinner",
                                photo=photo, sticker=None)
    mapped = map_telegram_message(captioned, bot_id=777, bot_username="friend_dev_bot")
    assert mapped.is_bot_mentioned and mapped.photo_file_id == "med_id"
    sticker = SimpleNamespace(**base, message_id=3, text=None, caption=None,
                              photo=None, sticker=SimpleNamespace(emoji="🤡"))
    mapped = map_telegram_message(sticker, bot_id=777, bot_username="friend_dev_bot")
    assert mapped.text == "[sent 🤡 sticker]" and mapped.photo_file_id is None


@pytest.mark.asyncio
async def test_failed_vision_download_stops_after_two_attempts() -> None:
    photo = message(
        903, "[photo]", photo_file_id="missing:retry",
    ).model_copy(update={"chat_id": -903})
    fetcher = DummyMediaFetcher()

    for _ in range(2):
        assert await hydrate_visual_inputs([photo], fetcher) == []
    assert await hydrate_visual_inputs([photo], fetcher) == []
    assert fetcher.fetched_file_ids == ["missing:retry", "missing:retry"]


@pytest.mark.asyncio
async def test_ignored_chatter_never_downloads_photo_bytes(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "ignored.db")
    personas = PersonaRegistry(Path("personas"))
    clock = FakeClock(initial_time=100)
    fetcher = DummyMediaFetcher()
    policy = SocialPolicy(PolicyConfig(min_chatter_messages=4))
    engine = BotEngine(storage, personas, FixtureLLMProvider(),
                       ConsoleSink(printer=lambda _: None), clock,
                       policy=policy, media_fetcher=fetcher)
    await engine.enqueue_message(message(1, "[photo]", photo_file_id="photo:one"))
    clock.advance(100)
    await engine.flush_due()
    assert fetcher.fetched_file_ids == []
    storage.close()


@pytest.mark.asyncio
async def test_look_once_caches_and_skips_redownload(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "cache.db")
    personas = PersonaRegistry(Path("personas"))
    clock = FakeClock(initial_time=100)
    fetcher = DummyMediaFetcher()
    fixture = FixtureLLMProvider(
        decisions=[
            GatekeeperDecision(action="reply", urge=9,
                               image_descriptions={1:"receipt for 48 euros at Kallio kebab"}),
            GatekeeperDecision(action="reply", urge=9),
        ],
        replies=["48 euros for kebab is robbery"],
    )
    engine = BotEngine(storage, personas, fixture,
                       ConsoleSink(printer=lambda _: None), clock,
                       media_fetcher=fetcher)
    await engine.handle_message(message(
        1, "@friend_dev_bot what does this receipt say?",
        photo_file_id="photo:receipt1",
        is_bot_mentioned=True,
    ))
    assert fetcher.fetched_file_ids == ["photo:receipt1"]
    assert storage.get_message_by_id(-1, 1).image_summary == "receipt for 48 euros at Kallio kebab"
    await engine.handle_message(message(2, "@friend_dev_bot split it 3 ways?",
                                       is_bot_mentioned=True))
    assert len(fetcher.fetched_file_ids) == 1
    assert "[photo: receipt for 48 euros at Kallio kebab]" in format_transcript(
        fixture.gatekeeper_calls[1].recent_messages
    )
    storage.close()


@pytest.mark.asyncio
async def test_replying_to_older_photo_attaches_pixels(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "reply.db")
    personas = PersonaRegistry(Path("personas"))
    clock = FakeClock()
    fetcher = DummyMediaFetcher()
    fixture = FixtureLLMProvider()
    engine = BotEngine(storage, personas, fixture,
                       ConsoleSink(printer=lambda _: None), clock,
                       media_fetcher=fetcher)
    storage.save_message(message(1, "[photo]", photo_file_id="photo:meme99"))
    for index in range(2, 7):
        storage.save_message(message(index))
    await engine.handle_message(message(
        7, "@friend_dev_bot explain this meme", reply_to_message_id=1,
        is_bot_mentioned=True,
    ))
    assert fetcher.fetched_file_ids == ["photo:meme99"]
    assert fixture.gatekeeper_calls[-1].visual_inputs[0].message_id == 1
    storage.close()


@pytest.mark.asyncio
async def test_openrouter_multimodal_payload_preserves_static_system_cache() -> None:
    payloads = []
    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"choices":[{"message":{"content":
            '{"action":"reply","urge":9,"image_descriptions":{"1":"cat in a sauna"}}'}}]})
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenRouterLLMProvider(api_key="key", http_client=client)
    persona = PersonaRegistry(Path("personas")).current
    ctx = ChatContext(chat_id=-1, persona=persona,
                      recent_messages=[message(1, "[photo]", photo_file_id="photo:cat")],
                      visual_inputs=[VisualInput(message_id=1,
                                                 data_url="data:image/jpeg;base64,...")])
    decision = await provider.decide_gatekeeper(ctx)
    payload = payloads[0]
    assert payload["messages"][0]["role"] == "system"
    assert isinstance(payload["messages"][0]["content"], str)
    assert isinstance(payload["messages"][1]["content"], list)
    assert payload["messages"][1]["content"][0]["type"] == "text"
    assert payload["messages"][1]["content"][1] == {
        "type":"image_url","image_url":{"url":"data:image/jpeg;base64,..."}}
    assert payload["max_tokens"] == 2048
    assert "message_ids: [1]" in payload["messages"][1]["content"][0]["text"]
    assert decision.image_descriptions == {1:"cat in a sauna"}
    await provider.aclose()
