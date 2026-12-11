import base64
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from bot.contracts import ChatContext, GatekeeperDecision, IncomingMessage
from bot.media_stt import (
    DummyAudioTranscriber,
    OpenRouterAudioTranscriber,
    hydrate_media_transcripts,
)
from bot.persona import PersonaRegistry
from bot.prompts import build_actor_messages
from bot.storage import SQLiteStorage
from bot.telegram_io import map_telegram_message
from bot.vision import DummyMediaFetcher


def _tg(**fields):
    user = SimpleNamespace(id=7, is_bot=False, username="alex",
                           first_name="Alex", last_name=None)
    chat = SimpleNamespace(id=-100)
    return SimpleNamespace(from_user=user, chat=chat, message_id=1,
                           date=None, **fields)


def test_map_telegram_voice_music_video_and_round_video_note():
    voice = map_telegram_message(
        _tg(voice=SimpleNamespace(duration=18, file_size=45000, file_id="v1")),
        bot_id=99, bot_username="friend_dev_bot")
    assert (voice.media_kind, voice.media_file_id, voice.media_format) == ("voice", "v1", "ogg")

    long_voice = map_telegram_message(
        _tg(voice=SimpleNamespace(duration=240, file_size=100000, file_id="vlong")),
        bot_id=99, bot_username="friend_dev_bot")
    assert long_voice.media_kind == "voice"
    assert long_voice.media_file_id is None

    music = map_telegram_message(
        _tg(audio=SimpleNamespace(duration=215, file_size=1000000, file_id="a1",
                                  performer="Darude", title="Sandstorm",
                                  mime_type="audio/mpeg", file_name="song.mp3")),
        bot_id=99, bot_username="friend_dev_bot")
    assert music.media_file_id is None
    assert "music/audio track 'Darude - Sandstorm' (not listened)" == music.media_transcript

    round_video = map_telegram_message(
        _tg(video_note=SimpleNamespace(duration=12, thumbnail=SimpleNamespace(file_id="thumb_vn"))),
        bot_id=99, bot_username="friend_dev_bot")
    assert round_video.media_kind == "video_note"
    assert round_video.photo_file_id == "thumb_vn"
    assert round_video.media_file_id is None

    video = map_telegram_message(
        _tg(caption="@friend_dev_bot watch this",
            video=SimpleNamespace(duration=30, thumbnail=SimpleNamespace(file_id="thumb_v"))),
        bot_id=99, bot_username="friend_dev_bot")
    assert video.media_kind == "video"
    assert video.is_bot_mentioned is True
    assert video.photo_file_id == "thumb_v"
    assert video.media_file_id is None


@pytest.mark.asyncio
async def test_openrouter_stt_sends_raw_base64_json_not_data_uri():
    captured = {}
    responses = iter(("hello", "  "))

    async def handler(request):
        captured["url"] = str(request.url)
        captured["payload"] = request.content
        return httpx.Response(200, json={"text": next(responses)})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    transcriber = OpenRouterAudioTranscriber(
        api_key="test-key", base_url="https://example.test/v1",
        model="openai/whisper-large-v3-turbo", http_client=client)
    text = await transcriber.transcribe(b"OggS-test", "ogg")
    payload = __import__("json").loads(captured["payload"])
    assert captured["url"].endswith("/audio/transcriptions")
    assert payload["model"] == "openai/whisper-large-v3-turbo"
    assert payload["input_audio"]["format"] == "ogg"
    assert payload["input_audio"]["data"] == base64.b64encode(b"OggS-test").decode("ascii")
    assert text == "hello"
    assert await transcriber.transcribe(b"OggS-test", "ogg") == "[inaudible or silent]"

    async def fail_handler(request):
        return httpx.Response(500, json={"error": "bad"})

    fail_client = httpx.AsyncClient(transport=httpx.MockTransport(fail_handler))
    fail = OpenRouterAudioTranscriber(api_key="test-key", http_client=fail_client)
    assert await fail.transcribe(b"abc", "ogg") is None
    assert await fail.transcribe(b"abc", "mp4") is None
    await client.aclose()
    await fail_client.aclose()


@pytest.mark.asyncio
async def test_lazy_voice_stt_caches_transcript_once_and_skips_ignored_chatter():
    storage = SQLiteStorage(":memory:")
    fetcher = DummyMediaFetcher()
    transcriber = DummyAudioTranscriber()
    voice = IncomingMessage(chat_id=-100, message_id=1, user_id=7,
        username="alex", display_name="Alex", text="[voice message]",
        timestamp=1.0, media_kind="voice", media_file_id="v1",
        media_duration=18, media_format="ogg")
    assert storage.save_message(voice)

    fetched = await hydrate_media_transcripts(-100, [voice], storage, fetcher, transcriber)
    assert len(fetcher.fetched_media_ids) == 1
    assert len(transcriber.calls) == 1
    assert fetched[0].media_transcript is not None

    await hydrate_media_transcripts(-100, fetched, storage, fetcher, transcriber)
    assert len(transcriber.calls) == 1
    cached = storage.get_message_by_id(-100, 1)
    assert cached is not None and cached.media_transcript == fetched[0].media_transcript
    storage.close()


@pytest.mark.asyncio
async def test_failed_stt_and_videos_render_unplayable_tags_and_human_excuse_prompt():
    voice = IncomingMessage(chat_id=-100, message_id=1, user_id=7,
        username="alex", display_name="Alex", text="[voice message]",
        timestamp=1.0, is_bot_mentioned=True, media_kind="voice",
        media_duration=18, media_format="ogg", media_file_id="v1")
    video = IncomingMessage(chat_id=-100, message_id=2, user_id=7,
        username="alex", display_name="Alex", text="[video]",
        timestamp=2.0, is_bot_mentioned=True, media_kind="video_note",
        media_duration=12)
    persona = PersonaRegistry(Path("personas"), "default").current
    ctx = ChatContext(chat_id=-100, persona=persona, recent_messages=[voice, video])
    decision = GatekeeperDecision(action="reply", target_message_id=2, reason="test")
    messages = build_actor_messages(ctx, decision)
    system = messages[0]["content"]
    user = messages[1]["content"]
    assert "bad mobile data" in system
    assert "headphones" in system
    assert "audio couldn't load / unplayable right now" in user
    assert "round video message" in user
    assert "video/audio couldn't stream on network" in user
