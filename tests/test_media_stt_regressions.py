from types import SimpleNamespace

import pytest

from bot.contracts import IncomingMessage
from bot.media_stt import DummyAudioTranscriber, hydrate_media_transcripts
from bot.prompts import format_transcript
from bot.storage import SQLiteStorage
from bot.telegram_io import map_telegram_message
from bot.vision import DummyMediaFetcher


def _tg(**fields):
    user = SimpleNamespace(id=7, is_bot=False, username="alex",
                           first_name="Alex", last_name=None)
    return SimpleNamespace(from_user=user, chat=SimpleNamespace(id=-100),
                           message_id=1, date=None, **fields)


def test_gif_animation_is_not_mapped_as_video():
    gif = map_telegram_message(
        _tg(
            animation=SimpleNamespace(thumbnail=SimpleNamespace(file_id="gif-thumb")),
            video=SimpleNamespace(duration=10, thumbnail=SimpleNamespace(file_id="video-thumb")),
        ),
        bot_id=99, bot_username="friend_dev_bot")
    assert gif.media_kind is None
    assert gif.text == "[GIF]"
    assert gif.photo_file_id == "gif-thumb"
    summarized = gif.model_copy(update={"image_summary": "a dancing cat"})
    assert "[photo: a dancing cat]" in format_transcript([summarized])


@pytest.mark.asyncio
async def test_stt_candidate_selection_skips_text_messages():
    storage = SQLiteStorage(":memory:")
    voice = IncomingMessage(chat_id=-101, message_id=1, user_id=7,
        username="alex", display_name="Alex", text="[voice message]",
        timestamp=1.0, media_kind="voice", media_file_id="v-sequence",
        media_duration=18, media_format="ogg")
    texts = [
        IncomingMessage(chat_id=-101, message_id=mid, user_id=7,
            username="alex", display_name="Alex", text=f"text {mid}",
            timestamp=float(mid))
        for mid in (2, 3)
    ]
    messages = [voice, *texts]
    for message in messages:
        storage.save_message(message)
    fetcher, transcriber = DummyMediaFetcher(), DummyAudioTranscriber()

    updated = await hydrate_media_transcripts(
        -101, messages, storage, fetcher, transcriber)

    assert fetcher.fetched_media_ids == ["v-sequence"]
    assert len(transcriber.calls) == 1
    assert updated[0].media_transcript is not None
    storage.close()


@pytest.mark.asyncio
async def test_failed_stt_is_retried_only_to_attempt_limit():
    storage = SQLiteStorage(":memory:")
    voice = IncomingMessage(chat_id=-102, message_id=1, user_id=7,
        username="alex", display_name="Alex", text="[voice message]",
        timestamp=1.0, media_kind="voice", media_file_id="missing:voice",
        media_duration=18, media_format="ogg")
    failing = voice.model_copy(update={"message_id": 2, "media_file_id": "v-failing"})
    storage.save_message(voice)
    storage.save_message(failing)
    fetcher, transcriber = DummyMediaFetcher(), DummyAudioTranscriber(fail=True)

    for _ in range(3):
        await hydrate_media_transcripts(-102, [voice, failing], storage, fetcher, transcriber)

    assert fetcher.fetched_media_ids.count("missing:voice") == 2
    assert fetcher.fetched_media_ids.count("v-failing") == 2
    assert len(transcriber.calls) == 2
    storage.close()
