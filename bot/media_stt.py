import base64
import logging
from typing import Any

import httpx

from bot.contracts import AudioTranscriber, IncomingMessage, MediaFetcher

SUPPORTED_STT_FORMATS = frozenset({"ogg", "mp3", "m4a", "wav", "flac", "webm", "aac"})
MAX_STT_DURATION_SECONDS = 120
MAX_STT_BYTES = 2_000_000
MAX_STT_CLIPS_PER_TURN = 3
MAX_STT_ATTEMPTS = 2
_STT_FAILURES: dict[tuple[int, int], int] = {}
logger = logging.getLogger(__name__)


def infer_audio_format(
    mime_type: str | None, file_name: str | None = None, default: str = "ogg"
) -> str | None:
    text = f"{mime_type or ''} {file_name or ''}".lower().strip()
    if not text:
        return default if default in SUPPORTED_STT_FORMATS else None
    for token, fmt in (
        ("ogg", "ogg"), ("opus", "ogg"), ("mpeg", "mp3"), ("mp3", "mp3"),
        ("x-m4a", "m4a"), ("m4a", "m4a"), ("mp4", "m4a"), ("aac", "aac"),
        ("x-wav", "wav"), ("wav", "wav"), ("flac", "flac"), ("webm", "webm"),
    ):
        if token in text:
            return fmt
    return None


def extract_telegram_media_meta(tg_msg: Any) -> dict[str, Any]:
    animation = getattr(tg_msg, "animation", None)
    if animation is not None:
        thumb = getattr(animation, "thumbnail", None)
        return {
            "fallback_text": "[GIF]", "photo_file_id": getattr(thumb, "file_id", None),
            "media_kind": None, "media_file_id": None, "media_duration": None,
            "media_format": None, "media_transcript": None,
        }
    voice = getattr(tg_msg, "voice", None)
    if voice is not None:
        dur = int(getattr(voice, "duration", 0) or 0)
        size = int(getattr(voice, "file_size", 0) or 0)
        eligible = (size == 0 or size <= MAX_STT_BYTES) and dur <= MAX_STT_DURATION_SECONDS
        return {"fallback_text": "[voice message]", "photo_file_id": None,
                "media_kind": "voice", "media_file_id": getattr(voice, "file_id", None) if eligible else None,
                "media_duration": dur, "media_format": "ogg", "media_transcript": None}
    audio = getattr(tg_msg, "audio", None)
    if audio is not None:
        dur = int(getattr(audio, "duration", 0) or 0)
        size = int(getattr(audio, "file_size", 0) or 0)
        performer = (getattr(audio, "performer", None) or "").strip()
        title = (getattr(audio, "title", None) or "").strip()
        transcript = None
        media_file_id = None
        fmt = infer_audio_format(getattr(audio, "mime_type", None),
                                 getattr(audio, "file_name", None), default="")
        if performer or title:
            track = " - ".join(p for p in (performer, title) if p)
            transcript = f"music/audio track '{track}' (not listened)"
        elif fmt in SUPPORTED_STT_FORMATS and dur <= MAX_STT_DURATION_SECONDS and (size == 0 or size <= MAX_STT_BYTES):
            media_file_id = getattr(audio, "file_id", None)
        return {"fallback_text": "[audio]", "photo_file_id": None,
                "media_kind": "audio", "media_file_id": media_file_id,
                "media_duration": dur, "media_format": fmt, "media_transcript": transcript}
    video_note = getattr(tg_msg, "video_note", None)
    if video_note is not None:
        thumb = getattr(video_note, "thumbnail", None)
        return {"fallback_text": "[video message]", "photo_file_id": getattr(thumb, "file_id", None),
                "media_kind": "video_note", "media_file_id": None,
                "media_duration": int(getattr(video_note, "duration", 0) or 0),
                "media_format": None, "media_transcript": None}
    video = getattr(tg_msg, "video", None)
    if video is not None:
        thumb = getattr(video, "thumbnail", None)
        return {"fallback_text": "[video]", "photo_file_id": getattr(thumb, "file_id", None),
                "media_kind": "video", "media_file_id": None,
                "media_duration": int(getattr(video, "duration", 0) or 0),
                "media_format": None, "media_transcript": None}
    return {}


def format_media_tag(m: IncomingMessage) -> str:
    if m.media_kind in ("voice", "audio"):
        dur = f" ({m.media_duration}s)" if m.media_duration is not None else ""
        if m.media_transcript:
            return f'[{m.media_kind}{dur} transcript: "{m.media_transcript}"]'
        return f"[{m.media_kind}{dur} — audio couldn't load / unplayable right now]"
    if m.media_kind in ("video", "video_note"):
        label = "round video message" if m.media_kind == "video_note" else "video"
        dur = f" ({m.media_duration}s)" if m.media_duration is not None else ""
        preview = f", blurry freeze-frame: {m.image_summary}" if m.image_summary else ", no playable stream"
        return f"[{label}{dur} — video/audio couldn't stream on network{preview}]"
    if m.image_summary:
        return f"[photo: {m.image_summary}]"
    if m.photo_file_id:
        return "[photo attached]"
    return "[photo attached]"


class OpenRouterAudioTranscriber:
    def __init__(self, *, api_key: str, base_url: str = "https://openrouter.ai/api/v1",
                 model: str = "openai/whisper-large-v3-turbo",
                 timeout_seconds: float = 25.0, http_client: httpx.AsyncClient | None = None) -> None:
        self.api_key, self.base_url, self.model = api_key, base_url.rstrip("/"), model
        self._owns_client = http_client is None
        self.client = http_client or httpx.AsyncClient(timeout=timeout_seconds)

    async def transcribe(self, audio_bytes: bytes, audio_format: str) -> str | None:
        fmt = audio_format.lower().strip()
        if not audio_bytes or len(audio_bytes) > MAX_STT_BYTES or fmt not in SUPPORTED_STT_FORMATS:
            return None
        payload = {"model": self.model, "input_audio": {
            "data": base64.b64encode(audio_bytes).decode("ascii"), "format": fmt}}
        try:
            resp = await self.client.post(
                f"{self.base_url}/audio/transcriptions", json=payload,
                headers={"Authorization": f"Bearer {self.api_key}", "X-Title": "friend-bot"})
            resp.raise_for_status()
            text = (resp.json().get("text") or "").strip()
            return text or "[inaudible or silent]"
        except Exception as exc:  # noqa: BLE001
            logger.warning("OpenRouter STT failed: %s", exc)
            return None

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()


class DummyAudioTranscriber:
    def __init__(self, fixtures: dict[bytes, str] | None = None, fail: bool = False) -> None:
        self.fixtures = fixtures or {}
        self.fail = fail
        self.calls: list[tuple[int, str]] = []

    async def transcribe(self, audio_bytes: bytes, audio_format: str) -> str | None:
        self.calls.append((len(audio_bytes), audio_format))
        if self.fail:
            return None
        return self.fixtures.get(audio_bytes,
                                 f"dummy stt transcript ({audio_format}, {len(audio_bytes)}B)")


async def hydrate_media_transcripts(
    chat_id: int, messages: list[IncomingMessage], storage: Any,
    fetcher: MediaFetcher | None, transcriber: AudioTranscriber | None,
) -> list[IncomingMessage]:
    if fetcher is None or transcriber is None or not messages:
        return messages

    by_id = {message.message_id: message for message in messages}
    candidates: list[IncomingMessage] = []

    def _try_add(message: IncomingMessage | None) -> None:
        if (
            message is not None and _needs_stt(message)
            and _STT_FAILURES.get((chat_id, message.message_id), 0) < MAX_STT_ATTEMPTS
            and message not in candidates and len(candidates) < MAX_STT_CLIPS_PER_TURN
        ):
            candidates.append(message)

    last = messages[-1]
    _try_add(last)
    if last.reply_to_message_id is not None:
        _try_add(by_id.get(last.reply_to_message_id))
    for message in reversed(messages):
        if len(candidates) >= MAX_STT_CLIPS_PER_TURN:
            break
        _try_add(message)

    updated: dict[int, IncomingMessage] = {}
    for message in candidates:
        key = (chat_id, message.message_id)
        raw = await fetcher.fetch_media_bytes(message.media_file_id)
        if not raw:
            _STT_FAILURES[key] = _STT_FAILURES.get(key, 0) + 1
            continue
        text = await transcriber.transcribe(raw, message.media_format)
        if text is None:
            _STT_FAILURES[key] = _STT_FAILURES.get(key, 0) + 1
            continue
        _STT_FAILURES.pop(key, None)
        storage.update_media_transcript(chat_id, message.message_id, text)
        updated[message.message_id] = message.model_copy(update={"media_transcript": text})
    if not updated:
        return messages
    return [updated.get(message.message_id, message) for message in messages]


def _needs_stt(message: IncomingMessage) -> bool:
    return (
        message.media_kind in ("voice", "audio") and bool(message.media_file_id)
        and not message.media_transcript
        and message.media_format in SUPPORTED_STT_FORMATS
    )
