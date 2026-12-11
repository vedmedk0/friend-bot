import base64
from collections.abc import Sequence
from typing import Any

from bot.contracts import ChatContext, IncomingMessage, MediaFetcher, VisualInput

MAX_VISION_IMAGES_PER_TURN = 2
MAX_VISION_ATTEMPTS = 2
MAX_IMAGE_BYTES = 2_000_000
_VISION_ATTEMPTS: dict[tuple[int, int], int] = {}


def pick_telegram_photo_file_id(
    photos: Sequence[Any] | None, max_dim: int = 800
) -> str | None:
    if not photos:
        return None
    filtered = [
        photo
        for photo in photos
        if max(getattr(photo, "width", 0), getattr(photo, "height", 0)) <= max_dim
    ]
    chosen = filtered[-1] if filtered else (
        photos[-2] if len(photos) >= 2 else photos[0]
    )
    return getattr(chosen, "file_id", None)


def encode_jpeg_data_url(raw_bytes: bytes) -> str | None:
    if not raw_bytes or len(raw_bytes) > MAX_IMAGE_BYTES:
        return None
    if raw_bytes.startswith(b"\x89PNG"):
        mime = "image/png"
    elif raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        mime = "image/jpeg"
    encoded = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def select_messages_needing_vision(
    messages: list[IncomingMessage],
    max_images: int = MAX_VISION_IMAGES_PER_TURN,
) -> list[IncomingMessage]:
    selected: list[IncomingMessage] = []
    by_id = {message.message_id: message for message in messages}
    if messages:
        last = messages[-1]
        if (last.photo_file_id and not last.image_summary
                and _VISION_ATTEMPTS.get((last.chat_id, last.message_id), 0)
                < MAX_VISION_ATTEMPTS):
            selected.append(last)
        parent = by_id.get(last.reply_to_message_id) if last.reply_to_message_id else None
        if (parent and parent.photo_file_id
                and _VISION_ATTEMPTS.get((parent.chat_id, parent.message_id), 0)
                < MAX_VISION_ATTEMPTS
                and (not parent.image_summary or last.is_bot_mentioned or last.is_reply_to_bot)
                and parent not in selected):
            selected.append(parent)
    if len(selected) < max_images:
        for message in reversed(messages):
            if len(selected) >= max_images:
                break
            if (message.photo_file_id and not message.image_summary
                    and _VISION_ATTEMPTS.get((message.chat_id, message.message_id), 0)
                    < MAX_VISION_ATTEMPTS
                    and message not in selected):
                selected.append(message)
    return sorted(selected, key=lambda message: message.message_id)[:max_images]


async def hydrate_visual_inputs(
    messages: list[IncomingMessage],
    fetcher: MediaFetcher | None,
    max_images: int = MAX_VISION_IMAGES_PER_TURN,
) -> list[VisualInput]:
    if fetcher is None:
        return []
    visuals: list[VisualInput] = []
    for message in select_messages_needing_vision(messages, max_images):
        if message.photo_file_id:
            key = (message.chat_id, message.message_id)
            _VISION_ATTEMPTS[key] = _VISION_ATTEMPTS.get(key, 0) + 1
            url = await fetcher.fetch_image_data_url(message.photo_file_id)
            if url:
                visuals.append(VisualInput(message_id=message.message_id, data_url=url))
    return visuals


def filter_actor_visual_inputs(
    ctx: ChatContext, target_message_id: int | None
) -> list[VisualInput]:
    relevant_ids: set[int] = set()
    if target_message_id is not None:
        relevant_ids.add(target_message_id)
        target = next(
            (message for message in ctx.recent_messages
             if message.message_id == target_message_id),
            None,
        )
        if target and target.reply_to_message_id is not None:
            relevant_ids.add(target.reply_to_message_id)
    if ctx.recent_messages:
        latest = ctx.recent_messages[-1]
        relevant_ids.add(latest.message_id)
        if latest.reply_to_message_id is not None:
            relevant_ids.add(latest.reply_to_message_id)
    return [visual for visual in ctx.visual_inputs
            if visual.message_id in relevant_ids]


class DummyMediaFetcher:
    def __init__(self, fixtures: dict[str, str] | None = None) -> None:
        self.fixtures = fixtures or {}
        self.fetched_file_ids: list[str] = []
        self.fetched_media_ids: list[str] = []

    async def fetch_image_data_url(self, file_id: str) -> str | None:
        self.fetched_file_ids.append(file_id)
        if file_id.startswith("missing:"):
            return None
        if file_id in self.fixtures:
            return self.fixtures[file_id]
        if file_id.startswith("photo:"):
            return "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD/"
        return None

    async def fetch_media_bytes(self, file_id: str) -> bytes | None:
        self.fetched_media_ids.append(file_id)
        if file_id.startswith("missing:"):
            return None
        return b"OggS-dummy-audio"
