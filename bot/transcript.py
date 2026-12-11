from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from bot.contracts import IncomingMessage
from bot.media_stt import format_media_tag


def _resolve_timezone(timezone: str) -> ZoneInfo:
    try:
        return ZoneInfo(timezone)
    except ZoneInfoNotFoundError:
        return ZoneInfo("UTC")


def _format_gap(seconds: float) -> str:
    hours = int(seconds // 3600)
    days, remaining_hours = divmod(hours, 24)
    if days:
        return f"{days}d {remaining_hours}h"
    return f"{hours}h"


def format_transcript(
    messages: list[IncomingMessage],
    *,
    persona_name: str = "",
    bot_username: str = "",
    timezone: str = "Europe/Helsinki",
    for_reflection: bool = False,
    unread_message_ids: frozenset[int] | set[int] = frozenset(),
) -> str:
    if not messages:
        return "(no recent messages)"
    tz = _resolve_timezone(timezone)
    bot_username = bot_username.lstrip("@").lower()
    by_id = {message.message_id: message for message in messages}
    lines = []
    prev_ts: float | None = None
    emitted_non_unread = False
    emitted_unread_divider = False
    for message in messages:
        if (
            not for_reflection
            and unread_message_ids
            and message.message_id in unread_message_ids
            and emitted_non_unread
            and not emitted_unread_divider
        ):
            lines.append(
                "--- NEW UNREAD MESSAGES (evaluate & respond ONLY to messages "
                "below; messages above are older context) ---"
            )
            emitted_unread_divider = True
        if (
            prev_ts is not None
            and message.timestamp - prev_ts >= 7200
            and prev_ts > 0
            and message.timestamp > 0
        ):
            lines.append(f"--- {_format_gap(message.timestamp - prev_ts)} later ---")
        is_self = message.is_from_bot or (
            bool(bot_username) and message.username.lower() == bot_username
        )
        if is_self:
            speaker = (
                (persona_name or "Bot")
                if for_reflection
                else f"{persona_name} (YOU)" if persona_name else "YOU"
            )
        elif (
            message.display_name
            and message.username
            and message.display_name.lower() != message.username.lower()
        ):
            speaker = f"{message.display_name} (@{message.username})"
        else:
            speaker = message.display_name or f"@{message.username}"
        if not is_self and message.is_external_bot:
            speaker += " [BOT]"
        reply = ""
        if message.reply_to_message_id is not None:
            parent = by_id.get(message.reply_to_message_id)
            if parent is None:
                reply = f" (reply->msg#{message.reply_to_message_id})"
            else:
                parent_is_self = parent.is_from_bot or (
                    bool(bot_username) and parent.username.lower() == bot_username
                )
                parent_label = (
                    (persona_name or "Bot") if for_reflection else "YOU"
                ) if parent_is_self else (
                    parent.display_name or f"@{parent.username}"
                )
                reply = (
                    f" (reply->msg#{message.reply_to_message_id} "
                    f"by {parent_label})"
                )
        mention = (
            " [MENTIONED_YOU]"
            if not is_self and (message.is_bot_mentioned or message.is_reply_to_bot)
            else ""
        )
        text = message.text
        if message.media_kind is not None or message.photo_file_id:
            if for_reflection and message.media_kind in ("video", "video_note"):
                tag = "[video]"
            elif (
                for_reflection
                and message.media_kind in ("voice", "audio")
                and not message.media_transcript
            ):
                tag = "[voice message]"
            else:
                tag = format_media_tag(message)
            placeholders = {
                "[photo]", "[GIF]", "[voice]", "[voice message]", "[audio]",
                "[video]", "[video note]", "[video message]",
            }
            text = tag if text in placeholders else f"{tag} {text}"
        if message.forwarded_from:
            text = f"[forwarded from {message.forwarded_from}] {text}"
        timestamp = (
            f"[{datetime.fromtimestamp(message.timestamp, tz=tz).strftime('%H:%M')}] "
            if message.timestamp > 0
            else ""
        )
        lines.append(
            f"{timestamp}[msg#{message.message_id}]{reply}{mention} {speaker}: {text}"
        )
        if message.message_id not in unread_message_ids:
            emitted_non_unread = True
        prev_ts = message.timestamp
    return "\n".join(lines)
