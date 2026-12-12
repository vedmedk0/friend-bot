import logging

from bot.contracts import ChatSink

TELEGRAM_MESSAGE_LIMIT = 4096
logger = logging.getLogger("bot.rpg_engine")


def split_telegram_text(text: str) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start
        units = 0
        while end < len(text):
            char_units = 2 if ord(text[end]) > 0xFFFF else 1
            if units + char_units > TELEGRAM_MESSAGE_LIMIT:
                break
            units += char_units
            end += 1
        if end < len(text):
            boundary = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
            if boundary > start:
                end = boundary + 1
        chunks.append(text[start:end])
        start = end
    return chunks or [text]


async def send_rpg_text(sink: ChatSink, chat_id: int, text: str) -> None:
    for chunk in split_telegram_text(text):
        await sink.send_text(chat_id, chunk)


async def send_rpg_reaction(sink: ChatSink, chat_id: int, message_id: int) -> None:
    try:
        await sink.send_reaction(chat_id, message_id, "🎲")
    except Exception:
        logger.exception("Failed to react to RPG action in chat %s", chat_id)
