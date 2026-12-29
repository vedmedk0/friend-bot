from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram.types import InlineKeyboardMarkup

from bot.storage import PIKCHA_TTL_SECONDS
from tests.test_router_and_pikcha import close_app, make_app, make_message


@pytest.mark.asyncio
async def test_pikcha_text_callback_count_and_expiry(tmp_path, monkeypatch) -> None:
    app, storage, bot, clock, searcher = make_app(tmp_path)
    try:
        enqueue = AsyncMock()
        monkeypatch.setattr(app.engine, "enqueue_message", enqueue)
        assert await app.handle_tg_message(make_message("Мепикча рыжий кот")) == "pikcha"
        first = bot.photos[-1]
        assert first["photo"] == "https://images.test/1.jpg"
        markup = first["reply_markup"]
        assert isinstance(markup, InlineKeyboardMarkup)
        assert [button.text for button in markup.inline_keyboard[0]] == ["🔥 1", "Еще"]
        assert markup.inline_keyboard[0][1].callback_data == "m_pikchaрыжий кот"

        answers: list[bool] = []

        async def answer() -> None:
            answers.append(True)

        callback = SimpleNamespace(
            data="m_pikchaрыжий кот",
            from_user=SimpleNamespace(id=42),
            message=make_message(""),
            answer=answer,
        )
        assert await app.handle_tg_callback(callback) == "pikcha"
        second = bot.photos[-1]
        assert second["photo"] == "https://images.test/2.jpg"
        assert second["reply_markup"].inline_keyboard[0][0].text == "🔥 2"
        assert answers == [True]

        clock.advance(PIKCHA_TTL_SECONDS + 1)
        assert await app.handle_tg_message(make_message("мепикча рыжий кот")) == "pikcha"
        assert bot.photos[-1]["reply_markup"].inline_keyboard[0][0].text == "🔥 1"
        assert searcher.calls == [
            ("рыжий кот", 1), ("рыжий кот", 2), ("рыжий кот", 1)
        ]
        enqueue.assert_not_awaited()
    finally:
        await close_app(app, storage)
