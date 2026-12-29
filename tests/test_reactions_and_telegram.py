from pathlib import Path
from types import SimpleNamespace

import pytest
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.types import ReactionTypeEmoji

from bot.clock import FakeClock
from bot.config import AppConfig
from bot.contracts import GatekeeperDecision
from bot.engine import BotEngine
from bot.llm_dummy import DummyLLMProvider
from bot.persona import PersonaRegistry
from bot.policy import SocialPolicy
from bot.reactions import normalize_reaction
from bot.storage import SQLiteStorage
from bot.telegram_app import TelegramApp
from bot.telegram_io import TelegramSink, map_telegram_message


class FakeTelegramBot:
    def __init__(self) -> None:
        self.chat_actions: list[dict] = []
        self.messages: list[dict] = []
        self.photos: list[dict] = []
        self.reactions: list[dict] = []
        self.raise_reaction_bad_request = False

    async def send_chat_action(self, *, chat_id: int, action: str) -> None:
        self.chat_actions.append({"chat_id": chat_id, "action": action})

    async def send_message(
        self, *, chat_id: int, text: str, reply_to_message_id: int | None = None,
        parse_mode: str | None = None, reply_markup=None,
    ) -> None:
        self.messages.append({
            "chat_id": chat_id, "text": text, "reply_to_message_id": reply_to_message_id,
            "parse_mode": parse_mode, "reply_markup": reply_markup,
        })

    async def send_photo(self, **kwargs) -> None:
        self.photos.append(kwargs)

    async def set_message_reaction(self, *, chat_id: int, message_id: int, reaction: list) -> None:
        if self.raise_reaction_bad_request:
            raise TelegramBadRequest(method=object(), message="restricted")
        self.reactions.append({"chat_id": chat_id, "message_id": message_id, "reaction": reaction})


def tg_message(
    chat_id: int,
    message_id: int,
    user_id: int,
    text: str,
    *,
    username: str = "alex",
    reply=None,
    is_bot: bool = False,
) -> SimpleNamespace:
    user = SimpleNamespace(id=user_id, is_bot=is_bot, username=username, first_name="Alex", last_name="")
    return SimpleNamespace(chat=SimpleNamespace(id=chat_id), message_id=message_id, from_user=user, text=text, caption=None, date=1_700_000_000, reply_to_message=reply, entities=[], caption_entities=[])


def make_app(tmp_path: Path, config: AppConfig, bot: FakeTelegramBot, clock: FakeClock) -> tuple[TelegramApp, SQLiteStorage, BotEngine, PersonaRegistry]:
    storage = SQLiteStorage(tmp_path / "telegram.db")
    personas = PersonaRegistry(Path("personas"))
    engine = BotEngine(storage, personas, DummyLLMProvider(), TelegramSink(bot), clock, bot_user_id=777, bot_username="friend_dev_bot")
    app = TelegramApp(config, engine, personas, 777, "friend_dev_bot")
    return app, storage, engine, personas


def test_normalize_reaction_accepts_standard_and_strips_vs16() -> None:
    assert normalize_reaction("👍") == "👍"
    assert normalize_reaction("👀") == "👀"
    assert normalize_reaction("🔥") == "🔥"
    assert normalize_reaction("🗿") == "🗿"
    assert normalize_reaction("❤️") == "❤"
    assert normalize_reaction("❤️‍🔥") == "❤‍🔥"
    assert normalize_reaction("✍️") == "✍"
    assert normalize_reaction("🤷‍♂️") == "🤷‍♂"
    assert [normalize_reaction(x) for x in ("💀", "😂", "🤖", "✨", "", None, "👍🔥")] == [None] * 7


def test_bot_mention_requires_a_word_boundary() -> None:
    partial = map_telegram_message(tg_message(1, 1, 7, "@friend_dev_bot_extra"), bot_id=777, bot_username="friend_dev_bot")
    exact = map_telegram_message(tg_message(1, 2, 7, "Hi @FRIEND_DEV_BOT!"), bot_id=777, bot_username="friend_dev_bot")
    assert partial is not None and not partial.is_bot_mentioned
    assert exact is not None and exact.is_bot_mentioned


def test_external_bot_mapping_obeys_ingress_flags() -> None:
    external = tg_message(1, 1, 99, "hello", username="quiz_bot", is_bot=True)
    assert map_telegram_message(
        external, bot_id=777, bot_username="friend_dev_bot"
    ) is None

    mapped = map_telegram_message(
        external,
        bot_id=777,
        bot_username="friend_dev_bot",
        allow_other_bots=True,
    )
    assert mapped is not None
    assert mapped.is_external_bot is True
    assert mapped.is_from_bot is False

    own = tg_message(1, 2, 777, "hello", is_bot=True)
    assert map_telegram_message(
        own,
        bot_id=777,
        bot_username="friend_dev_bot",
        allow_other_bots=True,
    ) is None


def test_forward_origin_labels_are_mapped() -> None:
    forwarded = tg_message(1, 3, 7, "forwarded")
    forwarded.forward_origin = SimpleNamespace(
        sender_user=SimpleNamespace(first_name="Sam", last_name="Lee", username="samlee"))
    mapped = map_telegram_message(
        forwarded, bot_id=777, bot_username="friend_dev_bot")
    assert mapped is not None and mapped.forwarded_from == "Sam Lee"

    legacy = tg_message(1, 4, 7, "forwarded")
    legacy.forward_from_chat = SimpleNamespace(title="Old Channel")
    mapped_legacy = map_telegram_message(
        legacy, bot_id=777, bot_username="friend_dev_bot")
    assert mapped_legacy is not None and mapped_legacy.forwarded_from == "Old Channel"


@pytest.mark.asyncio
async def test_sink_download_fails_closed_and_send_text_returns_or_reports_id() -> None:
    class RetryBot(FakeTelegramBot):
        async def send_message(
            self, *, chat_id: int, text: str, reply_to_message_id: int | None = None,
            parse_mode: str | None = None, reply_markup=None,
        ):
            if reply_to_message_id is not None:
                raise TelegramBadRequest(method=object(), message="invalid reply")
            return SimpleNamespace(message_id=42)

        async def download(self, file, destination=None):
            raise RuntimeError("download failed")

    class FailedBot(FakeTelegramBot):
        async def send_message(
            self, *, chat_id: int, text: str, reply_to_message_id: int | None = None,
            parse_mode: str | None = None, reply_markup=None,
        ):
            raise TelegramAPIError(method=object(), message="send failed")

    sink = TelegramSink(RetryBot())
    assert await sink.fetch_media_bytes("file") is None
    assert await sink.send_text(1, "hello", reply_to_message_id=7) == 42
    assert await TelegramSink(FailedBot()).send_text(1, "hello") == 0


@pytest.mark.asyncio
async def test_policy_and_sink_ignore_non_standard_reactions() -> None:
    policy = SocialPolicy()
    decision = GatekeeperDecision(action="react", urge=8, emoji="💀")
    filtered = policy.apply_energy_gate(-1, decision, 1_700_000_000, hard_trigger=True)
    assert filtered.action == "ignore"
    assert policy.current_energy(-1, 1_700_000_000) == 1.0
    bot = FakeTelegramBot()
    sink = TelegramSink(bot)
    await sink.send_reaction(-1, 1, "💀")
    assert bot.reactions == []
    await sink.send_reaction(-1, 1, "❤️")
    assert len(bot.reactions) == 1
    assert bot.reactions[0]["reaction"] == [ReactionTypeEmoji(emoji="❤")]
    bot.raise_reaction_bad_request = True
    await sink.send_reaction(-1, 1, "👍")


@pytest.mark.asyncio
async def test_unauthorized_chat_blocked_before_storage_or_llm(tmp_path: Path) -> None:
    bot, config = FakeTelegramBot(), AppConfig(allowed_chat_ids=frozenset({-100999}), admin_user_ids=frozenset({42}))
    app, storage, _engine, _personas = make_app(tmp_path, config, bot, FakeClock())
    result = await app.handle_tg_message(tg_message(-100111, 1, 7, "hello"))
    assert result == "unauthorized_chat"
    assert storage.count_messages(-100111) == 0
    assert bot.messages == []
    result = await app.handle_tg_message(tg_message(-100111, 2, 42, "/chatid"))
    assert result == "chatid"
    assert bot.messages[-1]["text"] == "chat_id=-100111 user_id=42"
    assert storage.count_messages(-100111) == 0
    storage.close()


@pytest.mark.asyncio
async def test_admin_persona_hot_swap_and_other_bot_command_ignored(tmp_path: Path) -> None:
    bot = FakeTelegramBot()
    config = AppConfig(allowed_chat_ids=frozenset({-100999}), admin_user_ids=frozenset({42}))
    app, storage, _engine, personas = make_app(tmp_path, config, bot, FakeClock())
    result = await app.handle_tg_message(tg_message(-100999, 1, 7, "/persona cynic"))
    assert result == "unauthorized_admin"
    assert personas.current.slug == "default"
    result = await app.handle_tg_message(tg_message(-100999, 2, 42, "/persona@friend_dev_bot cynic"))
    assert result == "persona"
    assert personas.get_for_chat(-100999).slug == "cynic"
    assert personas.get_for_chat(-100999).name == "Riku"
    assert personas.get_for_chat(-100998).slug == "default"
    assert "Switched persona" in bot.messages[-1]["text"]
    assert storage.count_messages(-100999) == 0
    result = await app.handle_tg_message(tg_message(-100999, 3, 42, "/persona@some_other_bot cynic"))
    assert result == "ignored_command"
    assert len(bot.messages) == 1
    storage.close()


@pytest.mark.asyncio
async def test_external_bots_cannot_run_slash_commands(tmp_path: Path) -> None:
    bot = FakeTelegramBot()
    config = AppConfig(
        allowed_chat_ids=frozenset({-100999}),
        admin_user_ids=frozenset({42}),
        allow_other_bots=True,
    )
    app, storage, _engine, _personas = make_app(tmp_path, config, bot, FakeClock())
    for index, command in enumerate(
        ("/persona cynic", "/status", "/bots off", "/chatid"), start=1
    ):
        result = await app.handle_tg_message(
            tg_message(
                -100999, index, 99, command, username="quiz_bot", is_bot=True
            )
        )
        assert result == "ignored_bot_command"
    assert storage.count_messages(-100999) == 0
    assert bot.messages == []
    storage.close()


@pytest.mark.asyncio
async def test_admin_bots_commands_toggle_ingress_and_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bot = FakeTelegramBot()
    config = AppConfig(
        allowed_chat_ids=frozenset({-100999}), admin_user_ids=frozenset({42})
    )
    app, storage, engine, _personas = make_app(tmp_path, config, bot, FakeClock())
    external = lambda mid: tg_message(
        -100999, mid, 99, "ordinary bot chatter",
        username="quiz_bot", is_bot=True,
    )

    assert await app.handle_tg_message(external(1)) == "ignored_bot"
    assert await app.handle_tg_message(tg_message(-100999, 2, 42, "/bots on")) == "bots"
    assert app.allow_other_bots is True
    assert await app.handle_tg_message(external(3)) == "enqueued"
    stored = storage.get_message_by_id(-100999, 3)
    assert stored is not None and stored.is_external_bot and not stored.is_from_bot

    engine.policy.get_state(-100999).bot_replies_since_human = 1
    assert await app.handle_tg_message(tg_message(-100999, 4, 42, "/bots off")) == "bots"
    assert app.allow_other_bots is False
    assert engine.policy.get_state(-100999).pending_count == 0
    assert engine.policy.get_state(-100999).bot_replies_since_human == 1
    assert await app.handle_tg_message(external(5)) == "ignored_bot"

    monkeypatch.setattr(
        "bot.telegram_app.load_config",
        lambda: AppConfig(
            allow_other_bots=True, max_bot_replies_without_human=2
        ),
    )
    assert await app.handle_tg_message(
        tg_message(-100999, 6, 42, "/bots reload")
    ) == "bots"
    assert app.allow_other_bots is True
    assert engine.policy.config.max_bot_replies_without_human == 2
    assert await app.handle_tg_message(external(7)) == "enqueued"
    storage.close()


@pytest.mark.asyncio
async def test_empty_admin_list_denies_persona_command(tmp_path: Path) -> None:
    bot = FakeTelegramBot()
    config = AppConfig(allowed_chat_ids=frozenset({-100999}), admin_user_ids=frozenset())
    app, storage, _engine, personas = make_app(tmp_path, config, bot, FakeClock())

    result = await app.handle_tg_message(tg_message(-100999, 1, 42, "/persona cynic"))

    assert result == "unauthorized_admin"
    assert personas.get_for_chat(-100999).slug == "default"
    assert bot.messages == []
    storage.close()


@pytest.mark.asyncio
async def test_group_mention_and_reply_to_bot_flow_end_to_end(tmp_path: Path) -> None:
    bot = FakeTelegramBot()
    config = AppConfig(allowed_chat_ids=frozenset({-100999}), admin_user_ids=frozenset())
    app, storage, _engine, _personas = make_app(tmp_path, config, bot, FakeClock())
    mentioned = tg_message(-100999, 10, 7, "@friend_dev_bot thoughts")
    assert await app.handle_tg_message(mentioned) == "enqueued"
    assert bot.chat_actions[-1] == {"chat_id": -100999, "action": "typing"}
    assert "[Medved/dummy]" in bot.messages[-1]["text"]
    reply_user = SimpleNamespace(id=777, is_bot=False)
    reply_obj = SimpleNamespace(message_id=10, from_user=reply_user)
    reply = tg_message(-100999, 11, 8, "seriously", reply=reply_obj)
    mapped = map_telegram_message(reply, bot_id=777, bot_username="friend_dev_bot", storage=storage)
    assert mapped is not None and mapped.is_reply_to_bot
    assert await app.handle_tg_message(reply) == "enqueued"
    assert "[Medved/dummy]" in bot.messages[-1]["text"]
    storage.close()
