import asyncio
import logging
from typing import Any

from aiogram import Bot, Dispatcher, Router

from bot.clock import SystemClock
from bot.config import AppConfig, ConfigError, load_config
from bot.contracts import AudioTranscriber, LLMProvider
from bot.engine import BotEngine
from bot.jobs import BotJobs, JobsConfig
from bot.llm_dummy import DummyLLMProvider, FixtureLLMProvider
from bot.llm_openrouter import OpenRouterLLMProvider
from bot.media_stt import DummyAudioTranscriber, OpenRouterAudioTranscriber
from bot.memory_store import MemoryStore
from bot.persona import PersonaError, PersonaRegistry
from bot.policy import PolicyConfig, SocialPolicy
from bot.storage import SQLiteStorage
from bot.telegram_io import TelegramSink, map_telegram_message, parse_bot_command

logger = logging.getLogger(__name__)
class TelegramApp:
    def __init__(self, config: AppConfig, engine: BotEngine, personas: PersonaRegistry, bot_id: int, bot_username: str, jobs: BotJobs | None = None) -> None:
        self.config, self.engine, self.personas = config, engine, personas
        self.bot_id, self.bot_username = bot_id, bot_username
        self.allow_other_bots: bool = config.allow_other_bots
        self.jobs = jobs
        self.seen_chat_ids: set[int] = set(config.allowed_chat_ids)
    def _is_admin(self, user_id: int) -> bool:
        return bool(self.config.admin_user_ids) and user_id in self.config.admin_user_ids
    def _is_chat_allowed(self, chat_id: int) -> bool:
        return not self.config.allowed_chat_ids or chat_id in self.config.allowed_chat_ids
    async def handle_tg_message(self, tg_msg: Any) -> str | None:
        user = getattr(tg_msg, "from_user", None)
        if user is None or int(user.id) == self.bot_id:
            return None
        chat_id, user_id = tg_msg.chat.id, int(user.id)
        raw = (getattr(tg_msg, "text", None) or getattr(tg_msg, "caption", None) or "").strip()
        is_external_bot = bool(getattr(user, "is_bot", False))
        if is_external_bot:
            if parse_bot_command(raw, self.bot_username) is not None:
                return "ignored_bot_command"
            if not self.allow_other_bots:
                return "ignored_bot"
        has_media = any(getattr(tg_msg, name, None) is not None
                        for name in ("animation", "voice", "audio", "video_note", "video"))
        if not raw and getattr(tg_msg, "photo", None) is None and getattr(tg_msg, "sticker", None) is None and not has_media:
            return None
        cmd = parse_bot_command(raw, self.bot_username)
        if cmd and cmd[0] == "chatid" and (self._is_admin(user_id) or self._is_chat_allowed(chat_id)):
            reply = f"chat_id={chat_id} user_id={user_id}"
            await self.engine.sink.send_text(chat_id, reply, reply_to_message_id=tg_msg.message_id)
            return "chatid"
        if not self._is_chat_allowed(chat_id):
            logger.warning("Ignoring unauthorized chat_id=%s user_id=%s", chat_id, user_id)
            return "unauthorized_chat"
        self.seen_chat_ids.add(chat_id)
        if self.jobs is not None:
            self.jobs.register_chat(chat_id)
        if cmd is not None:
            name, arg = cmd
            if name == "__other_bot__":
                return "ignored_command"
            if name == "persona":
                if not self._is_admin(user_id):
                    return "unauthorized_admin"
                if not arg:
                    cur = self.personas.get_for_chat(chat_id)
                    slugs = ", ".join(self.personas.available_slugs())
                    text = f"Active persona: {cur.slug} ({cur.name}). Available: {slugs}"
                    await self.engine.sink.send_text(chat_id, text, reply_to_message_id=tg_msg.message_id)
                elif arg == "reload":
                    self.personas.reload()
                    cur = self.personas.get_for_chat(chat_id)
                    text = f"Reloaded personas. Active: {cur.slug} ({cur.name})"
                    await self.engine.sink.send_text(chat_id, text, reply_to_message_id=tg_msg.message_id)
                else:
                    try:
                        p = self.personas.set_for_chat(chat_id, arg.strip())
                        await self.engine.sink.send_text(chat_id, f"Switched persona to {p.slug} ({p.name}).")
                    except PersonaError:
                        slugs = ", ".join(self.personas.available_slugs())
                        await self.engine.sink.send_text(chat_id, f"Unknown persona '{arg}'. Available: {slugs}")
                return "persona"
            if name == "status":
                if not self._is_admin(user_id):
                    return "unauthorized_admin"
                cur = self.personas.get_for_chat(chat_id)
                now = self.engine.clock.now()
                energy = self.engine.policy.current_energy(chat_id, now)
                pending = self.engine.policy.get_state(chat_id).pending_count
                text = f"Persona: {cur.slug} ({cur.name}) | mode={self.config.llm_mode} | energy={energy:.2f} | pending={pending} | bots={'on' if self.allow_other_bots else 'off'}"
                await self.engine.sink.send_text(chat_id, text)
                return "status"
            if name == "bots":
                if not self._is_admin(user_id):
                    return "unauthorized_admin"
                state = self.engine.policy.get_state(chat_id)
                if not arg:
                    text = (
                        f"Other bots: {'on' if self.allow_other_bots else 'off'} | "
                        "max_bot_replies_without_human="
                        f"{self.engine.policy.config.max_bot_replies_without_human} | "
                        f"bot_streak={state.bot_replies_since_human}"
                    )
                elif arg.lower() == "on":
                    self.allow_other_bots = True
                    state.bot_replies_since_human = 0
                    text = "Other bots enabled."
                elif arg.lower() == "off":
                    self.allow_other_bots = False
                    self.engine._cancel_timer(chat_id)
                    self.engine.policy.clear_batch(chat_id)
                    text = "Other bots disabled."
                elif arg.lower() == "reload":
                    reloaded = load_config()
                    self.allow_other_bots = reloaded.allow_other_bots
                    self.engine.policy.config = self.engine.policy.config.model_copy(
                        update={
                            "max_bot_replies_without_human":
                                reloaded.max_bot_replies_without_human
                        }
                    )
                    self.personas.reload()
                    text = (
                        f"Reloaded settings: Other bots: "
                        f"{'on' if self.allow_other_bots else 'off'} | "
                        "max_bot_replies_without_human="
                        f"{self.engine.policy.config.max_bot_replies_without_human}"
                    )
                else:
                    text = "Usage: /bots [on|off|reload]"
                await self.engine.sink.send_text(
                    chat_id, text, reply_to_message_id=tg_msg.message_id
                )
                return "bots"
            return "ignored_command"
        incoming = map_telegram_message(
            tg_msg,
            bot_id=self.bot_id,
            bot_username=self.bot_username,
            storage=self.engine.storage,
            allow_other_bots=self.allow_other_bots,
        )
        if incoming is None:
            return None
        await self.engine.enqueue_message(incoming)
        return "enqueued"
def build_dispatcher(app: TelegramApp) -> Dispatcher:
    dp = Dispatcher()
    router = Router()

    @router.message()
    async def forward(message: Any) -> None:
        await app.handle_tg_message(message)

    dp.include_router(router)
    return dp


def create_llm_provider(config: AppConfig) -> LLMProvider:
    if config.llm_mode == "dummy":
        return DummyLLMProvider()
    if config.llm_mode == "fixture":
        return FixtureLLMProvider()
    if config.llm_mode == "openrouter":
        return OpenRouterLLMProvider(
            api_key=config.openrouter_api_key,
            base_url=config.openrouter_base_url,
            gatekeeper_model=config.openrouter_gatekeeper_model,
            actor_model=config.openrouter_actor_model,
            gatekeeper_reasoning=config.openrouter_gatekeeper_reasoning,
            actor_reasoning=config.openrouter_actor_reasoning,
            jobs_reasoning=config.openrouter_jobs_reasoning,
        )
    raise NotImplementedError("Unknown LLM mode")


def create_transcriber(config: AppConfig) -> AudioTranscriber | None:
    if not config.stt_enabled:
        return None
    if config.llm_mode == "openrouter":
        return OpenRouterAudioTranscriber(
            api_key=config.openrouter_api_key,
            base_url=config.openrouter_base_url,
            model=config.openrouter_stt_model,
        )
    return DummyAudioTranscriber()


async def run_polling(config: AppConfig | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    cfg = config or load_config()
    if not cfg.tg_bot_token or "replace_with" in cfg.tg_bot_token:
        raise ConfigError("TG_BOT_TOKEN is required")
    storage = SQLiteStorage(cfg.db_path)
    personas = PersonaRegistry(cfg.personas_dir, cfg.default_persona)
    llm = create_llm_provider(cfg)
    bot = Bot(token=cfg.tg_bot_token)
    engine: BotEngine | None = None
    jobs: BotJobs | None = None
    transcriber = create_transcriber(cfg)
    try:
        me = await bot.get_me()
        bot_username = me.username or cfg.bot_username
        memory_store = MemoryStore(storage.conn)
        sink = TelegramSink(bot)
        engine = BotEngine(storage, personas, llm, sink, SystemClock(), bot_user_id=me.id, bot_username=bot_username, timezone=cfg.timezone, context_limit=cfg.context_limit, memory_recall_limit=cfg.memory_recall_limit, policy=SocialPolicy(PolicyConfig(hard_trigger_debounce_seconds=2.5, max_bot_replies_without_human=cfg.max_bot_replies_without_human)), auto_schedule=True, memory_store=memory_store, media_fetcher=sink, transcriber=transcriber)
        jobs = BotJobs(storage=storage, memory_store=memory_store, persona_registry=personas, llm=llm, sink=engine.sink, clock=engine.clock, policy=engine.policy, config=JobsConfig(timezone=cfg.timezone), bot_user_id=me.id, bot_username=bot_username)
        app = TelegramApp(cfg, engine, personas, me.id, bot_username, jobs=jobs)
        initial_chats = {
            cid
            for cid in (*cfg.allowed_chat_ids, *storage.get_known_chat_ids())
            if app._is_chat_allowed(cid)
        }
        jobs.start_background(initial_chats)
        dp = build_dispatcher(app)
        await dp.start_polling(bot, drop_pending_updates=True)
    finally:
        if jobs is not None:
            await jobs.aclose()
        if engine is not None:
            await engine.aclose()
        aclose_llm = getattr(llm, "aclose", None)
        if callable(aclose_llm):
            await aclose_llm()
        aclose_transcriber = getattr(transcriber, "aclose", None)
        if callable(aclose_transcriber):
            await aclose_transcriber()
        storage.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(run_polling())
