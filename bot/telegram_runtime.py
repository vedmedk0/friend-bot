import logging

from bot.clock import SystemClock
from bot.config import AppConfig, ConfigError, load_config
from bot.contracts import AudioTranscriber, IncomingMessage, LLMProvider
from bot.engine import BotEngine
from bot.jobs import BotJobs, JobsConfig
from bot.llm_dummy import DummyLLMProvider, FixtureLLMProvider
from bot.llm_openrouter import OpenRouterLLMProvider
from bot.media_stt import DummyAudioTranscriber, OpenRouterAudioTranscriber
from bot.memory_store import MemoryStore
from bot.persona import PersonaRegistry
from bot.policy import PolicyConfig, SocialPolicy
from bot.rpg_contracts import RpgLLMProvider
from bot.rpg_engine import RpgEngine, RpgEngineConfig
from bot.rpg_llm import DummyRpgLLMProvider, OpenRouterRpgLLMProvider
from bot.rpg_storage import RpgStorage
from bot.storage import SQLiteStorage
from bot.telegram_io import TelegramSink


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


def create_rpg_llm_provider(config: AppConfig) -> RpgLLMProvider:
    if config.llm_mode == "openrouter":
        return OpenRouterRpgLLMProvider(
            api_key=config.openrouter_api_key,
            base_url=config.openrouter_base_url,
            model=config.openrouter_rpg_model,
            reasoning_effort=config.openrouter_rpg_reasoning,
        )
    return DummyRpgLLMProvider()


def _save_rpg_campaign_marker(
    storage: SQLiteStorage, chat_id: int, title: str, timestamp: float
) -> None:
    marker = IncomingMessage(
        chat_id=chat_id,
        message_id=storage.next_negative_message_id(chat_id),
        user_id=0,
        username="rpg",
        display_name="RPG",
        text=f"[RPG] Campaign started: {title}",
        timestamp=timestamp,
        is_external_bot=True,
    )
    storage.save_message(marker, is_from_bot=False)


async def run_polling(config: AppConfig | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    cfg = config or load_config()
    if not cfg.tg_bot_token or "replace_with" in cfg.tg_bot_token:
        raise ConfigError("TG_BOT_TOKEN is required")
    storage = SQLiteStorage(cfg.db_path)
    personas = PersonaRegistry(cfg.personas_dir, cfg.default_persona)
    llm = create_llm_provider(cfg)
    rpg_llm = create_rpg_llm_provider(cfg)
    from bot.telegram_app import Bot, TelegramApp, build_dispatcher

    bot = Bot(token=cfg.tg_bot_token)
    engine: BotEngine | None = None
    jobs: BotJobs | None = None
    rpg_engine: RpgEngine | None = None
    app = None
    transcriber = create_transcriber(cfg)
    try:
        me = await bot.get_me()
        bot_username = me.username or cfg.bot_username
        memory_store = MemoryStore(storage.conn)
        rpg_storage = RpgStorage(storage.conn)
        sink = TelegramSink(bot)
        engine = BotEngine(
            storage,
            personas,
            llm,
            sink,
            SystemClock(),
            bot_user_id=me.id,
            bot_username=bot_username,
            timezone=cfg.timezone,
            context_limit=cfg.context_limit,
            memory_recall_limit=cfg.memory_recall_limit,
            policy=SocialPolicy(
                PolicyConfig(
                    hard_trigger_debounce_seconds=2.5,
                    max_bot_replies_without_human=cfg.max_bot_replies_without_human,
                )
            ),
            auto_schedule=True,
            memory_store=memory_store,
            media_fetcher=sink,
            transcriber=transcriber,
        )
        jobs = BotJobs(
            storage=storage,
            memory_store=memory_store,
            persona_registry=personas,
            llm=llm,
            sink=engine.sink,
            clock=engine.clock,
            policy=engine.policy,
            config=JobsConfig(timezone=cfg.timezone),
            bot_user_id=me.id,
            bot_username=bot_username,
        )
        rpg_engine = RpgEngine(
            rpg_storage,
            rpg_llm,
            engine.sink,
            engine.clock,
            admin_user_ids=cfg.admin_user_ids,
            config=RpgEngineConfig(
                action_window_seconds=cfg.rpg_action_window_seconds,
                idle_reset_hours=cfg.rpg_idle_reset_hours,
            ),
            on_campaign_started=lambda chat_id, title, timestamp: (
                _save_rpg_campaign_marker(storage, chat_id, title, timestamp)
            ),
        )
        app = TelegramApp(
            cfg,
            engine,
            personas,
            me.id,
            bot_username,
            jobs=jobs,
            rpg_engine=rpg_engine,
        )
        initial_chats = {
            cid
            for cid in (*cfg.allowed_chat_ids, *storage.get_known_chat_ids())
            if app._is_chat_allowed(cid)
        }
        jobs.start_background(initial_chats)
        await build_dispatcher(app).start_polling(bot, drop_pending_updates=True)
    finally:
        if jobs is not None:
            await jobs.aclose()
        if rpg_engine is not None:
            await rpg_engine.aclose()
        if app is not None:
            await app.pikcha.aclose()
        if engine is not None:
            await engine.aclose()
        aclose_llm = getattr(llm, "aclose", None)
        if callable(aclose_llm):
            await aclose_llm()
        aclose_rpg_llm = getattr(rpg_llm, "aclose", None)
        if callable(aclose_rpg_llm):
            await aclose_rpg_llm()
        aclose_transcriber = getattr(transcriber, "aclose", None)
        if callable(aclose_transcriber):
            await aclose_transcriber()
        storage.close()
        await bot.session.close()
