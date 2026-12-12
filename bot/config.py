import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, cast

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field


class ConfigError(ValueError):
    pass


ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh"]


class AppConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    llm_mode: Literal["dummy", "fixture", "openrouter"] = "dummy"
    tg_bot_token: str = ""
    allowed_chat_ids: frozenset[int] = Field(default_factory=frozenset)
    admin_user_ids: frozenset[int] = Field(default_factory=frozenset)
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_gatekeeper_model: str = "deepseek/deepseek-v4.1-flash-1017"
    openrouter_actor_model: str = "deepseek/deepseek-v4.1-flash-1017"
    openrouter_rpg_model: str = "deepseek/deepseek-v4.1-flash-1017"
    openrouter_gatekeeper_reasoning: ReasoningEffort = "low"
    openrouter_actor_reasoning: ReasoningEffort = "medium"
    openrouter_rpg_reasoning: ReasoningEffort = "medium"
    openrouter_jobs_reasoning: ReasoningEffort = "medium"
    rpg_action_window_seconds: float = Field(default=60.0, gt=0.0)
    rpg_idle_reset_hours: float = Field(default=12.0, ge=0.0)
    db_path: Path = Path("data/bot.db")
    personas_dir: Path = Path("personas")
    default_persona: str = "default"
    timezone: str = "Europe/Helsinki"
    bot_username: str = "friend_dev_bot"
    context_limit: int = Field(default=40, ge=5)
    memory_recall_limit: int = Field(default=8, ge=1)
    stt_enabled: bool = True
    openrouter_stt_model: str = "openai/whisper-large-v3-turbo"
    allow_other_bots: bool = False
    max_bot_replies_without_human: int = 1


def _integer_set(raw: str | None, name: str) -> frozenset[int]:
    if raw is None or not raw.strip():
        return frozenset()
    values: set[int] = set()
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            values.add(int(token))
        except ValueError as exc:
            raise ConfigError(f"{name} contains invalid integer: {token}") from exc
    return frozenset(values)


def _reasoning_effort(raw: str, name: str) -> ReasoningEffort:
    effort = raw.strip().lower()
    if effort in {"off", "false", "0", "disabled"}:
        effort = "none"
    if effort not in {"none", "minimal", "low", "medium", "high", "xhigh"}:
        raise ConfigError(f"invalid {name}: {effort}")
    return cast(ReasoningEffort, effort)


def load_config(
    environ: Mapping[str, str] | None = None,
    env_file: Path | None = None,
) -> AppConfig:
    explicit = os.environ if environ is None else environ
    file_values: dict[str, str | None] = {}
    selected_file = env_file if env_file is not None else (Path(".env") if environ is None else None)
    if selected_file is not None and selected_file.exists():
        file_values = dotenv_values(selected_file)

    values = {key: value for key, value in file_values.items() if value is not None}
    values.update(explicit)
    llm_mode = values.get("LLM_MODE", "dummy").strip().lower()
    if llm_mode not in {"dummy", "fixture", "openrouter"}:
        raise ConfigError(f"invalid LLM_MODE: {llm_mode}")

    token = values.get("TG_BOT_TOKEN", "").strip().strip('"').strip("'").strip()
    api_key = values.get("OPENROUTER_API_KEY", "").strip().strip('"').strip("'").strip()
    if llm_mode == "openrouter" and api_key in {"", "sk-or-v1-replace_me"}:
        raise ConfigError("OPENROUTER_API_KEY is required when LLM_MODE=openrouter")

    username = values.get("BOT_USERNAME", "friend_dev_bot").lstrip("@")
    stt_raw = values.get("STT_ENABLED", "true").strip().lower()
    stt_enabled = stt_raw in {"1", "true", "yes", "on"}
    allow_other_bots = values.get("ALLOW_OTHER_BOTS", "false").strip().lower() in {
        "1", "true", "yes", "on"
    }
    max_bot_replies_raw = values.get("MAX_BOT_REPLIES_WITHOUT_HUMAN", "1")
    try:
        max_bot_replies_without_human = int(max_bot_replies_raw)
    except ValueError as exc:
        raise ConfigError(
            "MAX_BOT_REPLIES_WITHOUT_HUMAN must be an integer"
        ) from exc
    if max_bot_replies_without_human < 0:
        raise ConfigError("MAX_BOT_REPLIES_WITHOUT_HUMAN must be >= 0")
    actor_model = values.get(
        "OPENROUTER_ACTOR_MODEL", "deepseek/deepseek-v4.1-flash-1017"
    )
    return AppConfig(
        llm_mode=llm_mode,
        tg_bot_token=token,
        allowed_chat_ids=_integer_set(values.get("ALLOWED_CHAT_IDS"), "ALLOWED_CHAT_IDS"),
        admin_user_ids=_integer_set(values.get("ADMIN_USER_IDS"), "ADMIN_USER_IDS"),
        openrouter_api_key=api_key,
        openrouter_base_url=values.get(
            "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
        ),
        openrouter_gatekeeper_model=values.get(
            "OPENROUTER_GATEKEEPER_MODEL",
            "deepseek/deepseek-v4.1-flash-1017",
        ),
        openrouter_actor_model=actor_model,
        openrouter_rpg_model=values.get("OPENROUTER_RPG_MODEL") or actor_model,
        openrouter_gatekeeper_reasoning=_reasoning_effort(
            values.get("OPENROUTER_GATEKEEPER_REASONING", "low"),
            "OPENROUTER_GATEKEEPER_REASONING",
        ),
        openrouter_actor_reasoning=_reasoning_effort(
            values.get("OPENROUTER_ACTOR_REASONING", "medium"),
            "OPENROUTER_ACTOR_REASONING",
        ),
        openrouter_rpg_reasoning=_reasoning_effort(
            values.get("OPENROUTER_RPG_REASONING", "medium"),
            "OPENROUTER_RPG_REASONING",
        ),
        openrouter_jobs_reasoning=_reasoning_effort(
            values.get("OPENROUTER_JOBS_REASONING", "medium"),
            "OPENROUTER_JOBS_REASONING",
        ),
        rpg_action_window_seconds=values.get("RPG_ACTION_WINDOW_SECONDS", 60.0),
        rpg_idle_reset_hours=values.get("RPG_IDLE_RESET_HOURS", 12.0),
        db_path=Path(values.get("DB_PATH", "data/bot.db")),
        personas_dir=Path(values.get("PERSONAS_DIR", "personas")),
        default_persona=values.get("DEFAULT_PERSONA", "default"),
        timezone=values.get("TIMEZONE", "Europe/Helsinki"),
        bot_username=username,
        context_limit=values.get("CONTEXT_LIMIT", 40),
        memory_recall_limit=values.get("MEMORY_RECALL_LIMIT", 8),
        stt_enabled=stt_enabled,
        openrouter_stt_model=values.get(
            "OPENROUTER_STT_MODEL", "openai/whisper-large-v3-turbo"
        ),
        allow_other_bots=allow_other_bots,
        max_bot_replies_without_human=max_bot_replies_without_human,
    )
