import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field


class ConfigError(ValueError):
    pass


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
    db_path: Path = Path("data/bot.db")
    personas_dir: Path = Path("personas")
    default_persona: str = "default"
    timezone: str = "Europe/Helsinki"
    bot_username: str = "friend_dev_bot"
    stt_enabled: bool = True
    openrouter_stt_model: str = "openai/whisper-large-v3-turbo"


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
        openrouter_actor_model=values.get(
            "OPENROUTER_ACTOR_MODEL",
            "deepseek/deepseek-v4.1-flash-1017",
        ),
        db_path=Path(values.get("DB_PATH", "data/bot.db")),
        personas_dir=Path(values.get("PERSONAS_DIR", "personas")),
        default_persona=values.get("DEFAULT_PERSONA", "default"),
        timezone=values.get("TIMEZONE", "Europe/Helsinki"),
        bot_username=username,
        stt_enabled=stt_enabled,
        openrouter_stt_model=values.get(
            "OPENROUTER_STT_MODEL", "openai/whisper-large-v3-turbo"
        ),
    )
