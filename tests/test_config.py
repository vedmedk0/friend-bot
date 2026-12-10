import pytest

from bot.config import ConfigError, load_config


def test_default_dummy_config() -> None:
    config = load_config(environ={}, env_file=None)
    assert config.llm_mode == "dummy"
    assert config.allowed_chat_ids == frozenset()


def test_chat_ids_and_bot_username() -> None:
    config = load_config(
        environ={
            "ALLOWED_CHAT_IDS": "-100111, -100222 ",
            "BOT_USERNAME": "@my_bot",
        }
    )
    assert config.allowed_chat_ids == frozenset({-100111, -100222})
    assert config.bot_username == "my_bot"


def test_invalid_chat_id() -> None:
    with pytest.raises(ConfigError):
        load_config(environ={"ALLOWED_CHAT_IDS": "-100111,nope"})


@pytest.mark.parametrize("api_key", ["", "sk-or-v1-replace_me"])
def test_openrouter_requires_real_api_key(api_key: str) -> None:
    with pytest.raises(ConfigError):
        load_config(
            environ={
                "LLM_MODE": "openrouter",
                "OPENROUTER_API_KEY": api_key,
            }
        )
