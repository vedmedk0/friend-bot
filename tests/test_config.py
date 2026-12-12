import pytest

from bot.config import ConfigError, load_config


def test_default_dummy_config() -> None:
    config = load_config(environ={}, env_file=None)
    assert config.llm_mode == "dummy"
    assert config.allowed_chat_ids == frozenset()
    assert config.openrouter_gatekeeper_reasoning == "low"
    assert config.openrouter_actor_reasoning == "medium"
    assert config.openrouter_rpg_reasoning == "medium"
    assert config.openrouter_rpg_model == config.openrouter_actor_model
    assert config.openrouter_jobs_reasoning == "medium"
    assert config.rpg_action_window_seconds == 60.0
    assert config.rpg_idle_reset_hours == 12.0
    assert config.allow_other_bots is False
    assert config.max_bot_replies_without_human == 1


def test_external_bot_config_flags() -> None:
    config = load_config(
        environ={
            "ALLOW_OTHER_BOTS": " true ",
            "MAX_BOT_REPLIES_WITHOUT_HUMAN": "2",
        },
        env_file=None,
    )
    assert config.allow_other_bots is True
    assert config.max_bot_replies_without_human == 2


@pytest.mark.parametrize(
    "value",
    ["-1", "invalid"],
)
def test_invalid_max_bot_replies_without_human(value: str) -> None:
    with pytest.raises(ConfigError, match="MAX_BOT_REPLIES_WITHOUT_HUMAN"):
        load_config(
            environ={"MAX_BOT_REPLIES_WITHOUT_HUMAN": value},
            env_file=None,
        )


def test_reasoning_effort_off_is_normalized_to_none() -> None:
    config = load_config(
        environ={
            "OPENROUTER_GATEKEEPER_REASONING": " OFF ",
            "OPENROUTER_ACTOR_REASONING": "false",
            "OPENROUTER_JOBS_REASONING": "0",
        },
        env_file=None,
    )
    assert config.openrouter_gatekeeper_reasoning == "none"
    assert config.openrouter_actor_reasoning == "none"
    assert config.openrouter_jobs_reasoning == "none"


@pytest.mark.parametrize(
    "name",
    [
        "OPENROUTER_GATEKEEPER_REASONING",
        "OPENROUTER_ACTOR_REASONING",
        "OPENROUTER_JOBS_REASONING",
    ],
)
def test_invalid_reasoning_effort(name: str) -> None:
    with pytest.raises(ConfigError, match=name):
        load_config(environ={name: "extreme"}, env_file=None)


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
