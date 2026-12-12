import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from bot.config import AppConfig, load_config
from bot.contracts import (
    ChatContext,
    GatekeeperDecision,
    IncomingMessage,
    LLMProvider,
    MemoryItem,
    PersonaConfig,
    StanceRecord,
    VisualInput,
)
from bot.llm_openrouter import OpenRouterLLMProvider, clean_actor_reply
from bot.prompts import (
    build_actor_messages,
    build_gatekeeper_messages,
    build_reflection_messages,
    build_silence_messages,
    format_transcript,
)
from bot.telegram_app import create_llm_provider, run_polling


def persona() -> PersonaConfig:
    return PersonaConfig(
        slug="mika",
        name="Mika",
        backstory="A sarcastic Helsinki friend.",
        style_rules=["Be brief", "Be playful"],
        max_sentences=2,
        initial_stances={"sauna": "good"},
    )


def message(index: int, text: str = "hello") -> IncomingMessage:
    return IncomingMessage(
        chat_id=-1,
        message_id=index,
        user_id=index,
        username="alex",
        display_name="Alex",
        text=text,
        timestamp=float(index),
    )


def context(count: int, energy: float) -> ChatContext:
    stance = StanceRecord(entity="sauna", opinion="important", affinity=0.8)
    return ChatContext(
        chat_id=-1,
        persona=persona(),
        recent_messages=[message(i, f"message {i}") for i in range(1, count + 1)],
        weekly_digest="weekly",
        monthly_lore="monthly",
        relevant_stances=[stance] if count > 2 else [],
        energy=energy,
    )


def test_static_system_prefix_identical_across_turns() -> None:
    ctx1 = context(2, 1.0)
    ctx2 = context(5, 0.4)
    decision = GatekeeperDecision(action="reply", urge=8, reason="addressed")
    gate1 = build_gatekeeper_messages(ctx1)
    gate2 = build_gatekeeper_messages(ctx2)
    actor1 = build_actor_messages(ctx1, decision)
    actor2 = build_actor_messages(ctx2, decision)
    assert gate1[0]["content"] == gate2[0]["content"]
    assert actor1[0]["content"] == actor2[0]["content"]
    assert "message 5" in gate2[1]["content"]
    assert "energy: 0.40" in gate2[1]["content"]


def test_transcript_formats_self_names_timestamps_and_gaps() -> None:
    bot_message = message(5, "earlier point").model_copy(
        update={
            "username": "friend_dev_bot",
            "display_name": "Pekka",
            "is_from_bot": True,
            "is_bot_mentioned": True,
            "timestamp": 1_704_067_200.0,
        }
    )
    later_message = message(6, "new topic").model_copy(
        update={
            "username": "alex123",
            "timestamp": bot_message.timestamp + 14 * 3600,
        }
    )

    transcript = format_transcript(
        [bot_message, later_message],
        persona_name="Pekka",
        bot_username="@friend_dev_bot",
        timezone="UTC",
    )

    assert "[00:00] [msg#5] Pekka (YOU): earlier point" in transcript
    assert "[MENTIONED_YOU]" not in transcript.splitlines()[0]
    assert "--- 14h later ---" in transcript
    assert "Alex (@alex123): new topic" in transcript


def test_transcript_formats_forward_attribution_and_reflection_media() -> None:
    forwarded = message(1, "check this").model_copy(
        update={"forwarded_from": "Original Sender", "is_bot_mentioned": True}
    )
    video = message(2, "[video]").model_copy(
        update={"media_kind": "video", "timestamp": 2.0}
    )
    voice = message(3, "[audio]").model_copy(
        update={"media_kind": "audio", "timestamp": 3.0}
    )

    transcript = format_transcript(
        [forwarded, video, voice],
        persona_name="Pekka",
        for_reflection=True,
    )

    assert "[forwarded from Original Sender] check this" in transcript
    assert "[MENTIONED_YOU]" in transcript
    assert "[msg#2] Alex: [video]" in transcript
    assert "[voice message]" in transcript
    assert "couldn't stream on network" not in transcript
    assert "couldn't load" not in transcript


def test_transcript_attributes_reply_targets_and_marks_unread_messages() -> None:
    older = message(4, "older context")
    parent = message(5, "Pekka's message").model_copy(
        update={"username": "pekka", "display_name": "Pekka"}
    )
    reply = message(6, "reply").model_copy(update={"reply_to_message_id": 5})

    transcript = format_transcript(
        [older, parent, reply],
        unread_message_ids=frozenset({5, 6}),
    )

    assert "(reply->msg#5 by Pekka)" in transcript
    assert "--- NEW UNREAD MESSAGES" in transcript

    bot_parent = parent.model_copy(
        update={"username": "friend_dev_bot", "is_from_bot": True}
    )
    self_reply = reply.model_copy(update={"reply_to_message_id": 5})
    self_transcript = format_transcript(
        [bot_parent, self_reply],
        persona_name="Pekka",
        bot_username="friend_dev_bot",
    )
    assert "(reply->msg#5 by YOU)" in self_transcript
    assert clean_actor_reply(
        "[msg#6] (reply->msg#5 by Alex) Mika: hi", "Mika"
    ) == "hi"


def test_chat_prompts_include_local_time_and_self_context() -> None:
    bot_message = message(1, "same old joke").model_copy(
        update={
            "username": "friend_dev_bot",
            "display_name": "Pekka",
            "is_from_bot": True,
            "timestamp": 1_704_067_200.0,
        }
    )
    ctx = context(1, 1.0).model_copy(
        update={
            "bot_username": "friend_dev_bot",
            "timezone": "UTC",
            "now_ts": 1_704_067_200.0,
            "recent_messages": [bot_message],
        }
    )
    decision = GatekeeperDecision(action="reply", urge=8)

    gatekeeper = build_gatekeeper_messages(ctx)
    actor = build_actor_messages(ctx, decision)
    silence = build_silence_messages(ctx, 12.0)

    assert "current_local_time: 2024-01-01 00:00 (Monday, UTC)" in gatekeeper[1]["content"]
    assert "current_local_time: 2024-01-01 00:00 (Monday, UTC)" in actor[1]["content"]
    assert "current_local_time: 2024-01-01 00:00 (Monday, UTC)" in silence[1]["content"]
    assert "Mika (YOU)" in actor[1]["content"]
    assert "never react or reply to your own (YOU) message" in gatekeeper[0]["content"]
    assert "rather than raw @handles" in actor[0]["content"]


def test_persona_prompts_avoid_duplicate_seeded_stances_and_gatekeeper_lore() -> None:
    ctx = context(2, 1.0).model_copy(update={"stances_seeded": True})
    decision = GatekeeperDecision(action="reply", urge=8)
    gatekeeper = build_gatekeeper_messages(ctx)[0]["content"]
    actor = build_actor_messages(ctx, decision)[0]["content"]
    silence = build_silence_messages(ctx, 12.0)[0]["content"]

    assert "Initial stances:" not in gatekeeper
    assert "monthly" not in gatekeeper
    assert "Initial stances:" not in actor
    assert "Monthly lore:\nmonthly" in actor
    assert "Initial stances:" not in silence
    assert "Monthly lore:\nmonthly" in silence
    assert "Set memory_query to 2-4 keywords" in gatekeeper
    assert "explicitly references or depends on a specific past group event" in gatekeeper
    assert "weekly_digest and relevant_stances are passive background" in gatekeeper
    assert "Anti-Fixation Rule" in actor
    assert "immediately let go of previous topics once friends move on" in actor


def test_reflection_prompt_includes_memory_ids_and_dedup_instruction() -> None:
    memory = MemoryItem(
        id=42, text="Sam owes Alex kebabs", created_at=1.0, last_recalled_at=1.0
    )
    messages = build_reflection_messages(
        persona(), [message(1, "Sam paid Alex back")], "", [],
        existing_memories=[memory],
    )

    assert "[id=42] Sam owes Alex kebabs" in messages[1]["content"]
    assert "supersedes_memory_id={<old_id>}" in messages[0]["content"]
    assert "Do not duplicate existing_memories" in messages[0]["content"]


def test_reflection_prompt_omits_initial_stances_when_stances_exist() -> None:
    stance = StanceRecord(entity="sauna", opinion="likes saunas")

    messages = build_reflection_messages(
        persona(),
        [message(1, "Sauna plans")],
        "",
        [stance],
    )

    assert "Initial stances:" not in messages[0]["content"]


def test_json_prompts_require_a_single_unfenced_json_object() -> None:
    ctx = context(2, 1.0)
    reflection = build_reflection_messages(persona(), ctx.recent_messages, "", [])
    for messages in (
        build_gatekeeper_messages(ctx),
        build_silence_messages(ctx, 12.0),
        reflection,
    ):
        prompt = messages[0]["content"]
        assert "JSON" in prompt
        assert "single valid JSON object" in prompt
        assert "Do not use markdown fences or add prose" in prompt
    assert "Output ONLY raw chat message text" not in build_silence_messages(ctx, 12.0)[0]["content"]


def test_actor_only_attaches_target_relevant_images() -> None:
    older_photo = message(1).model_copy(update={"photo_file_id": "photo:old"})
    ctx = context(15, 1.0).model_copy(update={
        "recent_messages": [older_photo, message(15)],
        "visual_inputs": [
            VisualInput(message_id=1, data_url="data:image/jpeg;base64,old"),
            VisualInput(message_id=15, data_url="data:image/jpeg;base64,target"),
        ],
    })
    messages = build_actor_messages(
        ctx, GatekeeperDecision(action="reply", target_message_id=15)
    )
    content = messages[1]["content"]
    image_urls = [
        part["image_url"]["url"]
        for part in content
        if part["type"] == "image_url"
    ]
    assert image_urls == ["data:image/jpeg;base64,target"]


def test_clean_actor_reply_strips_transcript_and_bot_prefixes() -> None:
    assert clean_actor_reply(
        '[msg#12] [MENTIONED_YOU] Pekka (YOU): "fair enough"',
        "Pekka",
        "friend_dev_bot",
    ) == "fair enough"
    assert clean_actor_reply("@friend_dev_bot: 'hello'", "Pekka", "friend_dev_bot") == "hello"


@pytest.mark.asyncio
async def test_gatekeeper_parses_fenced_json_and_filters_emojis() -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            content = '```json\n{"action":"react","urge":8,"emoji":"❤️",'
            content += '"target_message_id":5,"reason":"nice"}\n```'
        else:
            content = '{"action":"react","urge":8,"emoji":"💀","reason":"skull"}'
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}}]},
        )

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenRouterLLMProvider(
        api_key="secret", http_client=async_client
    )
    assert isinstance(provider, LLMProvider)
    ctx = context(2, 1.0)
    decision = await provider.decide_gatekeeper(ctx)
    assert decision.action == "react"
    assert decision.emoji == "❤"
    assert requests[0].headers["Authorization"] == "Bearer secret"
    assert json.loads(requests[0].content)["model"] == "deepseek/deepseek-v4.1-flash-1017"
    assert json.loads(requests[0].content)["max_tokens"] == 2048
    assert json.loads(requests[0].content)["reasoning"] == {"effort": "low"}
    assert "provider" not in json.loads(requests[0].content)
    assert json.loads(requests[0].content)["plugins"] == [{"id": "response-healing"}]
    dropped = await provider.decide_gatekeeper(ctx)
    assert dropped.action == "ignore"
    await provider.aclose()


@pytest.mark.asyncio
async def test_actor_reply_cleans_quotes_and_speaker_prefix() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        content = "\"Mika: no way i'm paying 14 euros for that\""
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenRouterLLMProvider(api_key="key", http_client=client)
    reply = await provider.generate_reply(
        context(2, 1.0),
        GatekeeperDecision(action="reply", urge=8, reason="addressed"),
    )
    assert reply == "no way i'm paying 14 euros for that"
    await provider.aclose()


@pytest.mark.asyncio
async def test_fail_closed_on_402_and_garbage_output() -> None:
    call = 0
    payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call
        call += 1
        payloads.append(json.loads(request.content))
        if call == 1:
            return httpx.Response(402, json={"error": "spend cap"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "sorry i forgot json"}}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenRouterLLMProvider(api_key="key", http_client=client)
    ctx = context(2, 1.0)
    assert (await provider.decide_gatekeeper(ctx)).action == "ignore"
    assert await provider.generate_reply(
        ctx, GatekeeperDecision(action="reply", urge=8)
    ) == ""
    silence = await provider.decide_silence_breaker(ctx, 13.0)
    assert silence.should_speak is False
    reflection = await provider.reflect_nightly(
        ctx.persona, ctx.recent_messages, "existing digest", []
    )
    assert reflection.weekly_digest == "existing digest"
    assert [payload["max_tokens"] for payload in payloads] == [2048, 2048, 2560, 8192]
    assert [payload["reasoning"] for payload in payloads] == [
        {"effort": "low"},
        {"effort": "medium"},
        {"effort": "medium"},
        {"effort": "medium"},
    ]
    assert all("provider" not in payload for payload in payloads)
    await provider.aclose()


@pytest.mark.asyncio
async def test_json_openrouter_payload_and_non_openrouter_routing_options() -> None:
    payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenRouterLLMProvider(api_key="key", http_client=client)
    await provider._chat(
        model="model", messages=[], temperature=0, max_tokens=10, json_mode=True
    )
    payload = payloads.pop()
    assert payload["reasoning"] == {"enabled": False}
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["provider"] == {"require_parameters": True}
    assert payload["plugins"] == [{"id": "response-healing"}]
    await provider._chat(
        model="model", messages=[], temperature=0, max_tokens=10, json_mode=True,
        reasoning_effort="low",
    )
    payload = payloads.pop()
    assert payload["reasoning"] == {"effort": "low"}
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["plugins"] == [{"id": "response-healing"}]
    assert "provider" not in payload
    await provider.aclose()

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenRouterLLMProvider(
        api_key="key", base_url="https://example.com/v1", http_client=client
    )
    await provider._chat(
        model="model", messages=[], temperature=0, max_tokens=10, json_mode=True
    )
    payload = payloads.pop()
    assert payload["response_format"] == {"type": "json_object"}
    assert "provider" not in payload
    assert "plugins" not in payload
    await provider.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 404])
async def test_reasoning_json_fallback_drops_response_format(
    status_code: int,
) -> None:
    payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        if len(payloads) == 1:
            return httpx.Response(status_code, json={"error": "unsupported format"})
        return httpx.Response(
            200,
            json={
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": '{"action":"reply","urge":8}'},
                }]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenRouterLLMProvider(api_key="key", http_client=client)
    decision = await provider.decide_gatekeeper(context(2, 1.0))

    assert decision.action == "reply"
    assert len(payloads) == 2
    assert payloads[0]["response_format"] == {"type": "json_object"}
    assert "response_format" not in payloads[1]
    assert payloads[1]["plugins"] == [{"id": "response-healing"}]
    assert payloads[1]["reasoning"] == {"effort": "low"}
    await provider.aclose()


@pytest.mark.asyncio
async def test_http_200_upstream_error_fails_closed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"error": {"message": "Provider error", "code": 502}},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenRouterLLMProvider(api_key="key", http_client=client)
    assert (await provider.decide_gatekeeper(context(2, 1.0))).action == "ignore"
    await provider.aclose()


@pytest.mark.asyncio
async def test_empty_json_completion_with_reasoning_logs_and_fails_closed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{
                    "finish_reason": "length",
                    "message": {"content": None, "reasoning": "thinking"},
                }]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenRouterLLMProvider(api_key="key", http_client=client)
    assert (await provider.decide_gatekeeper(context(2, 1.0))).action == "ignore"
    assert "anomalous completion" in caplog.text
    assert "reasoning=True" in caplog.text
    assert "gatekeeper failed closed" in caplog.text
    await provider.aclose()


@pytest.mark.asyncio
async def test_json_completion_recovers_object_from_reasoning() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "content": None,
                        "reasoning": '{"action":"reply","urge":8}',
                    },
                }]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenRouterLLMProvider(api_key="key", http_client=client)
    decision = await provider.decide_gatekeeper(context(2, 1.0))
    assert decision.action == "reply"
    assert decision.urge == 8
    await provider.aclose()


@pytest.mark.asyncio
async def test_gatekeeper_parses_text_blocks_in_list_content() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{
                    "message": {
                        "content": [
                            {"type": "image", "image_url": "ignored"},
                            {"type": "text", "text": '{"action":"reply","urge":8}'},
                        ]
                    }
                }]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenRouterLLMProvider(api_key="key", http_client=client)
    decision = await provider.decide_gatekeeper(context(2, 1.0))
    assert decision.action == "reply"
    assert decision.urge == 8
    await provider.aclose()


def test_config_strips_quotes_and_create_provider() -> None:
    config = load_config(
        environ={
            "TG_BOT_TOKEN": ' "123:abc" ',
            "LLM_MODE": "openrouter",
            "OPENROUTER_API_KEY": "'sk-or-v1-realkey'",
            "OPENROUTER_GATEKEEPER_REASONING": "low",
            "OPENROUTER_ACTOR_REASONING": "high",
            "OPENROUTER_JOBS_REASONING": "xhigh",
        },
        env_file=None,
    )
    assert config.tg_bot_token == "123:abc"
    assert config.openrouter_api_key == "sk-or-v1-realkey"
    provider = create_llm_provider(config)
    assert isinstance(provider, OpenRouterLLMProvider)
    assert provider.gatekeeper_reasoning == "low"
    assert provider.actor_reasoning == "high"
    assert provider.jobs_reasoning == "xhigh"


@pytest.mark.asyncio
async def test_run_polling_closes_session_on_401(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instances = []

    class FakeSession:
        def __init__(self) -> None:
            self.closed = False

        async def close(self) -> None:
            self.closed = True

    class FakeBot:
        def __init__(self, token: str) -> None:
            self.session = FakeSession()
            instances.append(self)

        async def get_me(self) -> SimpleNamespace:
            raise RuntimeError("unauthorized")

    monkeypatch.setattr("bot.telegram_app.Bot", FakeBot)
    config = AppConfig(
        llm_mode="openrouter",
        tg_bot_token="123:abc",
        openrouter_api_key="sk-or-v1-realkey",
        db_path=Path(":memory:"),
    )
    with pytest.raises(RuntimeError, match="unauthorized"):
        await run_polling(config)
    assert instances[0].session.closed is True
