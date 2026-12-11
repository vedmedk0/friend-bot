import json  # isort: skip_file
from datetime import datetime
from typing import Any

from bot.contracts import ChatContext, GatekeeperDecision, IncomingMessage, MemoryItem, PersonaConfig, StanceRecord
from bot.transcript import format_transcript, _resolve_timezone
from bot.vision import filter_actor_visual_inputs

ALLOWED_PROMPT_EMOJIS = "👍 👎 ❤ 🔥 👏 😁 🤔 🤯 😱 🎉 🤩 🙏 👌 🤡 👀 💯 🤣 ⚡ 🏆 😭 🗿 😎 🤷 🫡 🤝"


def _current_local_time(ctx: ChatContext) -> str:
    if ctx.now_ts is None:
        return ""
    local = datetime.fromtimestamp(ctx.now_ts, tz=_resolve_timezone(ctx.timezone))
    return (
        f"current_local_time: {local.strftime('%Y-%m-%d %H:%M')} "
        f"({local.strftime('%A')}, {ctx.timezone})"
    )


def _base_persona_prefix(
    persona: PersonaConfig,
    monthly_lore: str = "",
    weekly_digest: str = "",
    *,
    include_initial_stances: bool = True,
    include_monthly_lore: bool = True,
) -> str:
    lines = [f"Character name: {persona.name}", f"Backstory: {persona.backstory}",
             f"Language hint: {persona.language_hint}", f"Maximum sentences: {persona.max_sentences}",
             "Style rules:", *[f"- {rule}" for rule in persona.style_rules]]
    if persona.aliases:
        lines.insert(1, f"Aliases / nicknames: {', '.join(persona.aliases)}")
    if include_initial_stances and persona.initial_stances:
        lines.append("Initial stances:")
        lines.extend(f"- {entity}: {opinion}" for entity, opinion in persona.initial_stances.items())
    if include_monthly_lore and monthly_lore:
        lines.extend(["Monthly lore:", monthly_lore])
    if weekly_digest:
        lines.extend(["Weekly digest:", weekly_digest])
    return "\n".join(lines)
def _stance_lines(ctx: ChatContext) -> str:
    if not ctx.relevant_stances:
        return ""
    values = [stance.model_dump() for stance in ctx.relevant_stances]
    return "\nrelevant_stances:\n" + json.dumps(values, ensure_ascii=False)
def _human_reply_rules(persona: PersonaConfig) -> str:
    return ("\nYou are a real human friend texting in Telegram, NEVER a helpful "
        f"AI assistant. Keep it to at most {persona.max_sentences} short sentences. "
        "NEVER use bullet lists, numbered lists, markdown headers, or assistant "
        'filler ("Sure!", "Great question", "As an AI", "Let me know if..."). '
        "Output ONLY raw chat message text: no JSON, no surrounding quotes, and "
        f"never prefix it with {persona.name}:.")


def build_gatekeeper_messages(ctx: ChatContext) -> list[dict[str, Any]]:
    system = _base_persona_prefix(ctx.persona, ctx.monthly_lore, ctx.weekly_digest,
        include_initial_stances=not ctx.stances_seeded, include_monthly_lore=False)
    system += (
        "\nYou are the social intuition filter for a real human participant in a "
        "friends' Telegram group. Most ordinary chatter is ignore. Use react "
        "sparingly with ONE emoji from: " + ALLOWED_PROMPT_EMOJIS
        + ". Never invent emojis like 💀 or 😂. Use reply only when addressed, "
        "provoked, genuinely amused/annoyed, or holding a strong opinion. "
        "If video/audio couldn't load or stream and has no [MENTIONED_YOU], "
        "choose ignore (or react only if caption/thumbnail/replies make the joke clear); "
        "never reply just to say media didn't load or ask for a summary. "
        "Messages marked (YOU) are your own earlier messages—never react or reply to your own (YOU) message. "
        'Output only a single valid JSON object matching {"action":"ignore"|"react"|"reply",'
        '"urge":0-10,"direct_address":bool,"emoji":string|null,"target_message_id":int|null,'
        '"memory_query":string|null,"reason":string,'
        '"image_descriptions":{"<msg_id>":"concise factual 1-line description '
        'of attached image"}}. Do not use markdown fences or add prose.'
        "Set memory_query to 2-4 keywords in the same language/script as the chat "
        "ONLY when recalling past group facts/events helps; otherwise null."
        " Set direct_address=true if a recent message addresses or replies to you "
        "(including inflected forms or aliases of your name), false for general chatter or homonyms."
    )
    current_time = _current_local_time(ctx)
    user = f"energy: {ctx.energy:.2f}{_stance_lines(ctx)}\nrecent_messages:\n"
    if current_time:
        user = f"{current_time}\n{user}"
    transcript = format_transcript(
        ctx.recent_messages,
        persona_name=ctx.persona.name,
        bot_username=ctx.bot_username,
        timezone=ctx.timezone,
    )
    if ctx.visual_inputs:
        ids = ", ".join(str(visual.message_id) for visual in ctx.visual_inputs)
        user += (
            transcript
            + f"\nAttached images in order for message_ids: [{ids}]. "
            'Fill image_descriptions using exact numeric string keys (e.g. {"104": "..."}).'
        )
        content: Any = [{"type": "text", "text": user}]
        content += [{"type": "image_url", "image_url": {"url": visual.data_url}} for visual in ctx.visual_inputs]
        return [{"role": "system", "content": system},
                {"role": "user", "content": content}]
    return [{"role": "system", "content": system},
            {"role": "user", "content": user + transcript}]


def build_actor_messages(ctx: ChatContext, decision: GatekeeperDecision) -> list[dict[str, Any]]:
    system = _base_persona_prefix(ctx.persona, ctx.monthly_lore, ctx.weekly_digest,
        include_initial_stances=not ctx.stances_seeded, include_monthly_lore=True)
    system += (
        "\nUnplayable Media Rule: NEVER mention being an AI or lacking audio/video "
        "support. When unplayable/unloaded video or audio appears: (1) ignore it if "
        "replying to something else; (2) if caption, thumbnail summary, or friends' "
        "replies give enough context, react to those clues naturally without mentioning "
        "loading issues or asking for a summary; (3) ONLY if directly [MENTIONED_YOU] "
        "about an unplayable clip with no context clues, briefly blame bad mobile data, "
        "Telegram buffering, or no headphones right now—and do not repeat excuses if "
        "you already made one in recent_messages."
    )
    system += (
        "\nRefer to friends by their display/first name rather than raw @handles "
        "unless tagging someone absent. Do not repeat a point or joke you already "
        "made in a (YOU) message."
    )
    system += ("\nIf a recalled memory starts with [fuzzy], treat it as a hazy "
               "half-forgotten memory (for example, \"didn't someone say something "
               "about...\") rather than stating it as a certain fact.")
    system += _human_reply_rules(ctx.persona)
    parts = [_current_local_time(ctx), _stance_lines(ctx).lstrip("\n")]
    if ctx.recalled_memories:
        parts.append("recalled_memories:\n" + "\n".join(
            f"- {memory.text}" for memory in ctx.recalled_memories))
    parts.append(f"gatekeeper_intent:\nreason: {decision.reason}\n"
                 f"target_message_id: {decision.target_message_id}")
    parts.append(
        "recent_messages:\n"
        + format_transcript(
            ctx.recent_messages,
            persona_name=ctx.persona.name,
            bot_username=ctx.bot_username,
            timezone=ctx.timezone,
        )
    )
    user = "\n".join(part for part in parts if part)
    visuals = filter_actor_visual_inputs(ctx, decision.target_message_id)
    if visuals:
        content: Any = [{"type": "text", "text": user}]
        content += [{"type": "image_url", "image_url": {"url": visual.data_url}} for visual in visuals]
        return [{"role": "system", "content": system},
                {"role": "user", "content": content}]
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
def build_silence_messages(ctx: ChatContext, hours_quiet: float) -> list[dict[str, str]]:
    system = _base_persona_prefix(ctx.persona, ctx.monthly_lore, ctx.weekly_digest,
        include_initial_stances=not ctx.stances_seeded, include_monthly_lore=True)
    system += ("\nDecide if there is a natural open loop, callback, or provocative "
        "take worth dropping into a quiet friend group. Stay quiet unless urge >= 7. "
        'Output only a single valid JSON object: {"should_speak":bool,"urge":0-10,'
        '"opening_text":string|null,"reason":string}. Do not use markdown fences '
        "or add prose.")
    user = (f"hours_quiet: {hours_quiet:.1f}{_stance_lines(ctx)}\nrecent_messages:\n"
            + format_transcript(
                ctx.recent_messages,
                persona_name=ctx.persona.name,
                bot_username=ctx.bot_username,
                timezone=ctx.timezone,
            ))
    current_time = _current_local_time(ctx)
    if current_time:
        user = f"{current_time}\n{user}"
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]
def build_reflection_messages(persona: PersonaConfig, day_messages: list[IncomingMessage],
    current_weekly_digest: str, current_stances: list[StanceRecord],
    current_monthly_lore: str = "", *, existing_memories: list[MemoryItem] | None = None,
) -> list[dict[str, str]]:
    system = _base_persona_prefix(persona, current_monthly_lore, current_weekly_digest)
    system += (
        "\nConsolidate today's chat into neutral 3rd-person weekly_digest (<=350 words, "
        f"referring to {persona.name} by name, never 'I'), optional 3rd-person "
        'monthly_lore, objective 3rd-person atomic new_memories [{"text":...,'
        f'"salience":1-10,"supersedes_memory_id":int|null}}], and subjective stance_updates from {persona.name}\'s '
        '[{"entity":...,"entity_type":"user"|"topic","affinity":-1.0..1.0,'
        '"opinion":...,"flexibility":0.0..1.0}]. Output only a single valid JSON object. '
        "Do not use markdown fences or add prose. "
        "Set monthly_lore to null unless durable long-term lore changed today; "
        "if updating, preserve still-relevant facts from existing_monthly_lore. "
        "Do not duplicate existing_memories; if an existing memory changed or was "
        "contradicted today, emit the updated fact in new_memories with "
        "supersedes_memory_id={<old_id>}."
    )
    stance_text = "\n".join(f"- {s.entity_type}: {s.entity} | affinity={s.affinity:.2f} | opinion={s.opinion} | flexibility={s.flexibility:.2f}" for s in current_stances) or "(no existing stances)"
    memory_text = "\n".join(f"- [id={memory.id}] {memory.text}" for memory in existing_memories or []) or "(none)"
    user = ("existing_weekly_digest:\n" + current_weekly_digest + "\nexisting_stances:\n"
            + stance_text + "\nexisting_monthly_lore:\n" + (current_monthly_lore or "(none)")
            + "\nexisting_memories:\n" + memory_text + "\nday_messages:\n"
            + format_transcript(day_messages, persona_name=persona.name, for_reflection=True))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
