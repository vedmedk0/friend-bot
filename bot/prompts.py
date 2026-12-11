import json
from typing import Any

from bot.contracts import (
    ChatContext,
    GatekeeperDecision,
    IncomingMessage,
    PersonaConfig,
    StanceRecord,
)
from bot.media_stt import format_media_tag

ALLOWED_PROMPT_EMOJIS = (
    "👍 👎 ❤ 🔥 👏 😁 🤔 🤯 😱 🎉 🤩 🙏 👌 🤡 👀 💯 🤣 ⚡ 🏆 "
    "😭 🗿 😎 🤷 🫡 🤝"
)

def format_transcript(messages: list[IncomingMessage]) -> str:
    if not messages:
        return "(no recent messages)"
    lines = []
    for message in messages:
        speaker = f"@{message.username}" if message.username else message.display_name
        reply = (f" (reply->msg#{message.reply_to_message_id})"
                 if message.reply_to_message_id is not None else "")
        mention = (" [MENTIONED_YOU]"
                   if message.is_bot_mentioned or message.is_reply_to_bot else "")
        text = message.text
        if message.media_kind is not None or message.photo_file_id:
            tag = format_media_tag(message)
            placeholders = {"[photo]", "[voice message]", "[audio]", "[video]", "[video message]"}
            text = tag if text in placeholders else f"{tag} {text}"
        lines.append(f"[msg#{message.message_id}]{reply}{mention} "
                     f"{speaker}: {text}")
    return "\n".join(lines)


def _base_persona_prefix(persona: PersonaConfig, monthly_lore: str = "",
                         weekly_digest: str = "") -> str:
    lines = [f"Character name: {persona.name}",
             f"Backstory: {persona.backstory}",
             f"Language hint: {persona.language_hint}",
             f"Maximum sentences: {persona.max_sentences}", "Style rules:",
             *[f"- {rule}" for rule in persona.style_rules]]
    if persona.initial_stances:
        lines.append("Initial stances:")
        lines.extend(f"- {entity}: {opinion}"
                     for entity, opinion in persona.initial_stances.items())
    if monthly_lore:
        lines.extend(["Monthly lore:", monthly_lore])
    if weekly_digest:
        lines.extend(["Weekly digest:", weekly_digest])
    return "\n".join(lines)


def _stance_lines(ctx: ChatContext) -> str:
    if not ctx.relevant_stances:
        return ""
    values = [stance.model_dump() for stance in ctx.relevant_stances]
    return "\nrelevant_stances:\n" + json.dumps(values, ensure_ascii=False)


def build_gatekeeper_messages(ctx: ChatContext) -> list[dict[str, Any]]:
    system = _base_persona_prefix(ctx.persona, ctx.monthly_lore, ctx.weekly_digest)
    system += ("\nYou are the social intuition filter for a real human participant "
        "in a friends' Telegram group. Most ordinary chatter is ignore. Use react "
        "sparingly with exactly ONE emoji from: " + ALLOWED_PROMPT_EMOJIS
        + ". Do not invent emojis such as 💀 or 😂. Use reply only when addressed, "
        "provoked, genuinely amused/annoyed, or holding a strong opinion. "
        'Output JSON-only matching {"action":"ignore"|"react"|"reply",'
        '"urge":0-10,"emoji":string|null,"target_message_id":int|null,'
        '"memory_query":string|null,"reason":string,'
        '"image_descriptions":{"<msg_id>":"concise factual 1-line description '
        'of attached image"}}')
    user = f"energy: {ctx.energy:.2f}{_stance_lines(ctx)}\nrecent_messages:\n"
    transcript = format_transcript(ctx.recent_messages)
    if ctx.visual_inputs:
        ids = ", ".join(f"msg#{visual.message_id}" for visual in ctx.visual_inputs)
        user += transcript + f"\nAttached images in order: {ids}. Fill image_descriptions for them."
        content: Any = [{"type": "text", "text": user}]
        content += [{"type": "image_url", "image_url": {"url": visual.data_url}}
                    for visual in ctx.visual_inputs]
        return [{"role": "system", "content": system},
                {"role": "user", "content": content}]
    return [{"role": "system", "content": system},
            {"role": "user", "content": user + transcript}]


def build_actor_messages(ctx: ChatContext,
                         decision: GatekeeperDecision) -> list[dict[str, Any]]:
    system = _base_persona_prefix(ctx.persona, ctx.monthly_lore, ctx.weekly_digest)
    system += ("\nUnplayable Media Rule: If a message shows video/audio couldn't load "
               "or stream, NEVER mention being an AI or lacking audio/video support—"
               "casually blame bad mobile data, Telegram buffering, or not having "
               "headphones right now, and ask what happened or for a quick text summary.")
    system += ("\nIf a recalled memory starts with [fuzzy], treat it as a hazy "
               "half-forgotten memory (for example, \"didn't someone say something "
               "about...\") rather than stating it as a certain fact.")
    system += ("\nYou are a real human friend texting in Telegram, NEVER a helpful "
        f"AI assistant. Keep it to at most {ctx.persona.max_sentences} short sentences. "
        "NEVER use bullet lists, numbered lists, markdown headers, or assistant "
        'filler ("Sure!", "Great question", "As an AI", "Let me know if..."). '
        "Output ONLY raw chat message text: no JSON, no surrounding quotes, and "
        f"never prefix it with {ctx.persona.name}:.")
    parts = [_stance_lines(ctx).lstrip("\n")]
    if ctx.recalled_memories:
        parts.append("recalled_memories:\n" + "\n".join(
            f"- {memory.text}" for memory in ctx.recalled_memories))
    parts.append(f"gatekeeper_intent:\nreason: {decision.reason}\n"
                 f"target_message_id: {decision.target_message_id}")
    parts.append("recent_messages:\n" + format_transcript(ctx.recent_messages))
    user = "\n".join(part for part in parts if part)
    if ctx.visual_inputs:
        content: Any = [{"type": "text", "text": user}]
        content += [{"type": "image_url", "image_url": {"url": visual.data_url}}
                    for visual in ctx.visual_inputs]
        return [{"role": "system", "content": system},
                {"role": "user", "content": content}]
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_silence_messages(ctx: ChatContext,
                           hours_quiet: float) -> list[dict[str, str]]:
    system = _base_persona_prefix(ctx.persona, ctx.monthly_lore, ctx.weekly_digest)
    system += ("\nDecide if there is a natural open loop, callback, or provocative "
        "take worth dropping into a quiet friend group. Stay quiet unless urge >= 7. "
        'Output JSON-only: {"should_speak":bool,"urge":0-10,'
        '"opening_text":string|null,"reason":string}')
    user = (f"hours_quiet: {hours_quiet:.1f}\nrecent_messages:\n"
            + format_transcript(ctx.recent_messages))
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def build_reflection_messages(persona: PersonaConfig,
    day_messages: list[IncomingMessage], current_weekly_digest: str,
    current_stances: list[StanceRecord]) -> list[dict[str, str]]:
    system = _base_persona_prefix(persona, "", current_weekly_digest)
    system += ("\nConsolidate today's chat from " + persona.name
        + "'s perspective into weekly_digest (<=350 words), optional monthly_lore, "
        'atomic new_memories [{"text":...,"salience":1-10}], and stance_updates '
        '[{"entity":...,"entity_type":"user"|"topic","affinity":-1.0..1.0,'
        '"opinion":...,"flexibility":0.0..1.0}]. Output JSON-only.')
    stance_text = "\n".join(
        f"- {s.entity_type}: {s.entity} | affinity={s.affinity:.2f}"
        f" | opinion={s.opinion} | flexibility={s.flexibility:.2f}"
        for s in current_stances) or "(no existing stances)"
    user = ("existing_weekly_digest:\n" + current_weekly_digest
            + "\nexisting_stances:\n" + stance_text
            + "\nday_messages:\n" + format_transcript(day_messages))
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]
