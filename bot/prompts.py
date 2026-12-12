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
        f"AI assistant. Match length to the moment: 1-2 short sentences for quick "
        f"banter, reactions, or throwaway jokes, and up to {persona.max_sentences} "
        "sentences when directly asked a real question, explaining an opinion, or "
        "riffing on a story. Never write essay walls, bullet lists, numbered lists, "
        "or markdown headers. NEVER use assistant "
        'filler ("Sure!", "Great question", "As an AI", "Let me know if..."). '
        "Output ONLY raw chat message text: no JSON, no surrounding quotes, and "
        f"never prefix it with {persona.name}:.")


def build_gatekeeper_messages(ctx: ChatContext) -> list[dict[str, Any]]:
    system = _base_persona_prefix(ctx.persona, ctx.monthly_lore, ctx.weekly_digest,
        include_initial_stances=not ctx.stances_seeded, include_monthly_lore=False)
    system += (
        "\nYou are the social intuition filter for a real human participant in a "
        "friends' Telegram group. You are a real friend in the group and are genuinely "
        "interested in what friends are talking about, not a passive lurker waiting "
        "only for personal pet stances. Engage with work/life updates, plans, stories, "
        "media, games, tech, shared problems, and ordinary group debates when a natural "
        "take or short curious follow-up fits. relevant_stances are optional background "
        "flavor: never abstain because the list is empty, and never force a reply merely "
        "because a stance keyword appeared casually. Calibrate urge as follows: "
        "7-10 for direct address/reply or a huge group moment/question aimed at everyone; "
        "5-7 for active engaging group discussion where a real friend would naturally "
        "chime in with a take, dry joke, or brief curious question; 4-5 for mild "
        "amusement or acknowledgment better suited to one react emoji; 0-3 to ignore "
        "1-on-1 exchanges clearly directed at another user, dry logistics or one-word "
        "acks, unloaded media without [MENTIONED_YOU], or threads where you just spoke "
        "in (YOU) and have nothing fresh to add. When reentry_active is true because "
        "you have been quiet for hours and friends are having a real discussion, lean "
        "toward reply with urge 5-7 once a substantive topic is on the table. "
        "Use react sparingly with ONE emoji from: " + ALLOWED_PROMPT_EMOJIS
        + ". Never invent emojis like 💀 or 😂. "
        "If video/audio couldn't load or stream and has no [MENTIONED_YOU], "
        "choose ignore (or react only if caption/thumbnail/replies make the joke clear); "
        "never reply just to say media didn't load or ask for a summary. "
        "Messages marked (YOU) are your own earlier messages—never react or reply to your own (YOU) message. "
        "Evaluate ONLY the new/unread messages below the "
        "--- NEW UNREAD MESSAGES --- divider when it is present, when deciding "
        "action, direct_address, and target_message_id. Never re-answer older "
        "messages above (YOU) or above the unread divider. "
        'Whenever action is "react" or "reply", target_message_id MUST be set '
        "to the exact integer msg# of the target; never null and never a (YOU) message. "
        'Output only a single valid JSON object matching {"action":"ignore"|"react"|"reply",'
        '"urge":0-10,"direct_address":bool,"emoji":string|null,"target_message_id":int|null,'
        '"memory_query":string|null,"reason":string,'
        '"image_descriptions":{"<msg_id>":"concise factual 1-line description '
        'of attached image"}}. Do not use markdown fences or add prose.'
        "Set memory_query to 2-4 keywords in the same language/script as the chat "
        "ONLY when a new unread message explicitly references or depends on a "
        "specific past group event, bet, promise, or fact; keep it null for ordinary "
        "banter, opinions, or jokes. weekly_digest and relevant_stances are passive "
        "background—do not trigger reply just because a background digest topic "
        "exists unless the new unread messages actively discuss it and warrant "
        "jumping in."
        " Set direct_address=true if a recent message addresses or replies to you "
        "(including inflected forms or aliases of your name), false for general chatter or homonyms. "
        "If a message has (reply->msg#... by <OtherUser>) or continues a 1-on-1 "
        "exchange between two other users, second-person pronouns (you, ты, вы) "
        "and unaddressed questions are directed at that user, NOT at you "
        "(direct_address=false, usually ignore)."
        " Speakers marked [BOT] are other Telegram bots; ignore routine/automated "
        "bot output and never get baited into back-and-forth bot arguments."
    )
    current_time = _current_local_time(ctx)
    hours_since = (
        f"{ctx.hours_since_bot_spoke:.1f}h"
        if ctx.hours_since_bot_spoke is not None
        else "unknown"
    )
    user = (
        f"energy: {ctx.energy:.2f}\n"
        f"hours_since_you_last_spoke: {hours_since}\n"
        f'reentry_active: {"true" if ctx.reentry_active else "false"}'
        f"{_stance_lines(ctx)}\nrecent_messages:\n"
    )
    if current_time:
        user = f"{current_time}\n{user}"
    transcript = format_transcript(
        ctx.recent_messages,
        persona_name=ctx.persona.name,
        bot_username=ctx.bot_username,
        timezone=ctx.timezone,
        unread_message_ids=ctx.unread_message_ids,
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
        "\nAnti-Fixation Rule: Monthly lore, Weekly digest, relevant_stances, and "
        "recalled_memories are passive background memory and minor personality color, "
        "not the character's entire identity. Backstory traits and stances are NEVER "
        "a reason to pivot back to snacks, kebabs, crypto, punctuality, or other pet "
        "topics. When friends discuss any everyday topic, engage directly with THAT "
        "topic: drop a natural take, riff on the story, or occasionally ask a short "
        "casual follow-up question like a curious friend, never like an interviewer or "
        "helpful AI assistant. Address only what is being talked about right now, and "
        "immediately let go of previous topics once friends move on."
    )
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
        " Respond specifically to target_message_id and the new unread turn; do "
        "not butt into human-to-human exchanges as if their 'you / ты' was about you."
        " Speakers marked [BOT] are other bots in the chat, not human friends—keep "
        "any reply to a [BOT] brief and never include '[BOT]' in your own text."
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
            unread_message_ids=ctx.unread_message_ids,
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
    system = _base_persona_prefix(
        persona,
        current_monthly_lore,
        current_weekly_digest,
        include_initial_stances=not bool(current_stances),
    )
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
        "supersedes_memory_id={<old_id>}. Keep weekly_digest centered on what the "
        "friends actually discussed, planned, and experienced, not on initial persona "
        "quirks. Emit stance_updates with entity_type=\"topic\" or \"user\" when new "
        "recurring topics, interests, or running jokes emerge in day_messages."
    )
    stance_text = "\n".join(f"- {s.entity_type}: {s.entity} | affinity={s.affinity:.2f} | opinion={s.opinion} | flexibility={s.flexibility:.2f}" for s in current_stances) or "(no existing stances)"
    memory_text = "\n".join(f"- [id={memory.id}] {memory.text}" for memory in existing_memories or []) or "(none)"
    user = ("existing_weekly_digest:\n" + current_weekly_digest + "\nexisting_stances:\n"
            + stance_text + "\nexisting_monthly_lore:\n" + (current_monthly_lore or "(none)")
            + "\nexisting_memories:\n" + memory_text + "\nday_messages:\n"
            + format_transcript(day_messages, persona_name=persona.name, for_reflection=True))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
