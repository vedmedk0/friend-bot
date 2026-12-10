from bot.contracts import (
    ChatContext,
    ChatSink,
    Clock,
    GatekeeperDecision,
    IncomingMessage,
    LLMProvider,
)
from bot.persona import PersonaRegistry
from bot.storage import SQLiteStorage


class BotEngine:
    def __init__(
        self,
        storage: SQLiteStorage,
        persona_registry: PersonaRegistry,
        llm: LLMProvider,
        sink: ChatSink,
        clock: Clock,
        *,
        bot_user_id: int = 0,
        bot_username: str = "friend_dev_bot",
        context_limit: int = 20,
    ) -> None:
        self.storage = storage
        self.persona_registry = persona_registry
        self.llm = llm
        self.sink = sink
        self.clock = clock
        self.bot_user_id = bot_user_id
        self.bot_username = bot_username.lstrip("@")
        self.context_limit = context_limit

    async def handle_message(
        self, msg: IncomingMessage
    ) -> GatekeeperDecision:
        inserted = self.storage.save_message(msg, is_from_bot=False)
        if not inserted:
            return GatekeeperDecision(
                action="ignore", urge=0, reason="duplicate message"
            )
        ctx = ChatContext(
            chat_id=msg.chat_id,
            persona=self.persona_registry.current,
            recent_messages=self.storage.get_recent_messages(
                msg.chat_id, limit=self.context_limit
            ),
        )
        decision = await self.llm.decide_gatekeeper(ctx)
        if decision.action == "react" and decision.emoji:
            target_id = (
                decision.target_message_id
                if decision.target_message_id is not None
                else msg.message_id
            )
            await self.sink.send_reaction(msg.chat_id, target_id, decision.emoji)
        elif decision.action == "reply":
            await self.sink.send_typing(msg.chat_id)
            reply_text = (await self.llm.generate_reply(ctx, decision)).strip()
            if reply_text:
                delay = min(3.0, max(0.4, len(reply_text) * 0.03))
                await self.clock.sleep(delay)
                await self.sink.send_text(
                    msg.chat_id,
                    reply_text,
                    reply_to_message_id=decision.target_message_id,
                )
                message_id = self.storage.next_synthetic_message_id(msg.chat_id)
                bot_msg = IncomingMessage(
                    chat_id=msg.chat_id,
                    message_id=message_id,
                    user_id=self.bot_user_id,
                    username=self.bot_username,
                    display_name=ctx.persona.name,
                    text=reply_text,
                    timestamp=self.clock.now(),
                    reply_to_message_id=decision.target_message_id,
                    is_bot_mentioned=False,
                    is_reply_to_bot=False,
                )
                self.storage.save_message(bot_msg, is_from_bot=True)
        return decision
