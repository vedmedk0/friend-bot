from typing import Any

from bot.persona import PersonaError


class TelegramAppCommandHandlers:
    async def cmd_chatid(self, tg_msg: Any) -> str:
        user_id = int(tg_msg.from_user.id)
        chat_id = tg_msg.chat.id
        await self.engine.sink.send_text(
            chat_id,
            f"chat_id={chat_id} user_id={user_id}",
            reply_to_message_id=tg_msg.message_id,
        )
        return "chatid"

    async def cmd_rpg_start(self, tg_msg: Any, cmd_arg: str) -> str:
        await self.rpg_engine.start_game(
            tg_msg.chat.id, int(tg_msg.from_user.id), cmd_arg
        )
        return "rpg_start"

    async def cmd_rpg_enter(self, tg_msg: Any, cmd_arg: str) -> str:
        user = tg_msg.from_user
        user_id = int(user.id)
        first = getattr(user, "first_name", None) or ""
        last = getattr(user, "last_name", None) or ""
        display_name = " ".join(part for part in (first, last) if part)
        display_name = display_name or getattr(user, "username", None) or str(user_id)
        await self.rpg_engine.enter_game(
            tg_msg.chat.id,
            user_id,
            display_name,
            cmd_arg,
            username=getattr(user, "username", None) or "",
        )
        return "rpg_enter"

    async def cmd_rpg_action(
        self, tg_msg: Any, cmd_name: str, cmd_arg: str
    ) -> str:
        await self.rpg_engine.submit_action(
            tg_msg.chat.id, tg_msg.message_id, int(tg_msg.from_user.id), cmd_arg
        )
        return cmd_name

    async def cmd_rpg_lore(self, tg_msg: Any) -> str:
        await self.engine.sink.send_text(
            tg_msg.chat.id,
            self.rpg_engine.get_lore_message(tg_msg.chat.id),
            reply_to_message_id=tg_msg.message_id,
        )
        return "rpg_lore"

    async def cmd_rpg_status(self, tg_msg: Any, cmd_name: str) -> str:
        await self.engine.sink.send_text(
            tg_msg.chat.id,
            self.rpg_engine.get_status_message(tg_msg.chat.id),
            reply_to_message_id=tg_msg.message_id,
        )
        return cmd_name

    async def cmd_persona(self, tg_msg: Any, cmd_arg: str) -> str:
        chat_id = tg_msg.chat.id
        if not cmd_arg:
            cur = self.personas.get_for_chat(chat_id)
            slugs = ", ".join(self.personas.available_slugs())
            text = f"Active persona: {cur.slug} ({cur.name}). Available: {slugs}"
            await self.engine.sink.send_text(
                chat_id, text, reply_to_message_id=tg_msg.message_id
            )
        elif cmd_arg == "reload":
            self.personas.reload()
            cur = self.personas.get_for_chat(chat_id)
            text = f"Reloaded personas. Active: {cur.slug} ({cur.name})"
            await self.engine.sink.send_text(
                chat_id, text, reply_to_message_id=tg_msg.message_id
            )
        else:
            try:
                persona = self.personas.set_for_chat(chat_id, cmd_arg.strip())
                await self.engine.sink.send_text(
                    chat_id, f"Switched persona to {persona.slug} ({persona.name})."
                )
            except PersonaError:
                slugs = ", ".join(self.personas.available_slugs())
                await self.engine.sink.send_text(
                    chat_id, f"Unknown persona '{cmd_arg}'. Available: {slugs}"
                )
        return "persona"

    async def cmd_status(self, tg_msg: Any) -> str:
        chat_id = tg_msg.chat.id
        cur = self.personas.get_for_chat(chat_id)
        now = self.engine.clock.now()
        energy = self.engine.policy.current_energy(chat_id, now)
        pending = self.engine.policy.get_state(chat_id).pending_count
        text = (
            f"Persona: {cur.slug} ({cur.name}) | mode={self.config.llm_mode} | "
            f"energy={energy:.2f} | pending={pending} | "
            f"bots={'on' if self.allow_other_bots else 'off'}"
        )
        await self.engine.sink.send_text(chat_id, text)
        return "status"

    async def cmd_bots(self, tg_msg: Any, cmd_arg: str) -> str:
        chat_id = tg_msg.chat.id
        state = self.engine.policy.get_state(chat_id)
        if not cmd_arg:
            text = (
                f"Other bots: {'on' if self.allow_other_bots else 'off'} | "
                "max_bot_replies_without_human="
                f"{self.engine.policy.config.max_bot_replies_without_human} | "
                f"bot_streak={state.bot_replies_since_human}"
            )
        elif cmd_arg.lower() == "on":
            self.allow_other_bots = True
            state.bot_replies_since_human = 0
            text = "Other bots enabled."
        elif cmd_arg.lower() == "off":
            self.allow_other_bots = False
            self.engine._cancel_timer(chat_id)
            self.engine.policy.clear_batch(chat_id)
            text = "Other bots disabled."
        elif cmd_arg.lower() == "reload":
            reloaded = self._load_config()
            self.allow_other_bots = reloaded.allow_other_bots
            self.engine.policy.config = self.engine.policy.config.model_copy(
                update={
                    "max_bot_replies_without_human": (
                        reloaded.max_bot_replies_without_human
                    )
                }
            )
            self.personas.reload()
            text = (
                f"Reloaded settings: Other bots: "
                f"{'on' if self.allow_other_bots else 'off'} | "
                "max_bot_replies_without_human="
                f"{self.engine.policy.config.max_bot_replies_without_human}"
            )
        else:
            text = "Usage: /bots [on|off|reload]"
        await self.engine.sink.send_text(
            chat_id, text, reply_to_message_id=tg_msg.message_id
        )
        return "bots"

    async def cmd_pikcha(self, tg_msg: Any, pikcha_query: str) -> str:
        return await self.pikcha.send_pikcha(
            tg_msg.chat.id,
            pikcha_query,
            reply_to_message_id=tg_msg.message_id,
        )

    async def on_pikcha_callback(self, callback: Any, pikcha_query: str) -> str:
        answer = getattr(callback, "answer", None)
        if callable(answer):
            await answer()
        msg = getattr(callback, "message", None)
        _ = getattr(callback, "from_user", None)
        if msg is None:
            return "ignored_callback"
        chat_id = msg.chat.id
        if not self._is_chat_allowed(chat_id):
            return "unauthorized_chat"
        self.seen_chat_ids.add(chat_id)
        if self.jobs is not None:
            self.jobs.register_chat(chat_id)
        return await self.pikcha.send_pikcha(
            chat_id,
            pikcha_query,
            reply_to_message_id=getattr(msg, "message_id", None),
        )
