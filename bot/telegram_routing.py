from typing import Any

from aiogram import Router

from bot.telegram_filters import (
    AdminGuardMiddleware,
    AnySlashCommandFilter,
    AppCommand,
    AuthorizedChatMiddleware,
    ChatIdAccessFilter,
    MessageGateMiddleware,
    PikchaCallbackFilter,
    PikchaTextFilter,
    RpgEnabledFilter,
)


def build_router(app: Any) -> Router:
    root = Router(name="root")
    root.message.outer_middleware(MessageGateMiddleware(app))

    public_router = Router(name="public")

    @public_router.message(
        AppCommand("chatid", bot_username=app.bot_username),
        ChatIdAccessFilter(app),
    )
    async def chatid(message: Any) -> str:
        return await app.cmd_chatid(message)

    auth_router = Router(name="authorized")
    auth_router.message.outer_middleware(AuthorizedChatMiddleware(app))

    rpg_router = Router(name="rpg")
    rpg_router.message.filter(RpgEnabledFilter(app))

    @rpg_router.message(AppCommand("rpg_start", bot_username=app.bot_username))
    async def rpg_start(message: Any, cmd_arg: str) -> str:
        return await app.cmd_rpg_start(message, cmd_arg)

    @rpg_router.message(AppCommand("rpg_enter", bot_username=app.bot_username))
    async def rpg_enter(message: Any, cmd_arg: str) -> str:
        return await app.cmd_rpg_enter(message, cmd_arg)

    @rpg_router.message(
        AppCommand("rpg_action", "act", bot_username=app.bot_username)
    )
    async def rpg_action(message: Any, cmd_name: str, cmd_arg: str) -> str:
        return await app.cmd_rpg_action(message, cmd_name, cmd_arg)

    @rpg_router.message(AppCommand("rpg_lore", bot_username=app.bot_username))
    async def rpg_lore(message: Any) -> str:
        return await app.cmd_rpg_lore(message)

    @rpg_router.message(AppCommand("rpg_status", "rpg", bot_username=app.bot_username))
    async def rpg_status(message: Any, cmd_name: str) -> str:
        return await app.cmd_rpg_status(message, cmd_name)

    admin_router = Router(name="admin")
    admin_router.message.middleware(AdminGuardMiddleware(app))

    @admin_router.message(AppCommand("persona", bot_username=app.bot_username))
    async def persona(message: Any, cmd_arg: str) -> str:
        return await app.cmd_persona(message, cmd_arg)

    @admin_router.message(AppCommand("status", bot_username=app.bot_username))
    async def status(message: Any) -> str:
        return await app.cmd_status(message)

    @admin_router.message(AppCommand("bots", bot_username=app.bot_username))
    async def bots(message: Any, cmd_arg: str) -> str:
        return await app.cmd_bots(message, cmd_arg)

    pikcha_router = Router(name="pikcha")

    @pikcha_router.message(PikchaTextFilter())
    async def pikcha(message: Any, pikcha_query: str) -> str:
        return await app.cmd_pikcha(message, pikcha_query)

    @pikcha_router.callback_query(PikchaCallbackFilter())
    async def pikcha_callback(callback: Any, pikcha_query: str) -> str:
        return await app.on_pikcha_callback(callback, pikcha_query)

    fallback_router = Router(name="fallback")

    @fallback_router.message(AnySlashCommandFilter(app.bot_username))
    async def ignored_command(_: Any) -> str:
        return "ignored_command"

    @fallback_router.message()
    async def regular_message(message: Any) -> str | None:
        return await app.handle_regular_message(message)

    auth_router.include_routers(rpg_router, admin_router, pikcha_router, fallback_router)
    root.include_routers(public_router, auth_router)
    return root
