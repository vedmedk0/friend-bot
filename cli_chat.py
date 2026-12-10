import argparse
import asyncio
import zlib
from collections.abc import Callable
from pathlib import Path

from bot.clock import FakeClock
from bot.contracts import IncomingMessage
from bot.engine import BotEngine
from bot.llm_dummy import DummyLLMProvider
from bot.persona import PersonaError, PersonaRegistry
from bot.storage import SQLiteStorage


class ConsoleSink:
    def __init__(self, printer: Callable[[str], None] = print) -> None:
        self.events: list[dict[str, object]] = []
        self.printer = printer
    async def send_typing(self, chat_id: int) -> None:
        self.events.append({"type": "typing", "chat_id": chat_id})
        self.printer(f"  [SINK:typing] chat={chat_id}")

    async def send_reaction(self, chat_id: int, message_id: int, emoji: str) -> None:
        event = {"type": "reaction", "chat_id": chat_id, "message_id": message_id, "emoji": emoji}
        self.events.append(event)
        self.printer(f"  [SINK:react] msg#{message_id} <- {emoji}")

    async def send_text(self, chat_id: int, text: str, reply_to_message_id: int | None = None) -> None:
        self.events.append({
            "type": "text", "chat_id": chat_id, "text": text, "reply_to": reply_to_message_id
        })
        self.printer(f"  [SINK:reply -> msg#{reply_to_message_id}] {text}")

class CLIChatSession:
    def __init__(
        self, engine: BotEngine, storage: SQLiteStorage, personas: PersonaRegistry,
        clock: FakeClock, sink: ConsoleSink, chat_id: int = -1001,
        bot_username: str = "friend_dev_bot", printer: Callable[[str], None] = print,
    ) -> None:
        self.engine, self.storage = engine, storage
        self.personas, self.clock, self.sink = personas, clock, sink
        self.chat_id = chat_id
        self.bot_username = bot_username.lstrip("@")
        self.printer = printer
    async def process_line(self, raw_line: str) -> bool:
        line = raw_line.strip()
        if not line:
            return True
        if line in {"/quit", "/exit"}:
            return False
        if line == "/help":
            self.printer("commands: /help /persona [slug] /tick <s> /history [limit] /reply")
            return True
        if line == "/persona" or line.startswith("/persona "):
            return self._persona(line)
        if line.startswith("/tick "):
            try:
                now = self.clock.advance(float(line.split(maxsplit=1)[1]))
                self.printer(f"timestamp: {now}")
            except (ValueError, IndexError) as exc:
                self.printer(f"invalid tick: {exc}")
            return True
        if line == "/history" or line.startswith("/history "):
            limit = self._history_limit(line)
            if limit is not None:
                for msg in self.storage.get_recent_messages(self.chat_id, limit):
                    self.printer(f"[msg#{msg.message_id}] {msg.username}: {msg.text}")
            return True
        if line.startswith("/reply "):
            payload = line[7:].strip().split(maxsplit=1)
            if len(payload) != 2:
                self.printer("usage: /reply <target_id> <username>: <text>")
                return True
            try:
                target_id = int(payload[0])
            except ValueError:
                self.printer("usage: /reply <target_id> <username>: <text>")
                return True
            return await self._chat(payload[1], target_id,
                                     self.storage.is_bot_message(self.chat_id, target_id))
        return await self._chat(line)
    def _persona(self, line: str) -> bool:
        parts = line.split(maxsplit=1)
        if len(parts) == 1:
            current = self.personas.current
            slugs = ", ".join(self.personas.available_slugs())
            self.printer(f"current persona: {current.slug} ({current.name}); available: {slugs}")
        else:
            try:
                persona = self.personas.set_active(parts[1].strip())
                self.printer(f"active persona: {persona.slug} ({persona.name})")
            except PersonaError as exc:
                self.printer(f"persona error: {exc}")
        return True
    def _history_limit(self, line: str) -> int | None:
        if " " not in line:
            return 20
        try:
            return int(line.split(maxsplit=1)[1])
        except ValueError:
            self.printer("invalid history limit")
            return None
    async def _chat(self, line: str, reply_to: int | None = None, is_reply: bool = False) -> bool:
        if ":" in line:
            username, text = (part.strip() for part in line.split(":", 1))
            username = username or "alex"
        else:
            username, text = "alex", line.strip()
        if not text:
            return True
        lower = text.lower()
        mentioned = "@bot" in lower or f"@{self.bot_username.lower()}" in lower
        message_id = self.storage.next_synthetic_message_id(self.chat_id)
        self.clock.advance(1.0)
        msg = IncomingMessage(
            chat_id=self.chat_id, message_id=message_id,
            user_id=1000 + zlib.crc32(username.encode()) % 9000,
            username=username, display_name=username, text=text,
            timestamp=self.clock.now(), reply_to_message_id=reply_to,
            is_bot_mentioned=mentioned, is_reply_to_bot=is_reply,
        )
        decision = await self.engine.handle_message(msg)
        self.printer(
            f"[GATEKEEPER] action={decision.action} urge={decision.urge} ({decision.reason})"
        )
        return True

def main() -> None:
    parser = argparse.ArgumentParser(description="Offline friend-bot chat simulator")
    parser.add_argument("--db", default="data/cli_dev.db")
    parser.add_argument("--personas-dir", default="personas")
    args = parser.parse_args()
    storage = SQLiteStorage(args.db)
    personas = PersonaRegistry(Path(args.personas_dir))
    clock, sink = FakeClock(), ConsoleSink()
    engine = BotEngine(storage, personas, DummyLLMProvider(), sink, clock)
    session = CLIChatSession(engine, storage, personas, clock, sink)
    try:
        while True:
            try:
                line = input("chat> ")
            except (EOFError, KeyboardInterrupt):
                break
            if not asyncio.run(session.process_line(line)):
                break
    finally:
        storage.close()

if __name__ == "__main__":
    main()
