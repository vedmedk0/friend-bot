import argparse
import asyncio
import zlib
from collections.abc import Callable
from pathlib import Path

from bot.clock import FakeClock
from bot.contracts import GatekeeperDecision, IncomingMessage
from bot.engine import BotEngine
from bot.jobs import BotJobs, JobsConfig
from bot.llm_dummy import DummyLLMProvider
from bot.memory_store import MemoryStore
from bot.persona import PersonaError, PersonaRegistry
from bot.storage import SQLiteStorage


class ConsoleSink:
    def __init__(self, printer: Callable[[str], None] = print) -> None:
        self.events, self.printer = [], printer
    async def send_typing(self, chat_id: int) -> None:
        self.events.append({"type": "typing", "chat_id": chat_id})
        self.printer(f"  [SINK:typing] chat={chat_id}")
    async def send_reaction(self, chat_id: int, message_id: int, emoji: str) -> None:
        self.events.append({"type": "reaction", "chat_id": chat_id, "message_id": message_id, "emoji": emoji})
        self.printer(f"  [SINK:react] msg#{message_id} <- {emoji}")
    async def send_text(self, chat_id: int, text: str, reply_to_message_id: int | None = None) -> None:
        self.events.append({"type": "text", "chat_id": chat_id, "text": text, "reply_to": reply_to_message_id})
        self.printer(f"  [SINK:reply -> msg#{reply_to_message_id}] {text}")
class CLIChatSession:
    def __init__(self, engine: BotEngine, storage: SQLiteStorage, personas: PersonaRegistry, clock: FakeClock, sink: ConsoleSink, chat_id: int = -1001, bot_username: str = "friend_dev_bot", printer: Callable[[str], None] = print, memory_store: MemoryStore | None = None, jobs: BotJobs | None = None) -> None:
        self.engine, self.storage = engine, storage
        self.personas, self.clock, self.sink = personas, clock, sink
        self.chat_id, self.bot_username = chat_id, bot_username.lstrip("@")
        self.printer, self.memory_store, self.jobs = printer, memory_store, jobs
    def print_decision(self, decision: GatekeeperDecision) -> None:
        self.printer(f"[GATEKEEPER] action={decision.action} urge={decision.urge} ({decision.reason})")
    async def process_line(self, raw: str) -> bool:
        line = raw.strip()
        if not line:
            return True
        if line in {"/quit", "/exit"}:
            return False
        if line == "/help":
            self.printer("commands: /help /persona [slug] /tick <s> /flush /status /history [limit] /reply /memories [query] /stances /nightly /silence")
            return True
        if line == "/flush":
            self.print_decision(await self.engine.flush_chat(self.chat_id, force=True)); return True
        if line.startswith("/persona"):
            return self._persona(line)
        if line.startswith("/tick "):
            try:
                now = self.clock.advance(float(line.split(maxsplit=1)[1])
                ); self.printer(f"timestamp: {now}"); result = await self.engine.flush_due()
                if self.chat_id in result: self.print_decision(result[self.chat_id])
            except (ValueError, IndexError) as exc: self.printer(f"invalid tick: {exc}")
            return True
        if line.startswith("/memories"):
            await self._memories(line); return True
        if line == "/stances":
            await self._stances(); return True
        if line == "/nightly" and self.jobs:
            result = await self.jobs.run_nightly_consolidation(self.chat_id)
            self.printer(f"digest={result.weekly_digest}; memories_added={len(result.new_memories)}; stances_updated={len(result.stance_updates)}")
            return True
        if line == "/silence" and self.jobs:
            result = await self.jobs.check_silence_breaker(self.chat_id)
            self.printer(f"should_speak={result.should_speak}; urge={result.urge}; reason={result.reason}")
            return True
        if line == "/status":
            state = self.engine.policy.get_state(self.chat_id); now = self.clock.now()
            due = self.engine.policy.seconds_until_due(self.chat_id, now); energy = self.engine.policy.current_energy(self.chat_id, now); persona = self.personas.current
            self.printer(f"persona={persona.slug}; energy={energy:.2f}; pending={state.pending_count}; due={due}")
            return True
        if line.startswith("/history"):
            try:
                limit = 20 if " " not in line else int(line.split(maxsplit=1)[1])
                for msg in self.storage.get_recent_messages(self.chat_id, limit): self.printer(f"[msg#{msg.message_id}] {msg.username}: {msg.text}")
            except ValueError: self.printer("invalid history limit")
            return True
        if line.startswith("/reply "):
            payload = line[7:].strip().split(maxsplit=1)
            if len(payload) == 2:
                try:
                    target = int(payload[0]); return await self._chat(payload[1], target, self.storage.is_bot_message(self.chat_id, target))
                except ValueError: pass
            self.printer("usage: /reply <target_id> <username>: <text>")
            return True
        return await self._chat(line)

    def _persona(self, line: str) -> bool:
        parts = line.split(maxsplit=1)
        if len(parts) == 1:
            cur = self.personas.current
            self.printer(f"current persona: {cur.slug} ({cur.name}); available: {', '.join(self.personas.available_slugs())}")
        else:
            try:
                persona = self.personas.set_active(parts[1].strip())
                self.printer(f"active persona: {persona.slug} ({persona.name})")
            except PersonaError as exc:
                self.printer(f"persona error: {exc}")
        return True
    async def _memories(self, line: str) -> None:
        if not self.memory_store:
            self.printer("memory store unavailable"); return
        query = line[len("/memories"):].strip()
        items = self.memory_store.recall_memories(self.chat_id, query, now=self.clock.now(), touch=False) if query else self.memory_store.get_all_memories(self.chat_id)
        for item in items:
            self.printer(f"[memory#{item.id}] salience={item.salience:.1f} {item.text}")
    async def _stances(self) -> None:
        if self.memory_store:
            persona = self.personas.current
            self.memory_store.seed_initial_stances(self.chat_id, persona, self.clock.now())
            for stance in self.memory_store.get_all_stances(self.chat_id, persona.slug):
                self.printer(f"{stance.entity_type}:{stance.entity} affinity={stance.affinity:.3f} {stance.opinion}")
    async def _chat(self, line: str, reply_to: int | None = None, is_reply: bool = False) -> bool:
        if ":" in line:
            username, text = (part.strip() for part in line.split(":", 1)); username = username or "alex"
        else:
            username, text = "alex", line.strip()
        if not text: return True
        mid = self.storage.next_synthetic_message_id(self.chat_id)
        mentioned = "@bot" in text.lower() or f"@{self.bot_username.lower()}" in text.lower()
        msg = IncomingMessage(chat_id=self.chat_id, message_id=mid, user_id=1000 + zlib.crc32(username.encode()) % 9000, username=username, display_name=username, text=text, timestamp=self.clock.now(), reply_to_message_id=reply_to, is_bot_mentioned=mentioned, is_reply_to_bot=is_reply)
        decision = await self.engine.enqueue_message(msg)
        if decision is None:
            state = self.engine.policy.get_state(self.chat_id); due = self.engine.policy.seconds_until_due(self.chat_id, self.clock.now())
            self.printer(f"[BUFFER] queued msg#{msg.message_id} pending={state.pending_count} due={due}")
        else:
            self.print_decision(decision)
        return True
def main() -> None:
    parser = argparse.ArgumentParser(description="Offline friend-bot chat simulator")
    parser.add_argument("--db", default="data/cli_dev.db"); parser.add_argument("--personas-dir", default="personas")
    args = parser.parse_args(); storage = SQLiteStorage(args.db); personas = PersonaRegistry(Path(args.personas_dir))
    clock, sink = FakeClock(), ConsoleSink(); llm = DummyLLMProvider()
    memory_store = MemoryStore(storage.conn)
    engine = BotEngine(storage, personas, llm, sink, clock, memory_store=memory_store)
    jobs = BotJobs(storage=storage, memory_store=memory_store, persona_registry=personas, llm=llm, sink=sink, clock=clock, policy=engine.policy, config=JobsConfig())
    session = CLIChatSession(engine, storage, personas, clock, sink, memory_store=memory_store, jobs=jobs)
    try:
        while True:
            try: line = input("chat> ")
            except (EOFError, KeyboardInterrupt):
                break
            if not asyncio.run(session.process_line(line)): break
    finally:
        storage.close()
if __name__ == "__main__":
    main()
