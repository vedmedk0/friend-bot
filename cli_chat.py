import argparse
import asyncio
import zlib
from collections.abc import Callable
from pathlib import Path

from bot.clock import FakeClock
from bot.contracts import GatekeeperDecision, IncomingMessage, InlineButton
from bot.engine import BotEngine
from bot.jobs import BotJobs, JobsConfig
from bot.llm_dummy import DummyLLMProvider
from bot.media_stt import DummyAudioTranscriber
from bot.memory_store import MemoryStore
from bot.persona import PersonaError, PersonaRegistry
from bot.storage import SQLiteStorage
from bot.vision import DummyMediaFetcher


class ConsoleSink:
    def __init__(self, printer: Callable[[str], None] = print) -> None:
        self.events, self.printer = [], printer
    async def send_typing(self, chat_id: int) -> None:
        self.events.append({"type": "typing", "chat_id": chat_id})
    async def send_reaction(self, chat_id: int, message_id: int, emoji: str) -> None:
        self.events.append({"type":"reaction","chat_id":chat_id,"message_id":message_id,"emoji":emoji})
        self.printer(f"  [SINK:react] msg#{message_id} <- {emoji}")
    async def send_text(
        self, chat_id: int, text: str, reply_to_message_id: int | None = None, *,
        parse_mode: str | None = None,
        reply_markup: list[list[InlineButton]] | None = None,
    ) -> None:
        _ = (parse_mode, reply_markup)
        self.events.append({"type":"text","chat_id":chat_id,"text":text,"reply_to":reply_to_message_id})
        self.printer(f"  [SINK:reply -> msg#{reply_to_message_id}] {text}")

    async def send_chat_action(self, chat_id: int, action: str = "upload_photo") -> None:
        self.events.append({"type": "chat_action", "chat_id": chat_id, "action": action})

    async def send_photo(
        self, chat_id: int, photo_url: str, *, caption: str | None = None,
        reply_to_message_id: int | None = None, has_spoiler: bool = False,
        reply_markup: list[list[InlineButton]] | None = None,
    ) -> None:
        self.events.append({
            "type": "photo", "chat_id": chat_id, "photo_url": photo_url,
            "caption": caption, "reply_to": reply_to_message_id,
            "has_spoiler": has_spoiler, "reply_markup": reply_markup,
        })

class CLIChatSession:
    def __init__(self, engine: BotEngine, storage: SQLiteStorage, personas: PersonaRegistry, clock: FakeClock, sink: ConsoleSink, chat_id: int=-1001, bot_username: str="friend_dev_bot", printer: Callable[[str], None]=print, memory_store: MemoryStore|None=None, jobs: BotJobs|None=None) -> None:
        self.engine, self.storage = engine, storage
        self.personas, self.clock, self.sink = personas, clock, sink
        self.chat_id, self.bot_username = chat_id, bot_username.lstrip("@")
        self.printer, self.memory_store, self.jobs = printer, memory_store, jobs
    def print_decision(self, decision: GatekeeperDecision) -> None:
        self.printer(f"[GATEKEEPER] action={decision.action} urge={decision.urge} ({decision.reason})")
    async def process_line(self, raw: str) -> bool:
        line = raw.strip()
        if not line: return True
        if line in {"/quit","/exit"}: return False
        if line == "/help":
            self.printer("commands: /help /persona [slug] /tick <s> /flush /status /history [limit] /reply /photo <username>: [caption] /voice <username>: [duration_sec] /video <username>: [caption] /memories [query] /stances /nightly /silence")
            return True
        if line.startswith("/voice"):
            payload=line[len("/voice"):].strip()
            username, duration=(payload.split(":",1) if ":" in payload else (payload or "alex","18"))
            try: seconds=int(duration.strip() or "18")
            except ValueError: seconds=18
            mid=self.storage.next_synthetic_message_id(self.chat_id)
            msg=IncomingMessage(chat_id=self.chat_id,message_id=mid,user_id=1000+zlib.crc32(username.strip().encode())%9000,username=username.strip(),display_name=username.strip(),text="[voice message]",timestamp=self.clock.now(),is_bot_mentioned=False,media_kind="voice",media_file_id=f"voice:cli_{mid}",media_duration=seconds,media_format="ogg")
            decision=await self.engine.enqueue_message(msg)
            self.print_decision(decision) if decision is not None else self.printer(f"[BUFFER] queued voice msg#{mid}")
            return True
        if line.startswith("/video"):
            payload=line[len("/video"):].strip()
            username, caption=(payload.split(":",1) if ":" in payload else (payload or "alex",""))
            mid=self.storage.next_synthetic_message_id(self.chat_id)
            text=caption.strip() or "[video]"
            msg=IncomingMessage(chat_id=self.chat_id,message_id=mid,user_id=1000+zlib.crc32(username.strip().encode())%9000,username=username.strip(),display_name=username.strip(),text=text,timestamp=self.clock.now(),is_bot_mentioned=f"@{self.bot_username}" in text.lower(),media_kind="video",media_file_id=None,media_duration=30,photo_file_id=f"thumb:cli_{mid}")
            decision=await self.engine.enqueue_message(msg)
            self.print_decision(decision) if decision is not None else self.printer(f"[BUFFER] queued video msg#{mid}")
            return True
        if line.startswith("/photo"):
            payload=line[len("/photo"):].strip()
            username, caption=(payload.split(":",1) if ":" in payload else (payload or "alex",""))
            mid=self.storage.next_synthetic_message_id(self.chat_id)
            msg=IncomingMessage(chat_id=self.chat_id,message_id=mid,user_id=1000+zlib.crc32(username.strip().encode())%9000,username=username.strip(),display_name=username.strip(),text=caption.strip() or "[photo]",timestamp=self.clock.now(),is_bot_mentioned="@friend_dev_bot" in caption.lower(),photo_file_id=f"photo:cli_{mid}")
            decision=await self.engine.enqueue_message(msg)
            self.print_decision(decision) if decision is not None else self.printer(f"[BUFFER] queued photo msg#{mid}")
            return True
        if line == "/flush":
            self.print_decision(await self.engine.flush_chat(self.chat_id,force=True)); return True
        if line.startswith("/persona"): return self._persona(line)
        if line.startswith("/tick "):
            try:
                now=self.clock.advance(float(line.split(maxsplit=1)[1]))
                self.printer(f"timestamp: {now}")
                result=await self.engine.flush_due()
                if self.chat_id in result: self.print_decision(result[self.chat_id])
            except (ValueError,IndexError) as exc: self.printer(f"invalid tick: {exc}")
            return True
        if line.startswith("/memories"): await self._memories(line); return True
        if line == "/stances": await self._stances(); return True
        if line == "/nightly" and self.jobs:
            result=await self.jobs.run_nightly_consolidation(self.chat_id)
            self.printer(f"digest={result.weekly_digest}; memories_added={len(result.new_memories)}; stances_updated={len(result.stance_updates)}")
            return True
        if line == "/silence" and self.jobs:
            result=await self.jobs.check_silence_breaker(self.chat_id)
            self.printer(f"should_speak={result.should_speak}; urge={result.urge}; reason={result.reason}")
            return True
        if line == "/status":
            state=self.engine.policy.get_state(self.chat_id); now=self.clock.now()
            due=self.engine.policy.seconds_until_due(self.chat_id,now)
            self.printer(f"pending={state.pending_count}; due={due}")
            return True
        if line.startswith("/history"):
            limit=20 if " " not in line else int(line.split(maxsplit=1)[1])
            for msg in self.storage.get_recent_messages(self.chat_id,limit): self.printer(f"[msg#{msg.message_id}] {msg.username}: {msg.text}")
            return True
        if line.startswith("/reply "):
            payload=line[7:].strip().split(maxsplit=1)
            if len(payload)==2:
                try:
                    target=int(payload[0]); return await self._chat(payload[1],target,self.storage.is_bot_message(self.chat_id,target))
                except ValueError: pass
            self.printer("usage: /reply <target_id> <username>: <text>")
            return True
        return await self._chat(line)
    def _persona(self,line:str)->bool:
        parts=line.split(maxsplit=1)
        if len(parts)==1:
            cur=self.personas.get_for_chat(self.chat_id)
            self.printer(f"current persona: {cur.slug}; available: {', '.join(self.personas.available_slugs())}")
        else:
            try:
                p=self.personas.set_for_chat(self.chat_id,parts[1].strip()); self.printer(f"active persona: {p.slug}")
            except PersonaError as exc: self.printer(f"persona error: {exc}")
        return True
    async def _memories(self,line:str)->None:
        if not self.memory_store: self.printer("memory store unavailable"); return
        query=line[len("/memories"):].strip()
        items=self.memory_store.recall_memories(self.chat_id,query,now=self.clock.now(),touch=False) if query else self.memory_store.get_all_memories(self.chat_id)
        for item in items: self.printer(f"[memory#{item.id}] {item.text}")
    async def _stances(self)->None:
        if self.memory_store:
            persona=self.personas.get_for_chat(self.chat_id)
            for stance in self.memory_store.get_all_stances(self.chat_id,persona.slug): self.printer(f"{stance.entity_type}:{stance.entity} affinity={stance.affinity:.3f}")
    async def _chat(self,line:str,reply_to:int|None=None,is_reply:bool=False)->bool:
        username,text=(line.split(":",1) if ":" in line else ("alex",line))
        username,text=username.strip() or "alex",text.strip()
        if not text:return True
        mid=self.storage.next_synthetic_message_id(self.chat_id)
        mentioned="@bot" in text.lower() or f"@{self.bot_username}" in text.lower()
        msg=IncomingMessage(chat_id=self.chat_id,message_id=mid,user_id=1000+zlib.crc32(username.encode())%9000,username=username,display_name=username,text=text,timestamp=self.clock.now(),reply_to_message_id=reply_to,is_bot_mentioned=mentioned,is_reply_to_bot=is_reply)
        decision=await self.engine.enqueue_message(msg)
        if decision is None:
            state=self.engine.policy.get_state(self.chat_id); due=self.engine.policy.seconds_until_due(self.chat_id,self.clock.now())
            self.printer(f"[BUFFER] queued msg#{mid} pending={state.pending_count} due={due}")
        else:self.print_decision(decision)
        return True

async def _run_cli(session: CLIChatSession, engine: BotEngine) -> None:
    try:
        while True:
            try:
                line = await asyncio.to_thread(input, "chat> ")
            except (EOFError, KeyboardInterrupt):
                break
            if not await session.process_line(line):
                break
    finally:
        await engine.aclose()


def main()->None:
    parser=argparse.ArgumentParser(description="Offline friend-bot chat simulator")
    parser.add_argument("--db",default="data/cli_dev.db"); parser.add_argument("--personas-dir",default="personas")
    args=parser.parse_args(); storage=SQLiteStorage(args.db); personas=PersonaRegistry(Path(args.personas_dir))
    clock,sink=FakeClock(),ConsoleSink(); llm=DummyLLMProvider(); memory_store=MemoryStore(storage.conn)
    engine=BotEngine(storage,personas,llm,sink,clock,memory_store=memory_store,media_fetcher=DummyMediaFetcher(),transcriber=DummyAudioTranscriber())
    jobs=BotJobs(storage=storage,memory_store=memory_store,persona_registry=personas,llm=llm,sink=sink,clock=clock,policy=engine.policy,config=JobsConfig())
    session=CLIChatSession(engine,storage,personas,clock,sink,memory_store=memory_store,jobs=jobs)
    try: asyncio.run(_run_cli(session, engine))
    finally: storage.close()

if __name__=="__main__":main()
