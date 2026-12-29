import re
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

MediaKind = Literal["photo", "sticker", "voice", "audio", "video", "video_note"]


@dataclass(frozen=True)
class InlineButton:
    text: str
    url: str | None = None
    callback_data: str | None = None


class IncomingMessage(BaseModel):
    model_config = ConfigDict(frozen=True)
    chat_id: int
    message_id: int
    user_id: int
    username: str
    display_name: str
    text: str
    timestamp: float
    reply_to_message_id: int | None = None
    is_bot_mentioned: bool = False
    is_reply_to_bot: bool = False
    photo_file_id: str | None = None
    image_summary: str | None = None
    media_kind: MediaKind | None = None
    media_file_id: str | None = None
    media_duration: int | None = None
    media_format: str | None = None
    media_transcript: str | None = None
    is_from_bot: bool = False
    is_external_bot: bool = False
    forwarded_from: str | None = None
class VisualInput(BaseModel):
    model_config = ConfigDict(frozen=True)
    message_id: int
    data_url: str
class PersonaConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    slug: str
    name: str
    backstory: str
    style_rules: list[str] = Field(default_factory=list)
    max_sentences: int = Field(default=4, ge=1, le=10)
    language_hint: str = "Match the language and slang of the group chat."
    initial_stances: dict[str, str] = Field(default_factory=dict)
    aliases: list[str] = Field(default_factory=list)

    @field_validator("aliases", mode="before")
    @classmethod
    def _clean_aliases(cls, v: object) -> list[str]:
        if v is None:
            return []
        if isinstance(v, list):
            return [str(item).strip() for item in v if str(item).strip()]
        return []


class StanceRecord(BaseModel):
    entity: str
    entity_type: Literal["user", "topic"] = "topic"
    affinity: float = Field(default=0.0, ge=-1.0, le=1.0)
    opinion: str
    flexibility: float = Field(default=0.5, ge=0.0, le=1.0)
class MemoryItem(BaseModel):
    id: int | None = None
    text: str
    salience: float = Field(default=5.0, ge=0.0, le=10.0)
    created_at: float
    last_recalled_at: float
    recall_count: int = 0


class ChatContext(BaseModel):
    chat_id: int
    persona: PersonaConfig
    bot_username: str = ""
    timezone: str = "Europe/Helsinki"
    now_ts: float | None = None
    recent_messages: list[IncomingMessage] = Field(default_factory=list)
    unread_message_ids: frozenset[int] = Field(default_factory=frozenset)
    weekly_digest: str = ""
    monthly_lore: str = ""
    relevant_stances: list[StanceRecord] = Field(default_factory=list)
    stances_seeded: bool = False
    recalled_memories: list[MemoryItem] = Field(default_factory=list)
    energy: float = Field(default=1.0, ge=0.0, le=1.0)
    visual_inputs: list[VisualInput] = Field(default_factory=list)
    hours_since_bot_spoke: float | None = None
    reentry_active: bool = False
class GatekeeperDecision(BaseModel):
    action: Literal["ignore", "react", "reply"] = "ignore"
    urge: int = Field(default=0, ge=0, le=10)
    emoji: str | None = None
    target_message_id: int | None = None
    memory_query: str | None = None
    reason: str = ""
    image_descriptions: dict[int, str] = Field(default_factory=dict)
    direct_address: bool | None = None

    @field_validator("direct_address", mode="before")
    @classmethod
    def _coerce_direct_address(cls, v: object) -> bool | None:
        if isinstance(v, bool) or v is None:
            return v
        if isinstance(v, (int, float)):
            return bool(v)
        if isinstance(v, str):
            low = v.strip().lower()
            if low in {"true", "1", "yes"}:
                return True
            if low in {"false", "0", "no"}:
                return False
        return None

    @field_validator("urge", mode="before")
    @classmethod
    def _coerce_urge(cls, v: object) -> int:
        if isinstance(v, (int, float)):
            return max(0, min(10, round(float(v))))
        if isinstance(v, str) and v.strip():
            return max(0, min(10, round(float(v.strip()))))
        return 0
    @field_validator("image_descriptions", mode="before")
    @classmethod
    def _coerce_image_keys(cls, v: object) -> dict[int, str]:
        if not isinstance(v, dict):
            return {}
        cleaned: dict[int, str] = {}
        for raw_key, desc in v.items():
            if not isinstance(desc, str) or not desc.strip():
                continue
            if isinstance(raw_key, int):
                cleaned[raw_key] = desc.strip()
            elif isinstance(raw_key, str):
                match = re.search(r"-?\d+", raw_key)
                if match:
                    cleaned[int(match.group(0))] = desc.strip()
        return cleaned


class SilenceCheckDecision(BaseModel):
    should_speak: bool = False
    urge: int = Field(default=0, ge=0, le=10)
    opening_text: str | None = None
    reason: str = ""

    @field_validator("urge", mode="before")
    @classmethod
    def _coerce_urge(cls, v: object) -> int:
        if isinstance(v, (int, float)):
            return max(0, min(10, round(float(v))))
        if isinstance(v, str) and v.strip():
            return max(0, min(10, round(float(v.strip()))))
        return 0


class NewMemoryCandidate(BaseModel):
    text: str
    salience: float = Field(default=5.0, ge=1.0, le=10.0)
    supersedes_memory_id: int | None = None
class NightlyReflectionResult(BaseModel):
    weekly_digest: str
    monthly_lore: str | None = None
    new_memories: list[NewMemoryCandidate] = Field(default_factory=list)
    stance_updates: list[StanceRecord] = Field(default_factory=list)
    reflection_failed: bool = False
@runtime_checkable
class Clock(Protocol):
    def now(self) -> float: ...
    async def sleep(self, seconds: float) -> None: ...


@runtime_checkable
class ChatSink(Protocol):
    async def send_typing(self, chat_id: int) -> None: ...
    async def send_text(
        self, chat_id: int, text: str, reply_to_message_id: int | None = None, *,
        parse_mode: str | None = None,
        reply_markup: list[list[InlineButton]] | None = None,
    ) -> int | None: ...
    async def send_photo(
        self, chat_id: int, photo_url: str, *, caption: str | None = None,
        reply_to_message_id: int | None = None, has_spoiler: bool = False,
        reply_markup: list[list[InlineButton]] | None = None,
    ) -> None: ...
    async def send_chat_action(self, chat_id: int, action: str = "upload_photo") -> None: ...
    async def send_reaction(self, chat_id: int, message_id: int, emoji: str) -> None: ...
@runtime_checkable
class MediaFetcher(Protocol):
    async def fetch_image_data_url(self, file_id: str) -> str | None: ...
    async def fetch_media_bytes(self, file_id: str) -> bytes | None: ...


@runtime_checkable
class AudioTranscriber(Protocol):
    async def transcribe(self, audio_bytes: bytes, audio_format: str) -> str | None: ...


@runtime_checkable
class LLMProvider(Protocol):
    async def decide_gatekeeper(self, ctx: ChatContext) -> GatekeeperDecision: ...
    async def generate_reply(self, ctx: ChatContext, decision: GatekeeperDecision) -> str: ...
    async def decide_silence_breaker(self, ctx: ChatContext, hours_quiet: float) -> SilenceCheckDecision: ...
    async def reflect_nightly(self, persona: PersonaConfig, day_messages: list[IncomingMessage],
        current_weekly_digest: str, current_stances: list[StanceRecord], *,
        current_monthly_lore: str = "",
        existing_memories: list[MemoryItem] | None = None) -> NightlyReflectionResult: ...
