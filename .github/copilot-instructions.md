# Copilot Instructions for friend-bot

- **Stack:** Python 3.12+, `uv`, `pydantic` v2, `pyyaml`, `httpx`, `aiogram` 3.x, `sqlite3` (stdlib, WAL + FTS5), `pytest`, `pytest-asyncio`.
- **Frozen Contracts:** `bot/contracts.py` is the single source of truth for data models and `Protocol` interfaces. Never import external SDKs (`aiogram`, `httpx`, `sqlite3`) inside `bot/contracts.py`.
- **No Direct Time or Network in Core Logic:** Core modules must receive `Clock`, `LLMProvider`, and `ChatSink` via dependency injection so all logic runs deterministically offline in `pytest` using `FakeClock` and dummy/fixture providers.
- **File Size Limit:** Keep every `.py` module under 150 lines. Prefer flat functions and simple classes over deep inheritance.
- **Pydantic v2 Only:** Use `model_config = ConfigDict(...)`, `Field(default_factory=...)`, and `model_validate()`.
- **Test Gate:** Every stage must pass `uv run ruff check .` and `uv run pytest -q` with zero network access before finishing.
