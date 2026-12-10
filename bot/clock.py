import asyncio
import time


class SystemClock:
    def now(self) -> float:
        return time.time()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(max(0.0, seconds))


class FakeClock:
    def __init__(self, initial_time: float = 1_700_000_000.0) -> None:
        self._now = initial_time
        self.sleep_history: list[float] = []

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("seconds cannot be negative")
        self._now += seconds
        return self._now

    async def sleep(self, seconds: float) -> None:
        effective_seconds = max(0.0, seconds)
        self.sleep_history.append(effective_seconds)
        self._now += effective_seconds
        await asyncio.sleep(0)
