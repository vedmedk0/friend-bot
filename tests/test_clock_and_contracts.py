import pytest
from pydantic import ValidationError

from bot.clock import FakeClock, SystemClock
from bot.contracts import (
    Clock,
    GatekeeperDecision,
    SilenceCheckDecision,
    StanceRecord,
)


def test_clocks_satisfy_protocol() -> None:
    assert isinstance(SystemClock(), Clock)
    assert isinstance(FakeClock(), Clock)


def test_fake_clock() -> None:
    clock = FakeClock()
    assert clock.now() == 1_700_000_000.0
    assert clock.advance(15.0) == 1_700_000_015.0
    with pytest.raises(ValueError):
        clock.advance(-1.0)


@pytest.mark.asyncio
async def test_fake_clock_sleep() -> None:
    clock = FakeClock(initial_time=100.0)
    await clock.sleep(15.0)
    assert clock.sleep_history == [15.0]
    assert clock.now() == 115.0


def test_gatekeeper_urge_bounds() -> None:
    assert GatekeeperDecision(urge=-1).urge == 0
    assert GatekeeperDecision(urge=11).urge == 10


def test_decision_coercions_for_llm_formatting() -> None:
    decision = GatekeeperDecision.model_validate(
        {"action": "reply", "urge": 7.6, "image_descriptions": {"msg#104": "a cat"}}
    )
    assert decision.urge == 8
    assert decision.image_descriptions == {104: "a cat"}
    assert SilenceCheckDecision.model_validate({"urge": 7.6}).urge == 8


def test_stance_affinity_bounds() -> None:
    with pytest.raises(ValidationError):
        StanceRecord(entity="topic", opinion="test", affinity=-1.1)
    with pytest.raises(ValidationError):
        StanceRecord(entity="topic", opinion="test", affinity=1.1)
