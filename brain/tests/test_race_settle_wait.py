"""Session.wait_settle must use the action timestamp and only newer frames."""

import asyncio

import pytest

from freefall.capture.ring import FrameRing
from freefall.config import Config
from freefall.server.session import Session
from freefall.types import Frame


def _frame(t: float) -> Frame:
    return Frame(jpeg=b"", width=64, height=48, t=t, changed=True)


class _FakeClock:
    def __init__(self, now: float):
        self._now = now

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


class _VirtualTimeRing(FrameRing):
    """Real ring storage, but wait_for advances a fake clock instead of sleeping."""

    def __init__(self, clock: _FakeClock):
        super().__init__(8)
        self.clock = clock
        self.wait_calls: list[float] = []

    async def wait_for(self, predicate, timeout: float, poll: float = 0.015):
        self.wait_calls.append(timeout)
        if len(self.wait_calls) > 8:
            raise AssertionError(
                "settle spun over older frames already kept in the ring"
            )
        for frame in self.latest(8):
            if predicate(frame):
                return frame
        self.clock.advance(timeout)
        return None


def _session(clock: _FakeClock, ring: FrameRing) -> Session:
    sess = Session(Config(decider="local"))
    sess.clock = clock
    sess.ring = ring
    sess.local = True
    return sess


def test_settle_returns_at_once_when_a_newer_frame_is_already_quiet_since_action():
    clock = _FakeClock(now=2.0)
    ring = _VirtualTimeRing(clock)
    ring.push(_frame(1.85))  # action was posted at 1.8; 150 ms quiet already passed
    sess = _session(clock, ring)

    async def run():
        try:
            direct = await sess.wait_settle(
                120, 1200, require_activity=True, since=1.8
            )
            elapsed_ms = await sess._post_action_settle(800, 120, since=1.8)
            return direct, elapsed_ms
        finally:
            await sess.close()

    direct, elapsed_ms = asyncio.run(run())
    assert direct is True
    assert elapsed_ms == 0.0
    assert ring.wait_calls == []


def test_settle_waits_the_remaining_quiet_time_for_a_fresh_change():
    clock = _FakeClock(now=2.0)
    ring = _VirtualTimeRing(clock)
    ring.push(_frame(1.95))  # 50 ms old: 70 ms of the 120 ms quiet window remain
    sess = _session(clock, ring)

    async def run():
        try:
            return await sess.wait_settle(
                120, 1200, require_activity=True, since=1.8
            )
        finally:
            await sess.close()

    settled = asyncio.run(run())
    assert settled is True
    assert len(ring.wait_calls) == 1
    assert ring.wait_calls[0] == pytest.approx(0.07, abs=0.002)
    assert clock.now() == pytest.approx(2.07, abs=0.002)


def test_settle_on_a_quiet_multi_frame_ring_does_not_spin_on_older_frames():
    clock = _FakeClock(now=10.0)
    ring = _VirtualTimeRing(clock)
    for t in (9.1, 9.2, 9.3):
        ring.push(_frame(t))
    assert ring.seq == 3
    sess = _session(clock, ring)

    async def run():
        try:
            return await sess.wait_settle(80, 600, require_activity=True)
        finally:
            await sess.close()

    settled = asyncio.run(run())
    assert settled is True
    assert len(ring.wait_calls) == 1
    assert ring.wait_calls[0] == pytest.approx(0.08, abs=0.002)
    assert clock.now() == pytest.approx(10.08, abs=0.002)
