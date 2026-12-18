"""FrameRing.wait_for must be woken by the producer instead of sleeping 15 ms."""

import asyncio
import random
import threading
import time

import pytest

from freefall.capture.ring import FrameRing
from freefall.types import Frame


def _frame(t: float, *, jpeg: bytes = b"jpeg", changed: bool = True) -> Frame:
    return Frame(jpeg=jpeg, width=64, height=48, t=t, changed=changed)


def test_push_wakes_the_waiter_without_waiting_for_a_poll_tick():
    def phase_free_push(ring: FrameRing, pushed_at: list[float], delay: float) -> None:
        # Release the GIL with sleep(0) while waiting so the producer thread
        # never starves the asyncio event loop, keeping phase-free timing off
        # the 15.6 ms timer grid.
        deadline = time.perf_counter() + delay
        while time.perf_counter() < deadline:
            time.sleep(0)
        pushed_at.append(time.perf_counter())
        ring.push(_frame(1.0))

    async def run() -> list[float]:
        readings: list[float] = []
        for _ in range(16):
            ring = FrameRing()
            pushed_at: list[float] = []
            thread = threading.Thread(
                target=phase_free_push,
                args=(ring, pushed_at, random.uniform(0.005, 0.03)),
                daemon=True,
            )
            thread.start()
            frame = await ring.wait_for(lambda f: f.t >= 1.0, timeout=2.0)
            woke_at = time.perf_counter()
            thread.join()
            assert frame is not None and pushed_at
            readings.append((woke_at - pushed_at[0]) * 1000)
        return readings

    readings = asyncio.run(run())
    ordered = sorted(readings)
    median_ms = ordered[len(ordered) // 2]
    # A 15.6 ms poll loop yields median ~7.8 ms; median < 5.0 ms catches poll
    # regressions cleanly without flaking on CPython's 5 ms GIL switch interval
    # or single Windows scheduler spikes during full-suite runs.
    assert median_ms < 5.0, f"wake latency ms: {[round(r, 2) for r in readings]}"


def test_push_sets_the_registered_waiter_event():
    ring = FrameRing()

    async def run():
        task = asyncio.create_task(ring.wait_for(lambda f: False, timeout=5.0))
        await asyncio.sleep(0.01)
        assert len(ring._waiters) == 1
        _loop, event = ring._waiters[0]
        assert not event.is_set()
        ring.push(_frame(5.0))
        await asyncio.sleep(0)
        assert event.is_set()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())


def test_already_kept_frame_is_returned_without_waiting():
    ring = FrameRing()
    pushed = ring.push(_frame(2.0))

    async def run():
        started = time.perf_counter()
        frame = await ring.wait_for(lambda f: f is pushed, timeout=5.0)
        return frame, time.perf_counter() - started

    frame, elapsed = asyncio.run(run())
    assert frame is pushed
    assert elapsed < 0.05


def test_wait_for_keeps_the_timeout_semantics():
    ring = FrameRing()

    async def run():
        started = time.perf_counter()
        missing = await ring.wait_for(lambda f: False, timeout=0.08)
        elapsed = time.perf_counter() - started
        immediate = await ring.wait_for(lambda f: False, timeout=0)
        return missing, elapsed, immediate

    missing, elapsed, immediate = asyncio.run(run())
    assert missing is None and immediate is None
    assert 0.06 <= elapsed < 0.5


def test_waiting_task_cancellation_unregisters_the_waiter():
    ring = FrameRing()

    async def run():
        task = asyncio.create_task(ring.wait_for(lambda f: False, timeout=5.0))
        await asyncio.sleep(0.02)
        assert len(ring._waiters) == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ring._waiters == []
        ring.push(_frame(3.0))
        return ring.newest()

    newest = asyncio.run(run())
    assert newest is not None and newest.t == 3.0


def test_push_from_a_capture_thread_wakes_the_loop():
    ring = FrameRing()

    def capture() -> None:
        time.sleep(0.02)
        for index in range(3):
            ring.push(_frame(float(index + 1)))
            time.sleep(0.01)

    thread = threading.Thread(target=capture, daemon=True)

    async def run():
        thread.start()
        return await ring.wait_for(lambda f: f.t >= 3.0, timeout=2.0)

    frame = asyncio.run(run())
    thread.join(timeout=1.0)
    assert frame is not None and frame.t == 3.0
    assert ring.seq == 3


def test_wait_first_and_wait_change_after_still_work():
    ring = FrameRing()

    async def run():
        first = asyncio.create_task(ring.wait_first(timeout=1.0))
        changed = asyncio.create_task(ring.wait_change_after(0.5, timeout=1.0))
        await asyncio.sleep(0.02)
        quiet = ring.push(_frame(0.4, changed=False))
        wake = ring.push(_frame(1.5))
        return await first, await changed, quiet, wake

    first, changed, quiet, wake = asyncio.run(run())
    assert first is quiet
    assert changed is wake
    assert ring.last_changed_t == 1.5
