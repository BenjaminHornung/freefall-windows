"""FrameRing.wait_for must be event-driven, bounded and leak-free."""

import asyncio
import threading
import time

import pytest

import freefall.capture.ring as ring_module
from freefall.capture.ring import FrameRing
from freefall.types import Frame


def _frame(t: float, *, changed: bool = True) -> Frame:
    return Frame(jpeg=b"jpeg", width=64, height=48, t=t, changed=changed)


def test_wait_for_returns_an_already_kept_frame_without_polling(monkeypatch):
    ring = FrameRing()
    pushed = ring.push(_frame(2.0))

    async def run():
        real_sleep = asyncio.sleep

        async def forbid_sleep(delay, result=None):
            if delay and delay > 0:
                raise AssertionError(f"wait_for slept for {delay}s instead of checking the ring")
            return await real_sleep(0, result)

        monkeypatch.setattr(asyncio, "sleep", forbid_sleep)
        loop = asyncio.get_running_loop()
        started = loop.time()
        found = await ring.wait_for(lambda f: f is pushed, timeout=5.0)
        elapsed = loop.time() - started
        return found, elapsed

    found, elapsed = asyncio.run(run())
    assert found is pushed
    assert elapsed < 0.05
    assert ring._waiters == []


def test_push_wakes_a_waiting_reader_without_calling_asyncio_sleep(monkeypatch):
    ring = FrameRing()

    async def run():
        real_sleep = asyncio.sleep

        async def reject_poll(delay, result=None):
            if delay and delay > 0:
                raise AssertionError(f"wait_for polled with asyncio.sleep({delay})")
            return await real_sleep(0, result)

        monkeypatch.setattr(ring_module.asyncio, "sleep", reject_poll)
        task = asyncio.create_task(ring.wait_for(lambda f: f.t == 1.0, timeout=1.0))
        await real_sleep(0)
        pushed = ring.push(_frame(1.0))
        found = await asyncio.wait_for(task, timeout=0.5)
        return pushed, found

    pushed, found = asyncio.run(run())
    assert found is pushed
    assert ring._waiters == []


def test_push_from_a_capture_thread_wakes_the_loop_without_a_poll_tick():
    ring = FrameRing()
    ready = threading.Event()
    pushed_at: list[float] = []

    def producer() -> None:
        assert ready.wait(timeout=1.0)
        pushed_at.append(time.perf_counter())
        ring.push(_frame(1.0))

    async def run():
        task = asyncio.create_task(ring.wait_for(lambda f: f.t == 1.0, timeout=1.0))
        await asyncio.sleep(0)  # let the waiter register and block on its event
        ready.set()
        frame = await task
        woke_at = time.perf_counter()
        return frame, (woke_at - pushed_at[0]) * 1000.0

    thread = threading.Thread(target=producer, daemon=True)
    thread.start()
    try:
        frame, latency_ms = asyncio.run(run())
    finally:
        thread.join(timeout=1.0)

    assert frame is not None and frame.t == 1.0
    # The old implementation slept 15 ms between polls; an event wake is far
    # below that and the bound leaves >10x room for scheduling jitter.
    assert latency_ms < 10.0, f"push wake took {latency_ms:.2f} ms"
    assert ring._waiters == []


def test_timeout_is_honoured_and_immediate_timeout_leaks_nothing():
    ring = FrameRing()

    async def run():
        loop = asyncio.get_running_loop()
        started = loop.time()
        missing = await ring.wait_for(lambda f: False, timeout=0.05)
        elapsed = loop.time() - started
        assert ring._waiters == []
        immediate = await ring.wait_for(lambda f: False, timeout=0)
        return missing, elapsed, immediate

    missing, elapsed, immediate = asyncio.run(run())
    assert missing is None and immediate is None
    assert 0.04 <= elapsed < 0.5
    assert ring._waiters == []


def test_cancellation_and_predicate_errors_never_leak_waiters():
    ring = FrameRing()

    async def run():
        task = asyncio.create_task(ring.wait_for(lambda f: False, timeout=5.0))
        await asyncio.sleep(0)
        assert len(ring._waiters) == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ring._waiters == []

        pushed = ring.push(_frame(3.0))
        found = await ring.wait_for(lambda f: f is pushed, timeout=0.01)
        assert found is pushed
        assert ring._waiters == []

        def broken_predicate(_frame: Frame) -> bool:
            raise RuntimeError("predicate failed")

        with pytest.raises(RuntimeError, match="predicate failed"):
            await ring.wait_for(broken_predicate, timeout=0.1)
        assert ring._waiters == []

    asyncio.run(run())


def test_multiple_waiters_all_wake_and_unregister_on_one_push():
    ring = FrameRing()

    async def run():
        tasks = [
            asyncio.create_task(ring.wait_for(lambda f: f.t == 5.0, timeout=1.0))
            for _ in range(4)
        ]
        await asyncio.sleep(0)
        assert len(ring._waiters) == 4
        pushed = ring.push(_frame(5.0))
        results = await asyncio.gather(*tasks)
        return pushed, results

    pushed, results = asyncio.run(run())
    assert all(frame is pushed for frame in results)
    assert ring._waiters == []
