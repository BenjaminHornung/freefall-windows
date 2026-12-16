"""Thread-safe ring buffer of timestamped frames with async waiting."""
from __future__ import annotations

import asyncio
import threading
from collections import deque

from ..types import Frame


class FrameRing:
    def __init__(self, size: int = 8):
        self._frames: deque[Frame] = deque(maxlen=size)
        self._lock = threading.Lock()
        self._seq = 0
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
        self.last_changed_t: float | None = None

    def push(self, frame: Frame, *, seq: int | None = None) -> Frame:
        with self._lock:
            self._seq = self._seq + 1 if seq is None else seq
            frame.seq = self._seq
            self._frames.append(frame)
            if frame.changed:
                self.last_changed_t = frame.t
            waiters = tuple(self._waiters)
        # Wake waiting readers instead of making them poll; push usually runs
        # on the capture thread, so hop back to each reader's loop.
        for loop, event in waiters:
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:  # the loop of that waiter is gone
                continue
        return frame

    def latest(self, n: int = 1) -> list[Frame]:
        with self._lock:
            return list(self._frames)[-n:] if n > 0 else []

    def newest(self) -> Frame | None:
        with self._lock:
            return self._frames[-1] if self._frames else None

    @property
    def seq(self) -> int:
        return self._seq

    def changed_after(self, t: float) -> Frame | None:
        """First kept frame marked changed with capture time > t."""
        with self._lock:
            for f in self._frames:
                if f.changed and f.t > t:
                    return f
        return None

    def _matching(self, predicate) -> Frame | None:
        with self._lock:
            frames = tuple(self._frames)
        for frame in frames:
            if predicate(frame):
                return frame
        return None

    def _register(
        self, loop: asyncio.AbstractEventLoop
    ) -> tuple[asyncio.AbstractEventLoop, asyncio.Event]:
        waiter = (loop, asyncio.Event())
        with self._lock:
            self._waiters.append(waiter)
        return waiter

    def _unregister(
        self, waiter: tuple[asyncio.AbstractEventLoop, asyncio.Event]
    ) -> None:
        with self._lock:
            try:
                self._waiters.remove(waiter)
            except ValueError:
                pass

    async def wait_for(self, predicate, timeout: float, poll: float = 0.015) -> Frame | None:
        """First kept frame matching predicate, else None after timeout seconds.

        Awaiting callers are woken by push(); ``poll`` is accepted for callers
        that tuned the old sleep interval and is no longer used.
        """
        loop = asyncio.get_running_loop()
        waiter = self._register(loop)
        event = waiter[1]
        try:
            deadline = loop.time() + timeout
            while True:
                found = self._matching(predicate)
                if found is not None:
                    return found
                remaining = deadline - loop.time()
                if remaining <= 0:
                    return None
                try:
                    await asyncio.wait_for(event.wait(), remaining)
                except TimeoutError:
                    pass
                event.clear()
        finally:
            self._unregister(waiter)

    async def wait_first(self, timeout: float = 5.0) -> Frame | None:
        return await self.wait_for(lambda f: True, timeout)

    async def wait_change_after(self, t: float, timeout: float) -> Frame | None:
        return await self.wait_for(lambda f: f.changed and f.t > t, timeout)
