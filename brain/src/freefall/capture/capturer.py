"""Continuous change-gated capture loop on a background thread."""
from __future__ import annotations

import threading
import time
import weakref
from typing import Callable

from PIL import Image

from ..clock import SessionClock
from ..types import DisplayGeometry, Frame
from .gate import ChangeGate, encode_jpeg
from .ring import FrameRing

_ACTIVE_CAPTURERS_LOCK = threading.Lock()
_ACTIVE_CAPTURERS: "weakref.WeakSet[Capturer]" = weakref.WeakSet()


def stop_active_capturers() -> int:
    """Stop all currently tracked Capturer background loops and return the count."""
    with _ACTIVE_CAPTURERS_LOCK:
        active = list(_ACTIVE_CAPTURERS)
    stopped = 0
    for cap in active:
        if cap._thread is not None:
            cap.stop()
            stopped += 1
    return stopped


def _capture_loop(
    capturer_ref: "weakref.ref[Capturer]",
    stop_event: threading.Event,
    period: float,
) -> None:
    """Run capture ticks without holding a strong reference to `Capturer`."""
    while not stop_event.is_set():
        cap = capturer_ref()
        if cap is None:
            break
        start = time.monotonic()
        try:
            cap.capture_once()
        except Exception as exc:  # keep capturing; surface the last error
            cap.stats["errors"] += 1
            cap.last_error = str(exc)
        finally:
            del cap
        elapsed = time.monotonic() - start
        stop_event.wait(max(0.0, period - elapsed))


class Capturer:
    """Grabs the chosen display at up to `fps`, keeps changed (or heartbeat)
    frames, encodes them to JPEG and pushes them into a FrameRing."""

    def __init__(
        self,
        backend,
        display: DisplayGeometry,
        clock: SessionClock,
        ring: FrameRing | None = None,
        *,
        fps: float = 4.0,
        max_edge: int = 1280,
        jpeg_quality: int = 70,
        gate: ChangeGate | None = None,
        on_frame: Callable[[Frame], None] | None = None,
    ):
        self.backend = backend
        self.display = display
        self.clock = clock
        self.ring = ring or FrameRing()
        self.fps = fps
        self.max_edge = max_edge
        self.jpeg_quality = jpeg_quality
        self.gate = gate or ChangeGate()
        self.on_frame = on_frame
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._finalizer = weakref.finalize(self, self._stop.set)
        self.stats = {"grabs": 0, "kept": 0, "errors": 0, "grab_ms": 0.0, "encode_ms": 0.0}
        self.last_error: str | None = None

    def capture_once(self) -> Frame | None:
        t = self.clock.now()
        t0 = time.monotonic()
        img: Image.Image = self.backend.grab(self.display, self.max_edge)
        t1 = time.monotonic()
        self.stats["grabs"] += 1
        self.stats["grab_ms"] = round((t1 - t0) * 1000, 1)
        keep, changed, score = self.gate.check(img, t)
        if not keep:
            # The screen still matches the newest kept frame: record that so the
            # observation clock measures real staleness, not gate hold time.
            newest = self.ring.newest()
            if newest is not None:
                newest.meta["verified_t"] = t
            return None
        jpeg = encode_jpeg(img, self.jpeg_quality)
        self.stats["encode_ms"] = round((time.monotonic() - t1) * 1000, 1)
        self.stats["kept"] += 1
        frame = Frame(
            jpeg=jpeg,
            width=img.width,
            height=img.height,
            t=t,
            display=self.display,
            changed=changed,
            diff=round(score, 2),
            meta={"grab_ms": self.stats["grab_ms"], "encode_ms": self.stats["encode_ms"], "backend": self.backend.name},
        )
        self.ring.push(frame)
        if self.on_frame:
            self.on_frame(frame)
        return frame

    def start(self) -> "Capturer":
        if self._thread is None:
            period = 1.0 / max(self.fps, 0.1)
            self._stop.clear()
            with _ACTIVE_CAPTURERS_LOCK:
                _ACTIVE_CAPTURERS.add(self)
            self._thread = threading.Thread(
                target=_capture_loop,
                args=(weakref.ref(self), self._stop, period),
                name="freefall-capture",
                daemon=True,
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        with _ACTIVE_CAPTURERS_LOCK:
            _ACTIVE_CAPTURERS.discard(self)
