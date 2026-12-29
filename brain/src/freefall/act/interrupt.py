"""Listen-only CGEvent tap: real user input interrupts the agent, Esc x2 kills.

The tap never modifies or blocks events (kCGEventTapOptionListenOnly). Our own
injected events carry OUR_TAG and are ignored. Needs Input Monitoring
permission; without it the tap cannot be created and we warn instead.
"""
from __future__ import annotations

import threading
import time
from typing import Callable

from ..safety.killswitch import KillSwitch
from .quartz import OUR_TAG

ESC_KEYCODE = 53


class UserInputMonitor:
    def __init__(
        self,
        killswitch: KillSwitch,
        on_user_input: Callable[[str], None] | None = None,
        on_kill: Callable[[], None] | None = None,
    ):
        self.killswitch = killswitch
        self.on_user_input = on_user_input
        self.on_kill = on_kill
        self.last_user_input: float | None = None  # time.monotonic
        self.user_events = 0
        self.error: str | None = None
        self._loop = None
        self._win_tid = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()

    # Exposed for tests: feed a synthetic event description.
    def handle(self, kind: str, keycode: int | None, tagged: bool, now: float | None = None) -> None:
        if tagged:
            return
        now = time.monotonic() if now is None else now
        if kind == "key_down" and keycode == ESC_KEYCODE:
            if self.killswitch.on_escape(now) and self.on_kill:
                self.on_kill()
                return
        self.last_user_input = now
        self.user_events += 1
        if self.on_user_input:
            self.on_user_input(kind)

    def idle_for(self) -> float:
        if self.last_user_input is None:
            return float("inf")
        return time.monotonic() - self.last_user_input

    def _run(self) -> None:
        import os
        import sys

        if sys.platform == "win32":
            from .interrupt_win import run_windows_hook_loop

            run_windows_hook_loop(self)
            return
        if sys.platform.startswith("linux"):
            if os.environ.get("WAYLAND_DISPLAY") and not os.environ.get("DISPLAY"):
                self.error = (
                    "Linux Wayland global input monitor unavailable (use X11/Xephyr workspace "
                    "or the Rust freefall-client kill switch)"
                )
            elif not os.environ.get("DISPLAY"):
                self.error = "Linux input monitor unavailable (no DISPLAY set)"
            else:
                self.error = (
                    "Linux X11 global input monitor unavailable in Python brain "
                    "(use freefall-client X11 backend or AT-SPI/hotkey kill switch)"
                )
            self._ready.set()
            return
        if sys.platform != "darwin":
            self.error = f"global input monitor unavailable on platform {sys.platform}"
            self._ready.set()
            return
        try:
            import Quartz as Q
        except Exception as exc:
            self.error = f"pyobjc Quartz unavailable: {exc}"
            self._ready.set()
            return
        kinds = {
            Q.kCGEventKeyDown: "key_down",
            Q.kCGEventLeftMouseDown: "mouse_down",
            Q.kCGEventRightMouseDown: "mouse_down",
            Q.kCGEventOtherMouseDown: "mouse_down",
            Q.kCGEventScrollWheel: "scroll",
            Q.kCGEventMouseMoved: "mouse_move",
            Q.kCGEventLeftMouseDragged: "mouse_drag",
        }
        mask = 0
        for t in kinds:
            mask |= Q.CGEventMaskBit(t)
        holder: dict = {}

        def callback(proxy, etype, event, refcon):
            if etype in (Q.kCGEventTapDisabledByTimeout, Q.kCGEventTapDisabledByUserInput):
                if holder.get("tap") is not None:
                    Q.CGEventTapEnable(holder["tap"], True)
                return event
            kind = kinds.get(etype)
            if kind:
                tagged = Q.CGEventGetIntegerValueField(event, Q.kCGEventSourceUserData) == OUR_TAG
                keycode = (
                    Q.CGEventGetIntegerValueField(event, Q.kCGKeyboardEventKeycode) if kind == "key_down" else None
                )
                try:
                    self.handle(kind, keycode, tagged)
                except Exception:
                    pass
            return event

        tap = Q.CGEventTapCreate(
            Q.kCGSessionEventTap, Q.kCGHeadInsertEventTap, Q.kCGEventTapOptionListenOnly, mask, callback, None
        )
        if tap is None:
            self.error = "could not create event tap (grant Input Monitoring to your terminal app)"
            self._ready.set()
            return
        holder["tap"] = tap
        src = Q.CFMachPortCreateRunLoopSource(None, tap, 0)
        self._loop = Q.CFRunLoopGetCurrent()
        Q.CFRunLoopAddSource(self._loop, src, Q.kCFRunLoopCommonModes)
        Q.CGEventTapEnable(tap, True)
        self._ready.set()
        Q.CFRunLoopRun()

    def start(self) -> "UserInputMonitor":
        self._thread = threading.Thread(target=self._run, name="freefall-input-tap", daemon=True)
        self._thread.start()
        self._ready.wait(2.0)
        return self

    def stop(self) -> None:
        import sys

        if sys.platform == "win32":
            from .interrupt_win import stop_windows_hook_loop

            stop_windows_hook_loop(self)
            return
        if sys.platform == "darwin" and self._loop is not None:
            import Quartz as Q

            Q.CFRunLoopStop(self._loop)
            self._loop = None
