"""Multi-reader monotonic activity ledger shared by voice and MCP hosts."""
from __future__ import annotations

import asyncio
import copy
import json
import os
import threading
import time
from collections import deque
from typing import Any, Callable

SOURCES = {"voice", "mcp", "task", "system"}
KINDS = {"action", "utterance", "preempted", "handoff"}
DEFAULT_CAPACITY = 200
DEFAULT_PIPE_NAME = "freefall-activity"


def publish_named_pipe(payload: dict, pipe_name: str = DEFAULT_PIPE_NAME) -> bool:
    """Best-effort non-blocking Windows named-pipe publish (no listener = no-op)."""
    if os.name != "nt" or not pipe_name:
        return False
    path = pipe_name if pipe_name.startswith("\\\\.\\pipe\\") else rf"\\.\pipe\{pipe_name}"
    try:
        import ctypes

        if not ctypes.windll.kernel32.WaitNamedPipeW(path, 0):
            return False
        data = (json.dumps(payload, default=str) + "\n").encode("utf-8")
        with open(path, "wb", buffering=0) as pipe:
            pipe.write(data)
        return True
    except Exception:
        return False


def format_markdown(entries: list[dict]) -> str:
    """Format ledger entries as a concise bullet list for host hooks."""
    bullets: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        seq = entry.get("seq", "?")
        t = entry.get("t")
        stamp = time.strftime("%H:%M:%S", time.localtime(t)) if isinstance(t, (int, float)) else "--:--:--"
        source = entry.get("source") or "system"
        kind = entry.get("kind") or "action"
        summary = str(entry.get("summary") or "").strip().replace("\n", " ")
        lines = entry.get("lines") if isinstance(entry.get("lines"), list) else []
        if not summary and lines:
            summary = "; ".join(str(line) for line in lines)
        status = "" if entry.get("ok", True) else " (failed)"
        window = entry.get("window")
        where = f" [{window}]" if window else ""
        bullets.append(f"- #{seq} {stamp} [{source}/{kind}]{where} {summary or '(no summary)'}{status}")
        for line in lines:
            text = str(line).strip()
            if text:
                bullets.append(f"  - {text}")
    return "\n".join(bullets)


class ActivityLedger:
    """Thread/async-safe ring buffer; readers never remove entries."""

    def __init__(
        self,
        capacity: int = DEFAULT_CAPACITY,
        *,
        clock: Callable[[], float] | None = None,
        publisher: Callable[[dict], Any] | None = None,
        pipe_name: str | None = None,
    ):
        self.capacity = max(1, int(capacity))
        self._clock = clock or time.time
        self._entries: deque[dict] = deque(maxlen=self.capacity)
        self._seq = 0
        self._lock = threading.RLock()
        self._publishers: list[Callable[[dict], Any]] = []
        if publisher is not None:
            self._publishers.append(publisher)
        self.pipe_name = pipe_name
        self._subscribers: list[tuple[asyncio.AbstractEventLoop | None, asyncio.Queue]] = []

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    @property
    def latest_seq(self) -> int:
        return self.seq

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def append(
        self,
        source: str = "system",
        kind: str = "action",
        summary: str = "",
        *,
        lines: list[str] | None = None,
        ok: bool = True,
        window: str | None = None,
        detail: dict | None = None,
        t: float | None = None,
    ) -> dict:
        if source not in SOURCES:
            raise ValueError(f"unknown ledger source {source!r}")
        if kind not in KINDS:
            raise ValueError(f"unknown ledger kind {kind!r}")
        with self._lock:
            self._seq += 1
            entry = {
                "seq": self._seq,
                "t": float(t if t is not None else self._clock()),
                "source": source,
                "kind": kind,
                "summary": str(summary),
                "lines": [str(line) for line in (lines or [])],
                "ok": bool(ok),
                "window": window if isinstance(window, str) and window else None,
                "detail": dict(detail or {}),
            }
            self._entries.append(entry)
        self._publish(entry)
        return copy.deepcopy(entry)

    record = append

    def read_since(
        self,
        since: int = 0,
        *,
        sources: set[str] | None = None,
        limit: int = 50,
    ) -> tuple[list[dict], int]:
        """Return entries with seq > since (non-destructive) and cursor seq."""
        try:
            since = max(0, int(since))
        except (TypeError, ValueError):
            since = 0
        wanted = set(sources) if sources else None
        with self._lock:
            latest = self._seq
            matches = [
                copy.deepcopy(entry)
                for entry in self._entries
                if entry["seq"] > since and (wanted is None or entry["source"] in wanted)
            ]
            if limit is None:
                out = matches
                truncated = False
            else:
                cap = max(0, int(limit))
                truncated = len(matches) > cap
                out = matches[:cap]
        if truncated and out:
            cursor = out[-1]["seq"]
        else:
            cursor = latest
        return out, cursor

    def tail(self, limit: int = 50, *, sources: set[str] | None = None) -> list[dict]:
        wanted = set(sources) if sources else None
        with self._lock:
            matches = [
                copy.deepcopy(entry)
                for entry in self._entries
                if wanted is None or entry["source"] in wanted
            ]
        if limit is not None:
            matches = matches[-max(0, int(limit)) :] if int(limit) > 0 else []
        return matches

    def entries(self) -> list[dict]:
        with self._lock:
            return [copy.deepcopy(entry) for entry in self._entries]

    @staticmethod
    def format_markdown(data: list[dict]) -> str:
        return format_markdown(data)

    def subscribe(self, maxsize: int = 64) -> asyncio.Queue:
        """Return an async queue receiving every new entry (non-blocking)."""
        queue: asyncio.Queue = asyncio.Queue(maxsize=max(1, int(maxsize)))
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        with self._lock:
            self._subscribers.append((loop, queue))
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers = [(loop, q) for loop, q in self._subscribers if q is not queue]

    def add_publisher(self, callback: Callable[[dict], Any]) -> None:
        with self._lock:
            self._publishers.append(callback)

    def _publish(self, entry: dict) -> None:
        payload = copy.deepcopy(entry)
        with self._lock:
            publishers = list(self._publishers)
            subscribers = list(self._subscribers)
            pipe_name = self.pipe_name
        for callback in publishers:
            try:
                result = callback(payload)
                if asyncio.iscoroutine(result):
                    try:
                        loop = asyncio.get_running_loop()
                    except RuntimeError:
                        result.close()
                    else:
                        loop.create_task(result)
            except Exception:
                pass
        if pipe_name:
            publish_named_pipe(payload, pipe_name)
        for loop, queue in subscribers:
            try:
                if loop is not None and loop.is_running():
                    try:
                        current = asyncio.get_running_loop()
                    except RuntimeError:
                        current = None
                    if current is not loop:
                        loop.call_soon_threadsafe(_enqueue_latest, queue, payload)
                        continue
                _enqueue_latest(queue, payload)
            except Exception:
                pass


def _enqueue_latest(queue: asyncio.Queue, entry: dict) -> None:
    try:
        queue.put_nowait(entry)
    except asyncio.QueueFull:
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
        try:
            queue.put_nowait(entry)
        except asyncio.QueueFull:
            pass


__all__ = [
    "ActivityLedger",
    "DEFAULT_CAPACITY",
    "DEFAULT_PIPE_NAME",
    "KINDS",
    "SOURCES",
    "format_markdown",
    "publish_named_pipe",
]
