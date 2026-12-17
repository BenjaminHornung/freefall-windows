"""Keeps one model on the GPU at a time and inside the VRAM cap.

Two lanes share one CUDA context: ``dexter`` serves the session model and
``ground`` runs the click grounder. On a 6 GB card both at once is what triggers
the WHEA reset, so this module owns the three rules that keep the process alive:

* :data:`dexter_model.grounder.PEAK_ESTIMATES_MB`, the measured peak reserved
  memory per model and quantize mode, and the budget built from it, so a lane is
  refused *before* anything is allocated,
* :class:`ResidentSlot`, which lets exactly one lane be resident and unloads the
  old lane before it wakes the new one,
* :func:`apply_vram_cap`, which pins the process to the cap through torch.

Nothing here allocates GPU memory: the memory probe only reads counters, and
every torch call is guarded so a CPU-only run stays on the CPU.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from concurrent.futures import Executor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

if TYPE_CHECKING:
    import torch

from dexter_model.grounder import PEAK_ESTIMATES_MB
from dexter_server.config import (
    DEFAULT_GROUND_QUANTIZE,
    DEXTER_LANE,
    DEXTER_MODEL,
    GROUND_LANE,
    HOLO_MODEL,
)

log = logging.getLogger(__name__)

DEVICE_UNITS_MB = 1024 * 1024
DEFAULT_CAP_MB = 4096
SMALL_GPU_TOTAL_MB = 6144
CAP_FRACTION = 0.85
MAX_DEVICE_FRACTION = 0.95
CONTEXT_OVERHEAD_MB = 300
RESERVED_FLOOR_MB = 400.0
DEFAULT_TIMEOUT_S = 2.0
POLL_S = 0.01
AUTO_QUANTIZE = "auto"
AUTO_QUANTIZE_MODE = "fp8_w8a8"
# A "6 GB" card reports a little over 6144 MB, so the auto row has slack.
AUTO_QUANTIZE_TOTAL_MB = 6500
SYSMEM_NOTE = (
    "set the NVIDIA setting 'CUDA Sysmem Fallback Policy' to "
    "'Prefer No Sysmem Fallback', so a lane that outgrows the cap fails "
    "instead of spilling into system memory"
)

Held = TypeVar("Held")

# What each lane loads when nobody says otherwise, used for the estimates.
LANE_DEFAULTS: dict[str, tuple[str, str]] = {
    DEXTER_LANE: (DEXTER_MODEL, AUTO_QUANTIZE_MODE),
    GROUND_LANE: (HOLO_MODEL, DEFAULT_GROUND_QUANTIZE),
}


class SlotBusyError(RuntimeError):
    """Another lane held the slot for longer than the timeout."""

    def __init__(self, holder: str | None) -> None:
        super().__init__(
            f"busy: {holder} session" if holder else "busy: another lane session"
        )
        self.holder = holder


class VramBudgetError(RuntimeError):
    """The lane cannot be resident inside the cap, and nothing was loaded."""

    def __init__(self, reason: str = "vram_cap", detail: str | None = None) -> None:
        super().__init__(reason if detail is None else f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


class SlotRunner(Protocol):
    """The part of a lane runner that the slot drives."""

    @property
    def is_asleep(self) -> bool: ...

    def sleep(self) -> bool: ...

    def wake(self) -> bool: ...


@dataclass(frozen=True)
class LaneLease:
    """What a holder learned when it took the slot."""

    lane: str
    slept: tuple[str, ...] = ()
    woke: bool = False


def normalize_lane(lane: str) -> str:
    return lane.strip().lower()


def normalize_quantize(quantize: str | None) -> str:
    return (quantize or "none").strip().lower() or "none"


def peak_reserved_mb(model: str, quantize: str | None = None) -> int | None:
    """The measured peak of one model, or None when it was never measured."""
    return PEAK_ESTIMATES_MB.get((model.strip().lower(), normalize_quantize(quantize)))


def lane_models(lane: str) -> tuple[str, str]:
    """The (model, quantize) pair a lane falls back to."""
    return LANE_DEFAULTS.get(normalize_lane(lane), (normalize_lane(lane), "none"))


def lane_peak_estimates_mb(lanes: Sequence[str]) -> dict[str, int | None]:
    return {
        normalize_lane(lane): peak_reserved_mb(*lane_models(lane)) for lane in lanes
    }


def validate_lane_budget(
    lane: str,
    model: str,
    quantize: str | None,
    cap_mb: int,
    context_overhead_mb: int = CONTEXT_OVERHEAD_MB,
    *,
    estimate_mb: int | None = None,
) -> int:
    """Refuses a lane whose measured peak does not fit the cap.

    Runs before anything is loaded, so a refusal costs no VRAM at all. Pass
    ``estimate_mb`` to use a runner's own ``peak_estimate_mb`` instead of the
    measured table.
    """
    estimate = (
        peak_reserved_mb(model, quantize) if estimate_mb is None else int(estimate_mb)
    )
    if estimate is None:
        raise VramBudgetError(
            "vram_cap",
            f"lane {lane} has no measured peak for {model} "
            f"({normalize_quantize(quantize)}), so it is not loaded",
        )
    ceiling_mb = int(cap_mb) - int(context_overhead_mb)
    if estimate > ceiling_mb:
        raise VramBudgetError(
            "vram_cap",
            f"lane {lane} peaks at {estimate} MB, the cap {int(cap_mb)} MB leaves "
            f"{ceiling_mb} MB after {int(context_overhead_mb)} MB of context overhead",
        )
    return estimate


def default_cap_mb(total_mb: float | None) -> int:
    """4096 MB on a small card, 85% of the card otherwise."""
    if total_mb is None or total_mb <= SMALL_GPU_TOTAL_MB:
        return DEFAULT_CAP_MB
    return int(CAP_FRACTION * total_mb)


def is_small_gpu(total_mb: float | None) -> bool:
    return total_mb is not None and total_mb <= SMALL_GPU_TOTAL_MB


@dataclass(frozen=True)
class VramBudget:
    """The cap a process accepts, and how far it may be overridden."""

    cap_mb: int
    total_mb: float | None = None
    accepted_risk: bool = False

    @classmethod
    def resolve(
        cls,
        total_mb: float | None = None,
        requested_cap_mb: int | None = None,
        *,
        accept_vram_risk: bool = False,
    ) -> VramBudget:
        default_mb = default_cap_mb(total_mb)
        if requested_cap_mb is None:
            return cls(default_mb, total_mb, accept_vram_risk)
        if requested_cap_mb < 1:
            raise VramBudgetError("vram_cap", "the cap must be at least 1 MB")
        if (
            requested_cap_mb > default_mb
            and is_small_gpu(total_mb)
            and not accept_vram_risk
        ):
            raise VramBudgetError(
                "vram_cap",
                f"{int(requested_cap_mb)} MB is above the {default_mb} MB default of a "
                f"{float(total_mb):.0f} MB GPU; pass --i-accept-vram-risk to allow it",
            )
        return cls(int(requested_cap_mb), total_mb, accept_vram_risk)


def _load_torch():
    """Imports torch on demand so importing this module never loads PyTorch."""
    import torch  # noqa: PLC0415

    return torch


def _device_index(target: torch.device) -> int | None:
    if target.type != "cuda":
        return None
    return target.index if target.index is not None else 0


def read_device(device: object) -> torch.device | None:
    """Parses a device without touching CUDA, mapping `auto` to cuda:0."""
    if device is None:
        return None
    torch = _load_torch()
    if isinstance(device, torch.device):
        return device
    text = str(device).strip()
    if text.lower() == "auto":
        text = "cuda:0"
    try:
        return torch.device(text)
    except (TypeError, ValueError, RuntimeError):
        return None


def resolve_quantize(
    device: object, quantize: str | None, total_mb: float | None
) -> str:
    """`auto` picks fp8 on a small card, where bf16 does not fit the cap.

    ``total_mb`` is the VRAM the budget was read from, so a CPU-only or large-GPU
    run keeps the checkpoint's own precision.
    """
    name = normalize_quantize(quantize)
    if name != AUTO_QUANTIZE:
        return name
    target = read_device(device)
    if target is None or target.type != "cuda" or total_mb is None:
        return "none"
    if float(total_mb) > AUTO_QUANTIZE_TOTAL_MB:
        return "none"
    return AUTO_QUANTIZE_MODE


def device_total_mb(device: object) -> float | None:
    target = read_device(device)
    index = None if target is None else _device_index(target)
    if index is None:
        return None
    torch = _load_torch()
    if not torch.cuda.is_available():
        return None
    try:
        properties = torch.cuda.get_device_properties(index)
    except Exception:
        return None
    return round(float(properties.total_memory) / DEVICE_UNITS_MB, 1)


def apply_vram_cap(
    device: object, cap_mb: int, total_mb: float | None
) -> float | None:
    """Pins the process to the cap; returns the fraction, or None off CUDA."""
    target = read_device(device)
    index = None if target is None else _device_index(target)
    if index is None or not total_mb or total_mb <= 0:
        return None
    torch = _load_torch()
    if not torch.cuda.is_available():
        return None
    fraction = min(MAX_DEVICE_FRACTION, float(cap_mb) / float(total_mb))
    try:
        torch.cuda.set_per_process_memory_fraction(fraction, index)
    except (RuntimeError, ValueError) as error:
        log.warning("could not pin %s to %d MB: %s", target, cap_mb, error)
        return None
    log.info(
        "pinned %s to %d MB of %.0f MB (memory fraction %.3f)",
        target,
        int(cap_mb),
        float(total_mb),
        fraction,
    )
    return fraction


class VramMemory:
    """Reads the CUDA counters of one device; zero when CUDA is not in play."""

    def __init__(self, device: object | None = None) -> None:
        self.device = device

    def _index(self) -> int | None:
        target = read_device(self.device)
        index = None if target is None else _device_index(target)
        if index is None:
            return None
        torch = _load_torch()
        if not torch.cuda.is_available():
            return None
        return index

    def reserved_mb(self) -> float:
        index = self._index()
        if index is None:
            return 0.0
        torch = _load_torch()
        try:
            return float(torch.cuda.memory_reserved(index)) / DEVICE_UNITS_MB
        except Exception:
            return 0.0

    def release_cache(self) -> None:
        """Flush PyTorch's CUDA caching allocator after a lane sleeps."""
        index = self._index()
        if index is None:
            return
        torch = _load_torch()
        try:
            import gc  # noqa: PLC0415

            gc.collect()
            with torch.cuda.device(index):
                torch.cuda.synchronize(index)
                torch.cuda.empty_cache()
        except Exception:
            pass

def vram_report(cap_mb: int, reserved_mb: float) -> dict[str, float | int]:
    """The vram block of /v1/health and of the doctor report."""
    cap = int(cap_mb)
    reserved = round(float(reserved_mb), 1)
    return {
        "cap_mb": cap,
        "reserved_mb": reserved,
        "free_mb": round(max(0.0, cap - reserved), 1),
    }


class ResidentSlot:
    """Lets exactly one lane be resident on the GPU at a time.

    A lane takes the slot with :meth:`run_in_executor` (GPU work driven from the
    event loop), :meth:`acquire` (threads) or :meth:`acquire_async` (the event
    loop, for a lease without work). While it holds the slot no other lane can
    wake: whoever comes next waits up to ``timeout_s`` and then gets a
    :class:`SlotBusyError`, which the HTTP layer turns into a 503.
    """

    def __init__(
        self,
        *,
        cap_mb: int = DEFAULT_CAP_MB,
        lanes: Sequence[str] = (),
        device: object | None = None,
        memory: VramMemory | None = None,
        reserved_floor_mb: float = RESERVED_FLOOR_MB,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        if reserved_floor_mb < 0.0:
            raise ValueError("reserved_floor_mb must be >= 0")
        if timeout_s < 0.0:
            raise ValueError("timeout_s must be >= 0")
        self.cap_mb = int(cap_mb)
        self.device = device
        self.memory = memory if memory is not None else VramMemory(device)
        self.reserved_floor_mb = float(reserved_floor_mb)
        self.timeout_s = float(timeout_s)
        self._lanes = list(dict.fromkeys(normalize_lane(lane) for lane in lanes))
        self._runners: dict[str, SlotRunner] = {}
        self._lock = threading.Lock()
        self._state = threading.Lock()
        self._resident: str | None = None
        self._active: str | None = None
        self._idle_since: dict[str, float] = {}

    @property
    def lanes(self) -> tuple[str, ...]:
        with self._state:
            return tuple(self._lanes)

    @property
    def resident(self) -> str | None:
        with self._state:
            return self._resident

    @property
    def active(self) -> str | None:
        with self._state:
            return self._active

    @property
    def reserved_mb(self) -> float:
        return self.memory.reserved_mb()

    @property
    def graphs_active(self) -> dict[str, bool]:
        with self._state:
            return {
                lane: bool(getattr(self._runners.get(lane), "graphs_active", False))
                for lane in self._lanes
            }

    def register(
        self, lane: str, runner: SlotRunner, *, resident: bool = False
    ) -> None:
        """Makes a lane's runner known to the slot."""
        name = normalize_lane(lane)
        with self._state:
            self._runners[name] = runner
            if name not in self._lanes:
                self._lanes.append(name)
            if resident:
                self._resident = name

    def health(self) -> dict[str, Any]:
        with self._state:
            resident = self._resident
            lanes = list(self._lanes)
            graphs = {
                lane: bool(getattr(self._runners.get(lane), "graphs_active", False))
                for lane in lanes
            }
        return {
            "ok": True,
            "lanes": lanes,
            "resident": resident,
            "graphs_active": graphs,
            "vram": vram_report(self.cap_mb, self.memory.reserved_mb()),
        }

    def _require_lane(self, lane: str) -> None:
        with self._state:
            known = lane in self._lanes
        if not known:
            served = ", ".join(self.lanes) or "none"
            raise ValueError(f"lane {lane!r} is not served; this slot serves {served}")

    def _busy(self) -> SlotBusyError:
        return SlotBusyError(self.active)

    def _enter(self, lane: str) -> LaneLease:
        """Takes the lock the caller already holds and activates the lane."""
        with self._state:
            self._active = lane
        try:
            return self._activate(lane)
        except BaseException:
            with self._state:
                self._active = None
            self._lock.release()
            raise

    def _activate(self, lane: str) -> LaneLease:
        with self._state:
            previous = self._resident
        slept: tuple[str, ...] = ()
        if previous is not None and previous != lane:
            old = self._runners.get(previous)
            if old is not None and not getattr(old, "is_asleep", False):
                old.sleep()
            slept = (previous,)
            reserved = float(self.memory.reserved_mb())
            if reserved >= self.reserved_floor_mb:
                release = getattr(self.memory, "release_cache", None)
                if callable(release):
                    deadline = time.monotonic() + 1.2
                    while reserved >= self.reserved_floor_mb and time.monotonic() < deadline:
                        release()
                        reserved = float(self.memory.reserved_mb())
                        if reserved < self.reserved_floor_mb:
                            break
                        time.sleep(0.05)
            if reserved >= self.reserved_floor_mb:
                with self._state:
                    self._resident = None
                raise VramBudgetError(
                    "vram_cap",
                    f"{previous} still held {reserved:.1f} MB after sleep, the floor "
                    f"is {self.reserved_floor_mb:.0f} MB, so {lane} is not woken",
                )
            with self._state:
                self._resident = None
        with self._state:
            already = self._resident == lane
            runner = self._runners.get(lane)
        woke = False
        if not already and runner is not None:
            woke = bool(runner.wake())
        with self._state:
            self._resident = lane
            self._idle_since.pop(lane, None)
        log.debug("lane %s is resident (slept %s, woke %s)", lane, slept, woke)
        return LaneLease(lane, slept, woke)

    def _release(self, lane: str) -> None:
        with self._state:
            self._idle_since[lane] = time.monotonic()
            if self._active == lane:
                self._active = None
        self._lock.release()

    @contextmanager
    def acquire(
        self, lane: str, timeout_s: float | None = None
    ) -> Iterator[LaneLease]:
        """Takes the slot for a thread, waiting at most ``timeout_s``."""
        name = normalize_lane(lane)
        self._require_lane(name)
        wait_s = self.timeout_s if timeout_s is None else float(timeout_s)
        if not self._lock.acquire(timeout=max(0.0, wait_s)):
            raise SlotBusyError(self.active)
        lease = self._enter(name)
        try:
            yield lease
        finally:
            self._release(name)

    @asynccontextmanager
    async def acquire_async(
        self, lane: str, timeout_s: float | None = None
    ) -> AsyncIterator[LaneLease]:
        """Takes the slot for the event loop without blocking it."""
        name = normalize_lane(lane)
        self._require_lane(name)
        wait_s = self.timeout_s if timeout_s is None else float(timeout_s)
        deadline = time.monotonic() + max(0.0, wait_s)
        while not self._lock.acquire(blocking=False):
            if time.monotonic() >= deadline:
                raise SlotBusyError(self.active)
            await asyncio.sleep(POLL_S)
        lease = await self._enter_off_loop(name)
        try:
            yield lease
        finally:
            self._release(name)

    async def run_in_executor(
        self,
        lane: str,
        executor: Executor | None,
        call: Callable[..., Held],
        *args: Any,
    ) -> tuple[LaneLease, Held]:
        """Runs ``call`` on ``executor`` while its thread holds the slot.

        The lock is taken and released inside the worker thread, around
        ``call``, so cancelling the awaiting task cannot hand the slot to
        another lane while the GPU work is still running.
        """
        name = normalize_lane(lane)
        self._require_lane(name)
        return await asyncio.get_running_loop().run_in_executor(
            executor, self._hold, name, call, *args
        )

    def _hold(
        self, lane: str, call: Callable[..., Held], *args: Any
    ) -> tuple[LaneLease, Held]:
        with self.acquire(lane) as lease:
            return lease, call(*args)

    async def _enter_off_loop(self, lane: str) -> LaneLease:
        """Wakes a lane off the event loop: sleep and wake cost 300-400 ms."""
        work = asyncio.ensure_future(asyncio.to_thread(self._enter, lane))
        try:
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            # Nobody awaits the lease now, so hand the lock back once the lane
            # has finished waking: _enter drops it itself when it fails.
            def hand_back(_: asyncio.Future[LaneLease]) -> None:
                if not work.cancelled() and work.exception() is None:
                    self._release(lane)

            work.add_done_callback(hand_back)
            raise

    def sleep_idle(self, idle_s: float) -> list[str]:
        """Unloads the resident lane after it has been idle for ``idle_s``.

        Never blocks: when a lane is mid-step the call does nothing and the
        caller tries again on its next round.
        """
        if idle_s <= 0.0 or not self._lock.acquire(blocking=False):
            return []
        try:
            now = time.monotonic()
            with self._state:
                resident = self._resident
                since = self._idle_since.get(resident) if resident else None
            if resident is None or since is None:
                return []
            if now - since < idle_s:
                return []
            runner = self._runners.get(resident)
            if runner is not None and not getattr(runner, "is_asleep", False):
                runner.sleep()
            with self._state:
                self._resident = None
                self._idle_since[resident] = now
            log.info("auto-sleep: lane %s was idle for %.1fs", resident, idle_s)
            return [resident]
        finally:
            self._lock.release()
