import io
import math
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import numpy as np
from PIL import Image

from vla_client.config import JPEG_QUALITY, MIN_WINDOW_SIDE, SILENT_FRAME_INTERVALS
from vla_protocol import PlayNumbers, Rect


@dataclass(frozen=True)
class ScreenPoint:
    x: int
    y: int


@dataclass(frozen=True)
class MouseCommand:
    position: ScreenPoint
    left_down: bool
    right_down: bool
    scroll_ticks: int


class MouseButton(str, Enum):
    LEFT = "left"
    RIGHT = "right"


@dataclass(frozen=True)
class MouseIntent:
    x_norm: float
    y_norm: float
    left_value: float
    right_value: float
    scroll_value: float


@dataclass(frozen=True)
class MouseInput:

    left_down: bool
    right_down: bool
    scroll: float


@dataclass(frozen=True)
class MouseDecision:
    command: MouseCommand
    released: frozenset[MouseButton]


def norm_to_screen(x_norm: float, y_norm: float, rect: Rect) -> ScreenPoint:
    x = round(rect.x + min(max(x_norm, 0.0), 1.0) * rect.w)
    y = round(rect.y + min(max(y_norm, 0.0), 1.0) * rect.h)
    return ScreenPoint(x=min(x, rect.x + rect.w - 1), y=min(y, rect.y + rect.h - 1))


def screen_to_norm(point: ScreenPoint, rect: Rect) -> tuple[float, float]:
    x = max(0.0, min(1.0, (point.x - rect.x) / rect.w))
    y = max(0.0, min(1.0, (point.y - rect.y) / rect.h))
    return x, y


def apply_deadzone(
    held: tuple[float, float] | None, planned: tuple[float, float], radius: float
) -> tuple[float, float]:
    if radius == 0 or held is None:
        return planned
    distance_squared = sum((new - old) ** 2 for new, old in zip(planned, held, strict=True))
    return planned if distance_squared >= radius * radius else held


class MousePolicy:
    def __init__(self, play: PlayNumbers):
        self.play = play
        self.reset()

    def reset(self) -> None:
        self.left_down = False
        self.right_down = False
        self.scroll_accumulator = 0.0
        self.unreported_scroll = 0.0

    def decide(self, intent: MouseIntent, target: Rect) -> MouseDecision:
        wanted = self.read_input(intent)
        released = set()
        if self.left_down and not wanted.left_down:
            released.add(MouseButton.LEFT)
        if self.right_down and not wanted.right_down:
            released.add(MouseButton.RIGHT)
        self.left_down = wanted.left_down
        self.right_down = wanted.right_down
        self.scroll_accumulator += wanted.scroll * self.play.scroll_gain
        scroll_ticks = math.trunc(self.scroll_accumulator)
        self.scroll_accumulator -= scroll_ticks
        self.unreported_scroll = max(self.unreported_scroll, wanted.scroll, key=abs)
        position = norm_to_screen(intent.x_norm, intent.y_norm, target)
        command = MouseCommand(position, wanted.left_down, wanted.right_down, scroll_ticks)
        return MouseDecision(command, frozenset(released))

    def has_input(self, intent: MouseIntent) -> bool:
        wanted = self.read_input(intent)
        held = self.left_down or self.right_down
        return held or wanted.left_down or wanted.right_down or wanted.scroll != 0.0

    def take_scroll(self) -> float:
        scroll, self.unreported_scroll = self.unreported_scroll, 0.0
        return scroll

    def read_input(self, intent: MouseIntent) -> MouseInput:
        scrolls = abs(intent.scroll_value) >= self.play.scroll_threshold
        return MouseInput(
            left_down=intent.left_value > self.play.button_threshold,
            right_down=intent.right_value > self.play.button_threshold,
            scroll=intent.scroll_value if scrolls else 0.0,
        )


class CursorExecutor:

    def __init__(self, deadzone: float) -> None:
        self.deadzone = deadzone
        self.held: tuple[float, float] | None = None

    def advance(self, planned: tuple[float, float]) -> tuple[float, float]:
        self.held = apply_deadzone(self.held, planned, self.deadzone)
        return self.held


@dataclass(frozen=True)
class WindowInfo:
    id: int
    owner: str
    title: str
    rect: Rect

    @property
    def label(self) -> str:
        return f"{self.owner} - {self.title}" if self.title else self.owner


class Desktop(Protocol):
    def display_rects(self) -> tuple[Rect, ...]: ...

    def list_windows(self) -> tuple[WindowInfo, ...]: ...

    def position(self) -> ScreenPoint: ...

    def apply(self, command: MouseCommand) -> None: ...

    def release_all(self) -> None: ...

    def type_text(self, text: str) -> None: ...

    def press_keys(self, keys: Sequence[str]) -> None: ...


def sizeable(windows: list[WindowInfo]) -> tuple[WindowInfo, ...]:
    usable = [w for w in windows if w.rect.w >= MIN_WINDOW_SIDE and w.rect.h >= MIN_WINDOW_SIDE]
    return tuple(sorted(usable, key=lambda window: window.rect.w * window.rect.h, reverse=True))


@dataclass(frozen=True)
class StreamFrame:

    pixels: np.ndarray
    captured_at: float
    number: int
    display: Rect


class StreamEndedBySystem(RuntimeError):
    pass


class ScreenRecordingOff(RuntimeError):
    pass


class CaptureLost(RuntimeError):
    pass


@dataclass(frozen=True)
class CaptureRestart:
    reason: str
    seconds: float
    ended_by_system: bool

    def failure(self) -> str:
        cause = "macOS ended it" if self.ended_by_system else f"it failed: {self.reason}"
        return f"screen capture restarted after {cause}"

    def shown(self) -> str:
        return f"{self.failure()}, in {self.seconds:.1f} s"


class ScreenStream(ABC):

    @abstractmethod
    def start(self, display: Rect) -> None: ...

    @abstractmethod
    def latest(self) -> StreamFrame: ...

    @abstractmethod
    def stop(self) -> None: ...

    def restarts(self) -> tuple[CaptureRestart, ...]:
        return ()


class FrameSlot:

    def __init__(self, display: Rect):
        self.display = display
        self.changed = threading.Condition()
        self.frame: StreamFrame | None = None
        self.error: BaseException | None = None

    def put(self, pixels: np.ndarray, captured_at: float) -> None:
        with self.changed:
            number = 1 if self.frame is None else self.frame.number + 1
            self.frame = StreamFrame(pixels, captured_at, number, self.display)
            self.changed.notify_all()

    def fail(self, error: BaseException) -> None:
        with self.changed:
            if self.error is None:
                self.error = error
            self.changed.notify_all()

    def get(self) -> StreamFrame:
        with self.changed:
            if self.error is not None:
                raise RuntimeError(f"screen stream failed: {self.error}") from self.error
            if self.frame is None:
                raise RuntimeError("screen stream has no frame yet")
            return self.frame

    def wait_for_first(self, timeout_s: float) -> None:
        with self.changed:
            arrived = self.changed.wait_for(lambda: self.frame is not None or self.error is not None, timeout_s)
        if not arrived:
            raise TimeoutError(f"screen stream delivered no frame within {timeout_s} s")
        self.get()


class StreamSilent(RuntimeError):
    pass


class SampleWatch:
    def __init__(self, fps: float, clock: Callable[[], float] = time.monotonic):
        self.limit_s = SILENT_FRAME_INTERVALS / fps
        self.clock = clock
        self.last_sample_at = clock()

    def sample(self) -> None:
        self.last_sample_at = self.clock()

    def require_alive(self) -> None:
        silent_s = self.clock() - self.last_sample_at
        if silent_s > self.limit_s:
            raise StreamSilent(f"the stream sent no sample for {silent_s:.1f} s")


class NotStarted:
    def get(self) -> StreamFrame:
        raise RuntimeError("screen stream is not started")


def crop_pixels(frame: StreamFrame, rect: Rect) -> np.ndarray:
    display = frame.display
    inside = (
        rect.x >= display.x
        and rect.y >= display.y
        and rect.x + rect.w <= display.x + display.w
        and rect.y + rect.h <= display.y + display.h
    )
    if not inside:
        raise ValueError(f"{rect} is not inside the streamed display {display}")
    scale_x = frame.pixels.shape[1] / display.w
    scale_y = frame.pixels.shape[0] / display.h
    width = round(rect.w * scale_x)
    height = round(rect.h * scale_y)
    left = min(round((rect.x - display.x) * scale_x), frame.pixels.shape[1] - width)
    top = min(round((rect.y - display.y) * scale_y), frame.pixels.shape[0] - height)
    return frame.pixels[top : top + height, left : left + width]


def encode_jpeg(frame: StreamFrame, rect: Rect, quality: int = JPEG_QUALITY) -> bytes:
    return encode_pixels(crop_pixels(frame, rect), quality)


def encode_pixels(bgra: np.ndarray, quality: int) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(bgra[:, :, [2, 1, 0]]).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


class FrameSource(Protocol):

    def start(self, display: Rect) -> None: ...

    def newest(self, rect: Rect) -> bytes: ...

    def check(self) -> None: ...

    def stop(self) -> None: ...

    def restarts(self) -> tuple[CaptureRestart, ...]: ...


class PixelFrameSource:

    def __init__(self, stream: ScreenStream, quality: int = JPEG_QUALITY) -> None:
        self.stream = stream
        self.quality = quality

    def start(self, display: Rect) -> None:
        self.stream.start(display)

    def newest(self, rect: Rect) -> bytes:
        return encode_jpeg(self.stream.latest(), rect, self.quality)

    def check(self) -> None:
        self.stream.latest()

    def stop(self) -> None:
        self.stream.stop()

    def restarts(self) -> tuple[CaptureRestart, ...]:
        return self.stream.restarts()
