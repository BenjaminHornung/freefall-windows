import os
import sys
import time
from enum import Enum
from pathlib import Path

import numpy as np

from vla_client.mac import RECORD_HEADER, run_child
from vla_client.screen import FrameSlot, ScreenRecordingOff, ScreenStream, StreamEndedBySystem, StreamFrame
from vla_protocol import Rect

SCREEN_SHAPE = (6, 8, 4)
MODE_VARIABLE = "FAKE_CAPTURE_MODE"
STARTS_FILE_VARIABLE = "FAKE_CAPTURE_STARTS_FILE"
FAILING_STARTS_VARIABLE = "FAKE_CAPTURE_FAILING_STARTS"


class FakeMode(Enum):
    OK = "ok"
    FAIL_ON_SECOND_READ = "fail-on-second-read"
    ENDED_BY_SYSTEM_ON_SECOND_READ = "ended-by-system-on-second-read"
    RECORDING_OFF_AFTER_FIRST_START = "recording-off-after-first-start"
    BROKEN_FRAME = "broken-frame"


def screen(value: int) -> np.ndarray:
    return np.full(SCREEN_SHAPE, value, dtype=np.uint8)


def count_start() -> int:
    path = Path(os.environ[STARTS_FILE_VARIABLE])
    number = int(path.read_text()) + 1 if path.exists() else 1
    path.write_text(str(number))
    return number


def failing_starts() -> set[int]:
    listed = os.environ.get(FAILING_STARTS_VARIABLE, "")
    return {int(number) for number in listed.split(",") if number}


class FakeStream(ScreenStream):
    def __init__(self, mode: FakeMode, fps: float) -> None:
        self.mode = mode
        self.fps = fps
        self.slot: FrameSlot | None = None
        self.reads = 0

    def start(self, display: Rect) -> None:
        number = count_start()
        if number in failing_starts():
            raise TimeoutError(f"screen stream delivered no frame within 2 s at start {number}")
        if self.mode is FakeMode.RECORDING_OFF_AFTER_FIRST_START and number > 1:
            raise ScreenRecordingOff("Screen Recording is off for the app that runs this client")
        self.slot = FrameSlot(display)
        self.slot.put(screen(number), time.monotonic())

    def latest(self) -> StreamFrame:
        if self.slot is None:
            raise RuntimeError("not started")
        self.reads += 1
        if self.reads == 2 and self.mode is FakeMode.FAIL_ON_SECOND_READ:
            self.slot.fail(RuntimeError("SCStream stopped: display went away"))
        ended_modes = (FakeMode.ENDED_BY_SYSTEM_ON_SECOND_READ, FakeMode.RECORDING_OFF_AFTER_FIRST_START)
        if self.reads == 2 and self.mode in ended_modes:
            self.slot.fail(StreamEndedBySystem("the stream sent no sample for 1.0 s, and stopCapture says macOS ended it"))
        return self.slot.get()

    def stop(self) -> None:
        self.slot = None


def _broken_frame() -> None:
    sys.stdout.buffer.write(RECORD_HEADER.pack(b"R", 0, 0, 0.0, 0, 0))
    sys.stdout.buffer.flush()
    sys.stdin.buffer.read(8)
    sys.stdout.buffer.write(RECORD_HEADER.pack(b"F", 8, 6, 0.0, 1, 3) + b"abc")
    sys.stdout.buffer.flush()
    sys.stdin.buffer.read()


def main() -> None:
    mode = FakeMode(os.environ[MODE_VARIABLE])
    if mode is FakeMode.BROKEN_FRAME:
        _broken_frame()
        return
    sys.exit(run_child(sys.argv[1:], lambda fps: FakeStream(mode, fps)))


if __name__ == "__main__":
    main()
