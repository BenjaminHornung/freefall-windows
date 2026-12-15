import importlib.util
import io
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from interfaces.tests.fake_capture_child import (
    FAILING_STARTS_VARIABLE,
    MODE_VARIABLE,
    SCREEN_SHAPE,
    STARTS_FILE_VARIABLE,
    FakeMode,
    screen,
)
from interfaces.tests.fakes import (
    DISPLAY,
    FakeClock,
    FakeDesktop,
    FakeSessionServer,
    release_after_first_image,
    wait_until,
)
from vla_client import mac as child_capture
from vla_client.mac import NO_FRAME_HELD, ChildCapture
from vla_client.screen import (
    JPEG_QUALITY,
    SILENT_FRAME_INTERVALS,
    CaptureLost,
    FrameSlot,
    SampleWatch,
    StreamEndedBySystem,
    StreamFrame,
    StreamSilent,
    crop_pixels,
    encode_jpeg,
)
from vla_client.session import FixedEndpoint, Phase, PointerHow, ThinSession
from vla_protocol import ObsMessage, Platform, Rect, WarmupMessage

CHILD_DISPLAY = Rect(0, 0, 8, 6)
_HAS_SCK = importlib.util.find_spec("ScreenCaptureKit") is not None
_HAS_KEYS = all(importlib.util.find_spec(name) is not None for name in ("pynput", "Quartz", "mss"))
if _HAS_SCK:
    import Foundation
    import libdispatch
    import ScreenCaptureKit as SCK

    from vla_client.mac.capture import SckStream
if _HAS_KEYS:
    from pynput.keyboard import Key

    from vla_client import mac as desktop_module


def frame_of(width: int, height: int) -> StreamFrame:
    pixels = np.zeros((height, width, 4), dtype=np.uint8)
    pixels[:, :, 0] = np.arange(width, dtype=np.uint8) % 251
    return StreamFrame(pixels, 0.0, 1, Rect(0, 0, width // 2, height // 2))


def test_the_crop_scales_with_the_pixels_per_point_and_stays_inside_the_display():
    frame = frame_of(200, 100)
    assert crop_pixels(frame, Rect(10, 5, 40, 20)).shape[:2] == (40, 80)
    with pytest.raises(ValueError, match="not inside the streamed display"):
        crop_pixels(frame, Rect(90, 40, 20, 20))


def test_the_jpeg_is_the_crop_and_a_silent_stream_fails():
    pixels = np.zeros((DISPLAY.h, DISPLAY.w, 4), dtype=np.uint8)
    pixels[:, :, 2] = 255
    image = Image.open(io.BytesIO(encode_jpeg(StreamFrame(pixels, 0.0, 1, DISPLAY), Rect(0, 0, 100, 60))))
    assert JPEG_QUALITY == 50
    assert (image.size, image.format) == ((100, 60), "JPEG")
    assert image.convert("RGB").getpixel((50, 30)) == pytest.approx((255, 0, 0), abs=6)
    clock = FakeClock()
    watch = SampleWatch(30.0, clock)
    limit_s = SILENT_FRAME_INTERVALS / 30.0
    clock.now += limit_s
    watch.require_alive()
    watch.sample()
    clock.now += limit_s + 0.1
    with pytest.raises(StreamSilent, match="no sample for 1.1 s"):
        watch.require_alive()


class _JpegSource:
    def __init__(self) -> None:
        self.rects: list[Rect] = []
        self.started = self.stopped = False

    def start(self, display: Rect) -> None:
        self.started = True

    def newest(self, rect: Rect) -> bytes:
        self.rects.append(rect)
        return b"\xff\xd8 a browser's own JPEG, which nothing decodes \xff\xd9"

    def check(self) -> None:
        return None

    def stop(self) -> None:
        self.stopped = True

    def restarts(self) -> tuple:
        return ()


def test_a_source_that_has_jpeg_reaches_the_server_as_it_is():
    jpeg = b"\xff\xd8 a browser's own JPEG, which nothing decodes \xff\xd9"
    with FakeSessionServer(on_message=release_after_first_image()) as server:
        source = _JpegSource()
        session = ThinSession(FixedEndpoint(server.url, "k"), FakeDesktop(), source, Platform.LINUX, "0.1.0")
        session.open()
        assert wait_until(lambda: session.state().phase is Phase.READY), session.state().shown()
        end = session.play_pointer("click", None, 10.0, threading.Event())
        session.close()
    assert end.how is PointerHow.RELEASED
    messages = server.connections[0].received
    assert messages[0].platform.value == "linux"
    sent = [m.jpeg for m in messages if isinstance(m, WarmupMessage | ObsMessage) and m.jpeg is not None]
    assert sent == [jpeg] * len(sent)
    assert len(sent) >= 2
    assert (source.started, source.stopped) == (True, True)
    assert {DISPLAY} <= set(source.rects)


@pytest.fixture(autouse=True)
def fake_child(monkeypatch, tmp_path):
    monkeypatch.setattr(child_capture, "CHILD_MODULE", "fake_capture_child")
    monkeypatch.setattr(child_capture, "START_WAITS_S", (0.0, 0.01, 0.01, 0.01, 0.01))
    monkeypatch.setattr(child_capture, "START_JITTER_S", 0.0)
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent))
    monkeypatch.setenv(STARTS_FILE_VARIABLE, str(tmp_path / "starts"))
    return tmp_path / "starts"


def _capture(monkeypatch, mode: FakeMode, failing_starts: str = "") -> ChildCapture:
    monkeypatch.setenv(MODE_VARIABLE, mode.value)
    monkeypatch.setenv(FAILING_STARTS_VARIABLE, failing_starts)
    return ChildCapture(child_capture.STREAM_FPS)


@pytest.fixture
def started(monkeypatch):
    stream = _capture(monkeypatch, FakeMode.OK)
    stream.start(CHILD_DISPLAY)
    yield stream
    stream.stop()


def test_the_newest_frame_comes_from_the_child_and_an_unchanged_screen_is_reused(started):
    frame = started.latest()
    assert np.array_equal(frame.pixels, screen(1))
    assert frame.pixels.shape == SCREEN_SHAPE
    assert (frame.number, frame.display) == (1, CHILD_DISPLAY)
    assert frame.number > NO_FRAME_HELD
    assert 0 <= time.monotonic() - frame.captured_at < 5
    assert started.latest() is frame
    assert started.restarts() == ()
    slot = FrameSlot(CHILD_DISPLAY)
    slot.put(screen(1), time.monotonic())
    assert slot.get().number > NO_FRAME_HELD


def test_a_child_that_only_sends_broken_frames_loses_the_capture_after_every_start_failed(monkeypatch, fake_child):
    stream = _capture(monkeypatch, FakeMode.BROKEN_FRAME)
    with pytest.raises(CaptureLost, match="screen capture lost: 5 capture children failed to start within 30 s, the last with: .*broken frame"):
        stream.start(CHILD_DISPLAY)
    with pytest.raises(CaptureLost, match="broken frame"):
        stream.latest()
    stream.stop()
    assert stream.child is None


def test_a_stream_macos_ends_is_restarted_every_time_with_the_new_childs_frame(monkeypatch, fake_child):
    stream = _capture(monkeypatch, FakeMode.ENDED_BY_SYSTEM_ON_SECOND_READ)
    stream.start(CHILD_DISPLAY)
    first_child = stream.child.process
    frames = [stream.latest() for _ in range(3)]
    stream.stop()
    assert [int(frame.pixels[0, 0, 0]) for frame in frames] == [2, 3, 4]
    assert [frame.number for frame in frames] == [2, 3, 4]
    assert first_child.returncode is not None
    restarts = stream.restarts()
    assert [restart.ended_by_system for restart in restarts] == [True, True, True]
    assert all(restart.shown().startswith("screen capture restarted after macOS ended it, in ") for restart in restarts)
    assert "macOS ended it" in restarts[0].reason


def test_a_child_that_fails_for_another_reason_is_restarted_and_the_note_says_why(monkeypatch, fake_child):
    stream = _capture(monkeypatch, FakeMode.FAIL_ON_SECOND_READ)
    stream.start(CHILD_DISPLAY)
    frame = stream.latest()
    stream.stop()
    assert int(frame.pixels[0, 0, 0]) == 2
    (restart,) = stream.restarts()
    assert not restart.ended_by_system
    assert "screen capture restarted after it failed: " in restart.shown()
    assert "display went away" in restart.shown()


def test_a_first_start_that_gets_no_frame_is_tried_again(monkeypatch, fake_child):
    stream = _capture(monkeypatch, FakeMode.OK, failing_starts="1,2")
    stream.start(CHILD_DISPLAY)
    frame = stream.latest()
    stream.stop()
    assert int(frame.pixels[0, 0, 0]) == 3
    assert frame.number == 1
    assert stream.restarts() == ()
    assert fake_child.read_text() == "3"


def test_a_restart_that_gets_no_frame_is_tried_again(monkeypatch, fake_child):
    stream = _capture(monkeypatch, FakeMode.ENDED_BY_SYSTEM_ON_SECOND_READ, failing_starts="2")
    stream.start(CHILD_DISPLAY)
    frame = stream.latest()
    stream.stop()
    assert int(frame.pixels[0, 0, 0]) == 3
    assert len(stream.restarts()) == 1


def test_a_restart_whose_every_start_fails_loses_the_capture_and_says_why(monkeypatch, fake_child):
    stream = _capture(monkeypatch, FakeMode.FAIL_ON_SECOND_READ, failing_starts="2,3,4,5,6")
    stream.start(CHILD_DISPLAY)
    lost = (
        "screen capture lost: 5 capture children failed to start within 30 s, the last with: .*at start 6; "
        "the running child had failed with: .*display went away"
    )
    for _ in range(2):
        with pytest.raises(CaptureLost, match=lost):
            stream.latest()
    stream.stop()
    assert fake_child.read_text() == "6"
    assert stream.restarts() == ()


def test_a_start_that_hangs_ends_at_the_incident_budget(monkeypatch, fake_child):
    monkeypatch.setattr(child_capture, "START_BUDGET_S", 1.0)
    monkeypatch.setattr(child_capture, "CHILD_MODULE", "fake_capture_hang")
    (fake_child.parent / "fake_capture_hang.py").write_text("import sys, time\ntime.sleep(60)\n")
    monkeypatch.setenv("PYTHONPATH", f"{fake_child.parent}{os.pathsep}{Path(__file__).parent}")
    stream = ChildCapture(child_capture.STREAM_FPS)
    started = time.monotonic()
    with pytest.raises(CaptureLost, match="1 capture children failed to start within 1 s, the last with: .*did not answer within 1.0 s"):
        stream.start(CHILD_DISPLAY)
    assert time.monotonic() - started < 3
    stream.stop()


def test_screen_recording_off_loses_the_capture_at_once(monkeypatch, fake_child):
    stream = _capture(monkeypatch, FakeMode.RECORDING_OFF_AFTER_FIRST_START)
    stream.start(CHILD_DISPLAY)
    with pytest.raises(CaptureLost, match="screen capture lost: .*Screen Recording is off"):
        stream.latest()
    stream.stop()
    assert fake_child.read_text() == "2"


def test_stop_is_idempotent_and_the_stream_can_start_again(started):
    child = started.child.process
    with pytest.raises(RuntimeError, match="already started"):
        started.start(CHILD_DISPLAY)
    started.stop()
    started.stop()
    assert child.returncode == 0
    with pytest.raises(RuntimeError, match="not started"):
        started.latest()
    started.start(CHILD_DISPLAY)
    assert started.latest().number == 1


def test_the_parent_module_never_loads_screencapturekit():
    probe = textwrap.dedent("""
        import sys
        from vla_client.mac import ChildCapture, SckFrameSource
        print("ScreenCaptureKit" in sys.modules)
        """)
    loaded = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, check=True)
    assert loaded.stdout.strip() == "False"


@pytest.mark.skipif(not _HAS_SCK, reason="ScreenCaptureKit is not installed")
def test_a_live_stream_is_stopped_once_and_a_silent_one_fails_its_reads():
    silent_s = SILENT_FRAME_INTERVALS / 30.0

    def running(clock, sck):
        stream = SckStream(30.0)
        stream.slot = FrameSlot(CHILD_DISPLAY)
        stream.slot.put(np.zeros((6, 8, 4), dtype=np.uint8), time.monotonic())
        stream.watch = SampleWatch(30.0, clock)
        stream.stream = sck
        stream.queue = libdispatch.dispatch_queue_create(b"test.sck_stream", None)
        stream.capturing = True
        return stream

    class FakeSck:
        def __init__(self, stop_error: object = None) -> None:
            self.stop_calls = 0
            self.stop_error = stop_error

        def stopCaptureWithCompletionHandler_(self, handler) -> None:
            self.stop_calls += 1
            handler(self.stop_error)

        def removeStreamOutput_type_error_(self, receiver, output_type, error) -> None:
            return None

    clock, sck = FakeClock(), FakeSck()
    stream = running(clock, sck)
    for _ in range(3):
        clock.now += silent_s
        stream.watch.sample()
        stream.latest()
    stream.stop()
    assert sck.stop_calls == 1
    clock, sck = FakeClock(), FakeSck()
    stream = running(clock, sck)
    clock.now += silent_s + 0.1
    for _ in range(2):
        with pytest.raises(RuntimeError, match="screen stream failed: the stream sent no sample") as failed:
            stream.latest()
        assert type(failed.value.__cause__) is StreamSilent
    stream.stop()
    assert sck.stop_calls == 1
    already_stopped = Foundation.NSError.errorWithDomain_code_userInfo_(
        SCK.SCStreamErrorDomain, SCK.SCStreamErrorAttemptToStopStreamState, None
    )
    clock, sck = FakeClock(), FakeSck(already_stopped)
    stream = running(clock, sck)
    clock.now += silent_s + 0.1
    with pytest.raises(RuntimeError, match="stopCapture says macOS ended it") as failed:
        stream.latest()
    stream.stop()
    assert isinstance(failed.value.__cause__, StreamEndedBySystem)
    assert sck.stop_calls == 1
    clock, sck = FakeClock(), FakeSck("the window server went away")
    stream = running(clock, sck)
    clock.now += silent_s + 0.1
    with pytest.raises(RuntimeError, match="and stopping it failed: stopCapture failed: the window server went away"):
        stream.latest()
    stream.stop()
    assert sck.stop_calls == 1
    clock, sck = FakeClock(), FakeSck(already_stopped)
    stream = running(clock, sck)
    stream.stop()
    assert sck.stop_calls == 1
    clock, sck = FakeClock(), FakeSck("the window server went away")
    stream = running(clock, sck)
    with pytest.raises(RuntimeError, match="stopCapture failed: the window server went away"):
        stream.stop()


@pytest.mark.skipif(not _HAS_KEYS, reason="the Mac desktop libraries are not installed")
def test_press_keys_presses_in_order_and_releases_in_reverse(monkeypatch):
    log: list = []

    class FakeKeyboard:
        def press(self, key) -> None:
            log.append(("press", key))

        def release(self, key) -> None:
            log.append(("release", key))

    monkeypatch.setattr(desktop_module, "KeyboardController", lambda: FakeKeyboard())
    desktop = desktop_module.MacDesktop()
    desktop.press_keys(["cmd", "a"])
    letter = desktop_module.resolve_key("a")
    assert log == [("press", Key.cmd), ("press", letter), ("release", letter), ("release", Key.cmd)]
    assert desktop.held_keys == []
