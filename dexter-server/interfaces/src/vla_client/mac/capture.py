import logging
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import CoreMedia
import Foundation
import libdispatch
import numpy as np
import objc
import Quartz
import ScreenCaptureKit as SCK

from vla_client.config import QUEUE_DEPTH
from vla_client.mac import COMPLETION_TIMEOUT_S, SCK_FIRST_FRAME_TIMEOUT_S, STREAM_FPS, run_child
from vla_client.screen import (
    FrameSlot,
    NotStarted,
    SampleWatch,
    ScreenRecordingOff,
    ScreenStream,
    StreamEndedBySystem,
    StreamFrame,
    StreamSilent,
)
from vla_protocol import Rect

log = logging.getLogger(__name__)


class CompletionFailed(RuntimeError):
    def __init__(self, name: str, error: Any) -> None:
        super().__init__(f"{name} failed: {error}")
        self.error = error


def await_completion(call: Callable[[Callable], None], name: str) -> object:
    done = threading.Event()
    box: list = []

    def handler(*results) -> None:
        box.extend(results)
        done.set()

    call(handler)
    if not done.wait(COMPLETION_TIMEOUT_S):
        raise TimeoutError(f"{name} did not complete within {COMPLETION_TIMEOUT_S} s")
    error = box[-1]
    if error is not None:
        raise CompletionFailed(name, error)
    return box[0] if len(box) > 1 else None


def says_already_stopped(error: Any) -> bool:
    return (
        isinstance(error, Foundation.NSError)
        and error.domain() == SCK.SCStreamErrorDomain
        and error.code() == SCK.SCStreamErrorAttemptToStopStreamState
    )


def require_screen_recording(error: BaseException) -> None:
    if not Quartz.CGPreflightScreenCaptureAccess():
        raise ScreenRecordingOff(
            "Screen Recording is off for the app that runs this client. Switch it on in System Settings, "
            "Privacy & Security, Screen Recording"
        ) from error


def match_display(content: Any, display: Rect) -> Any:
    shown = []
    for candidate in content.displays():
        frame = candidate.frame()
        rect = Rect(int(frame.origin.x), int(frame.origin.y), int(frame.size.width), int(frame.size.height))
        if rect == display:
            return candidate
        shown.append(rect)
    raise RuntimeError(f"no ScreenCaptureKit display matches {display}; found {shown}")


def read_complete_frame(sample_buffer: Any) -> np.ndarray | None:
    attachments = CoreMedia.CMSampleBufferGetSampleAttachmentsArray(sample_buffer, False)
    if not attachments or attachments[0][SCK.SCStreamFrameInfoStatus] != SCK.SCFrameStatusComplete:
        return None
    image = CoreMedia.CMSampleBufferGetImageBuffer(sample_buffer)
    if image is None:
        return None
    Quartz.CVPixelBufferLockBaseAddress(image, Quartz.kCVPixelBufferLock_ReadOnly)
    try:
        return copy_pixels(image)
    finally:
        Quartz.CVPixelBufferUnlockBaseAddress(image, Quartz.kCVPixelBufferLock_ReadOnly)


def copy_pixels(image: Any) -> np.ndarray:
    width = Quartz.CVPixelBufferGetWidth(image)
    height = Quartz.CVPixelBufferGetHeight(image)
    bytes_per_row = Quartz.CVPixelBufferGetBytesPerRow(image)
    base = Quartz.CVPixelBufferGetBaseAddress(image)
    if base is None:
        raise RuntimeError("the pixel buffer has no base address")
    raw = np.frombuffer(base.as_buffer(bytes_per_row * height), dtype=np.uint8)
    return raw.reshape(height, bytes_per_row)[:, : width * 4].copy().reshape(height, width, 4)


class StreamEnded(RuntimeError):
    pass


class FrameReceiver(Foundation.NSObject, protocols=[objc.protocolNamed("SCStreamOutput")]):

    def stream_didOutputSampleBuffer_ofType_(self, stream, sample_buffer, output_type) -> None:
        if output_type != SCK.SCStreamOutputTypeScreen:
            return
        self.watch.sample()
        pool = Foundation.NSAutoreleasePool.alloc().init()
        try:
            pixels = read_complete_frame(sample_buffer)
            if pixels is not None:
                self.slot.put(pixels, time.monotonic())
        except Exception as error:  # noqa: BLE001
            self.slot.fail(error)
        finally:
            del pool


class StreamDelegate(Foundation.NSObject, protocols=[objc.protocolNamed("SCStreamDelegate")]):

    def stream_didStopWithError_(self, stream, error) -> None:
        self.slot.fail(StreamEnded(f"SCStream stopped: {error}"))


def failing_start(slot: FrameSlot) -> Callable[[object], None]:

    def handler(error: object) -> None:
        if error is not None:
            slot.fail(StreamEnded(f"startCapture failed: {error}"))

    return handler


def whole_display_filter(screen: Any) -> Any:
    return SCK.SCContentFilter.alloc().initWithDisplay_excludingApplications_exceptingWindows_(screen, [], [])


class SckStream(ScreenStream):

    def __init__(self, fps: float = STREAM_FPS):
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        self.fps = fps
        self.slot: FrameSlot | NotStarted = NotStarted()
        self.stream: Any = None
        self.receiver: Any = None
        self.delegate: Any = None
        self.watch: SampleWatch | None = None
        self.queue: Any = None
        self.capturing = False

    def start(self, display: Rect) -> None:
        if self.stream is not None:
            raise RuntimeError("screen stream is already started")
        slot = self.slot = FrameSlot(display)
        try:
            self.open_stream(slot, display)
            slot.wait_for_first(SCK_FIRST_FRAME_TIMEOUT_S)
        except BaseException as error:
            self.stop_after_failed_start()
            require_screen_recording(error)
            raise

    def stop_after_failed_start(self) -> None:
        try:
            self.stop()
        except Exception:
            log.exception("Stopping the screen stream after its failed start failed too")

    def open_stream(self, slot: FrameSlot, display: Rect) -> None:
        content = await_completion(
            SCK.SCShareableContent.getShareableContentWithCompletionHandler_, "getShareableContent"
        )
        screen = match_display(content, display)
        self.receiver = FrameReceiver.alloc().init()
        self.receiver.slot = slot
        self.receiver.watch = self.watch = SampleWatch(self.fps)
        self.delegate = StreamDelegate.alloc().init()
        self.delegate.slot = slot
        self.queue = libdispatch.dispatch_queue_create(b"vla_client.screen_stream", None)
        self.stream = SCK.SCStream.alloc().initWithFilter_configuration_delegate_(
            whole_display_filter(screen), self.configure(display), self.delegate
        )
        added, error = self.stream.addStreamOutput_type_sampleHandlerQueue_error_(
            self.receiver, SCK.SCStreamOutputTypeScreen, self.queue, None
        )
        if not added:
            raise RuntimeError(f"addStreamOutput failed: {error}")
        self.stream.startCaptureWithCompletionHandler_(failing_start(slot))
        self.capturing = True

    def configure(self, display: Rect) -> Any:
        config = SCK.SCStreamConfiguration.alloc().init()
        config.setWidth_(display.w)
        config.setHeight_(display.h)
        config.setMinimumFrameInterval_(CoreMedia.CMTimeMake(1, round(self.fps)))
        config.setPixelFormat_(Quartz.kCVPixelFormatType_32BGRA)
        config.setQueueDepth_(QUEUE_DEPTH)
        config.setShowsCursor_(True)
        return config

    def latest(self) -> StreamFrame:
        slot, watch = self.slot, self.watch
        if isinstance(slot, FrameSlot) and watch is not None and slot.error is None:
            try:
                watch.require_alive()
            except StreamSilent as silent:
                slot.fail(self.stop_silent_stream(silent))
        return slot.get()

    def stop_silent_stream(self, silent: StreamSilent) -> RuntimeError:
        self.capturing = False
        try:
            await_completion(self.stream.stopCaptureWithCompletionHandler_, "stopCapture")
        except CompletionFailed as failed:
            if says_already_stopped(failed.error):
                return StreamEndedBySystem(f"{silent}, and stopCapture says macOS ended it: {failed.error}")
            return StreamSilent(f"{silent}, and stopping it failed: {failed}")
        except TimeoutError as timeout:
            return StreamSilent(f"{silent}, and stopping it failed: {timeout}")
        return silent

    def stop(self) -> None:
        stream, queue, receiver = self.stream, self.queue, self.receiver
        slot, capturing = self.slot, self.capturing
        self.stream = self.queue = self.receiver = self.delegate = self.watch = None
        self.slot = NotStarted()
        self.capturing = False
        if stream is None:
            return
        error = slot.error if isinstance(slot, FrameSlot) else None
        try:
            if capturing and not isinstance(error, StreamEnded):
                stop_running_stream(stream)
        finally:
            stream.removeStreamOutput_type_error_(receiver, SCK.SCStreamOutputTypeScreen, None)
            libdispatch.dispatch_sync(queue, lambda: None)


def stop_running_stream(stream: Any) -> None:
    try:
        await_completion(stream.stopCaptureWithCompletionHandler_, "stopCapture")
    except CompletionFailed as failed:
        if not says_already_stopped(failed.error):
            raise
        log.info("macOS had already ended the stream that was stopping: %s", failed.error)


def main() -> None:
    sys.exit(run_child(sys.argv[1:], SckStream))


if __name__ == "__main__":
    main()
