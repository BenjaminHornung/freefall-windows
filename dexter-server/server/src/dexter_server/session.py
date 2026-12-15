import asyncio
import io
import logging
import math
import statistics
import time
from dataclasses import dataclass

from PIL import Image
from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosed

from dexter_model.episode import (
    CLICK_DIMS,
    ObservationHistory,
    PixelRect,
    PixelSize,
    ServedGrids,
    TargetNotServed,
    TaskStatus,
    fit_target,
    format_task_prompt,
    obs_history_native_offsets,
)
from dexter_server.config import (
    COMPLETE_THRESHOLD,
    IMAGES_PER_REQUEST,
    IMPOSSIBLE_THRESHOLD,
    MODEL_FAILED,
    MODEL_NAME,
    NO_TASK_YET,
    PLAY_NUMBERS,
    PROBE_INSTRUCTION,
    PROBE_SESSION,
    PROMPT_DEVICE,
    REFUSED,
    STEP_STATUSES,
)
from dexter_server.runner import Fire, FireResult, Runner, ServerConfig
from vla_protocol import messages as thin
from vla_protocol.messages import Rect

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class JpegFrame:
    jpeg: bytes
    hw: tuple[int, int]

    @classmethod
    def read(cls, jpeg: bytes) -> "JpegFrame":
        return cls(jpeg, read_jpeg_hw(jpeg))


@dataclass(frozen=True)
class Observation:
    session_id: str
    frame: JpegFrame | None
    state: list[float]
    frame_id: int
    t: float
    request: bool


_JPEG_SOF_MARKERS = frozenset(
    {
        0xC0,
        0xC1,
        0xC2,
        0xC3,
        0xC5,
        0xC6,
        0xC7,
        0xC9,
        0xCA,
        0xCB,
        0xCD,
        0xCE,
        0xCF,
    }
)


def _parse_jpeg_hw(jpeg: bytes) -> tuple[int, int] | None:
    n = len(jpeg)
    if n < 4 or jpeg[0] != 0xFF or jpeg[1] != 0xD8:
        raise ValueError("a frame is no JPEG")
    pos = 2
    while pos < n:
        while pos < n and jpeg[pos] != 0xFF:
            pos += 1
        while pos < n and jpeg[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = jpeg[pos]
        pos += 1
        if marker in (0x00, 0x01, 0xD8) or 0xD0 <= marker <= 0xD7:
            continue
        if marker in (0xD9, 0xDA):
            break
        if pos + 2 > n:
            break
        seg_len = int.from_bytes(jpeg[pos : pos + 2], "big")
        if seg_len < 2 or pos + seg_len > n:
            break
        if marker in _JPEG_SOF_MARKERS and pos + 7 <= n:
            height = int.from_bytes(jpeg[pos + 3 : pos + 5], "big")
            width = int.from_bytes(jpeg[pos + 5 : pos + 7], "big")
            if height > 0 and width > 0:
                return height, width
        pos += seg_len
    return None


def read_jpeg_hw(jpeg: bytes) -> tuple[int, int]:
    parsed = _parse_jpeg_hw(jpeg)
    if parsed is not None:
        return parsed
    try:
        with Image.open(io.BytesIO(jpeg), formats=["JPEG"]) as image:
            return image.height, image.width
    except Exception as error:
        raise ValueError("a frame is no JPEG") from error


@dataclass(frozen=True)
class ModelCall:
    session_id: str
    frame_id: int
    fire: Fire


def is_still_hold(newest: list[float] | None, state: list[float]) -> bool:
    if newest is None:
        return False
    held = any(newest[dim] != 0 and state[dim] != 0 for dim in CLICK_DIMS)
    return held and newest[0] == state[0] and newest[1] == state[1]


class ConnectionState:
    def __init__(self, config: ServerConfig, task: str):
        self.config = config
        self.task = task
        self.session_id: str | None = None
        self.request_pending = False
        self.history = ObservationHistory[JpegFrame](
            obs_history_native_offsets(
                config.n_history_cursor_states,
                config.history_stride,
                config.control_hz,
                config.control_hz,
            ),
            input_frame_stride_ms=config.input_frame_stride_ms,
            frames_kept=count_frames_kept(config),
            control_hz=config.control_hz,
        )

    def begin(self, session_id: str) -> None:
        if self.session_id is not None:
            raise ValueError(f"session {self.session_id!r} is still active")
        self.session_id = session_id
        self.history.clear()
        self.request_pending = False

    def end(self, session_id: str) -> None:
        self.require_session(session_id)
        self.session_id = None

    def require_session(self, session_id: str) -> None:
        if session_id != self.session_id:
            raise ValueError(
                f"session {session_id!r} is not the active session {self.session_id!r}"
            )

    def observe(self, observation: Observation) -> None:
        self.require_session(observation.session_id)
        if observation.frame is None:
            raise ValueError(
                f"observation {observation.frame_id} has no image, and the model reads every capture"
            )
        frame_ids = self.history.frame_ids
        if frame_ids and observation.frame_id <= frame_ids[-1]:
            raise ValueError(
                f"observation {observation.frame_id} is not after the newest one {frame_ids[-1]}"
            )
        if is_still_hold(self.history.newest_state, observation.state):
            self.history.drop_newest()
        self.history.append(
            observation.frame, observation.state, observation.frame_id, observation.t
        )
        if observation.request:
            self.request_pending = True

    def switch_task(self, session_id: str, task: str, frame_id: int) -> None:
        self.require_session(session_id)
        self.history.switch_task(task, frame_id)

    def take_call(self) -> ModelCall | None:
        if self.session_id is None or not self.request_pending:
            return None
        window = self.history.read_window(
            len(self.history) - 1, self.config.click_hold_ms
        )
        frame_id = window.frame_ids[-1]
        self.request_pending = False
        fire = Fire(
            jpegs=[frame.jpeg for frame in window.frames],
            states=window.states,
            times=window.times,
            instruction_start=self.history.instruction_start(frame_id),
            task=self.history.task_in_force(self.task, frame_id),
        )
        return ModelCall(self.session_id, frame_id, fire)


def count_frames_kept(config: ServerConfig) -> int:
    stride_rows = math.ceil(config.input_frame_stride_ms * config.control_hz / 1000)
    return 2 * (stride_rows + 2 * config.history_stride)


def build_probe(config: ServerConfig, task: str, frame: JpegFrame) -> Fire:
    state = ConnectionState(config, task)
    state.begin(PROBE_SESSION)
    state.observe(
        Observation(PROBE_SESSION, frame, [0.0] * config.action_dim, 0, 0.0, True)
    )
    call = state.take_call()
    if call is None:
        raise RuntimeError("the probe made no call")
    return call.fire


def fit_view(display: Rect, wanted: Rect, served: ServedGrids) -> Rect:
    fitted = fit_target(
        to_pixel_rect(wanted),
        PixelSize(wanted.w, wanted.h),
        (to_pixel_rect(display),),
        served,
    )
    return Rect(fitted.x, fitted.y, fitted.w, fitted.h)


def to_pixel_rect(rect: Rect) -> PixelRect:
    return PixelRect(rect.x, rect.y, rect.w, rect.h)


def build_thin_config(served: ServerConfig) -> thin.ServerConfigMessage:
    schedule = thin.ImageSchedule(
        served.chunk_size,
        IMAGES_PER_REQUEST,
        served.history_stride,
        image_on_every_capture=True,
    )
    combine = thin.CombineRule(thin.CombineRuleName.PLAY_STEPS, {})
    config = thin.ServerConfigMessage(
        served.control_hz, schedule, PLAY_NUMBERS, combine, model=MODEL_NAME
    )
    return thin.ServerConfigMessage.from_map(config.to_map())


class Refused(Exception): ...


class ModelCallFailed(Exception):
    pass


def close_reason(error: object) -> str:
    return str(error).encode()[: thin.MAX_CLOSE_REASON_BYTES].decode(errors="ignore")


class Connection:
    def __init__(
        self,
        ws: ServerConnection,
        runner: Runner,
        config: thin.ServerConfigMessage,
        checked_sizes: set[tuple[int, int]],
    ):
        self.ws = ws
        self.runner = runner
        self.config = config
        self.checked_sizes = checked_sizes
        self.model_lock = asyncio.Lock()
        self.new_frame = asyncio.Event()
        self.closing = False
        self.round_trips_ms: list[float] = []
        self.capture: thin.Rect | None = None
        self.task_set = False

    async def serve(self, first: bytes) -> None:
        try:
            await self.run(first)
        except ConnectionClosed:
            pass
        except Refused as error:
            log.warning("client refused: %s", error)
            await self.ws.close(REFUSED, close_reason(error))
        except ModelCallFailed as error:
            await self.ws.close(MODEL_FAILED, close_reason(error))
        finally:
            self.log_calls()

    async def run(self, first: bytes) -> None:
        await self.handshake(first)
        await self.play()

    async def handshake(self, first: bytes) -> None:
        try:
            client = thin.decode(first)
        except ValueError as error:
            raise Refused(f"bad config: {error}") from error
        if not isinstance(client, thin.ConfigMessage):
            raise Refused("the first message must be config")
        log.info(
            "client package %s on %s", client.package_version, client.platform.value
        )
        self.state = ConnectionState(self.runner.checkpoint, NO_TASK_YET)
        await self.send(self.config)

    async def send(self, message: thin.Message) -> None:
        await self.ws.send(thin.encode(message))

    async def play(self) -> None:
        jobs = [
            asyncio.create_task(self.receive()),
            asyncio.create_task(self.call_model()),
        ]
        try:
            await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for job in jobs:
                job.cancel()
            await asyncio.wait(jobs)
        failures = [
            job.exception()
            for job in jobs
            if not job.cancelled() and job.exception() is not None
        ]
        for failure in failures[1:]:
            if not isinstance(failure, ConnectionClosed):
                log.error("a second task failed", exc_info=failure)
        if failures:
            raise failures[0]

    async def receive(self) -> None:
        async for data in self.ws:
            try:
                if not isinstance(data, bytes):
                    raise Refused("expected a binary message")
                await self.dispatch(data)
            except ValueError as error:
                raise Refused(f"bad message: {error}") from error

    async def dispatch(self, data: bytes) -> None:
        match thin.decode(data):
            case thin.SessionMessage(
                type=thin.MessageType.SESSION_BEGIN, session_id=session_id
            ):
                await self.begin_session(session_id)
            case thin.SessionMessage(
                type=thin.MessageType.SESSION_END, session_id=session_id
            ):
                await self.end_session(session_id)
            case thin.SignalMessage(type=thin.MessageType.KEEPALIVE):
                return
            case thin.ViewMessage() as message:
                await self.set_view(message)
            case thin.WarmupMessage() as message:
                await self.warm_up(message)
            case thin.ObsMessage() as message:
                await self.observe_frame(message)
            case thin.InstructionMessage() as message:
                self.instruct(message)
            case message:
                raise Refused(f"unexpected message {type(message).__name__}")

    async def set_view(self, message: thin.ViewMessage) -> None:
        if self.state.session_id is not None:
            await self.send(
                thin.ViewRefusedMessage(
                    "the view cannot change while a session is active"
                )
            )
            return
        self.capture = None
        try:
            self.capture = fit_view(message.display, message.wanted, self.runner.served)
        except TargetNotServed as error:
            await self.send(thin.ViewRefusedMessage(str(error)))
            return
        await self.send(thin.ViewSetMessage(self.capture))

    def require_capture(self, what: str) -> thin.Rect:
        if self.capture is None:
            raise Refused(f"{what} needs a view the server has set")
        return self.capture

    async def warm_up(self, message: thin.WarmupMessage) -> None:
        if self.state.session_id is not None:
            raise Refused("warmup is only valid between sessions")
        capture = self.require_capture("warmup")
        frame = JpegFrame.read(message.jpeg)
        if frame.hw != (capture.h, capture.w):
            raise Refused(
                f"the warmup frame is {frame.hw[1]}x{frame.hw[0]}, the capture is {capture.w}x{capture.h}"
            )
        if frame.hw not in self.checked_sizes:
            async with self.model_lock:
                await self.forward(
                    build_probe(
                        self.runner.checkpoint, self.prompt(PROBE_INSTRUCTION), frame
                    )
                )
            self.checked_sizes.add(frame.hw)
        await self.send(thin.SignalMessage(thin.MessageType.WARMUP_DONE))

    def prompt(self, text: str) -> str:
        capture = self.require_capture("an instruction")
        if not text.strip():
            raise Refused("the instruction is blank")
        return format_task_prompt(text.strip(), PROMPT_DEVICE, capture.w, capture.h)

    async def begin_session(self, session_id: str) -> None:
        capture = self.require_capture("session_begin")
        if (capture.h, capture.w) not in self.checked_sizes:
            raise Refused(
                f"session_begin needs a warmup of the {capture.w}x{capture.h} capture"
            )
        async with self.model_lock:
            self.state.begin(session_id)
        self.task_set = False
        await self.send(thin.SessionMessage(thin.MessageType.SESSION_READY, session_id))

    async def end_session(self, session_id: str) -> None:
        self.state.require_session(session_id)
        self.closing = True
        async with self.model_lock:
            self.state.end(session_id)
            self.closing = False
        self.task_set = False
        await self.send(thin.SessionMessage(thin.MessageType.SESSION_ENDED, session_id))

    def instruct(self, message: thin.InstructionMessage) -> None:
        self.state.require_session(message.session_id)
        prompt = self.prompt(message.text)
        if self.task_set:
            self.state.switch_task(message.session_id, prompt, message.frame_id)
        else:
            self.state.task = prompt
            self.task_set = True

    async def observe_frame(self, message: thin.ObsMessage) -> None:
        self.state.require_session(message.session_id)
        if not self.task_set:
            raise Refused("an obs needs the first instruction of its session")
        frame = None if message.jpeg is None else JpegFrame.read(message.jpeg)
        require_capture_size(frame, self.require_capture("an obs"))
        self.state.observe(
            Observation(
                message.session_id,
                frame,
                list(message.state),
                message.frame_id,
                message.t,
                message.request,
            )
        )
        self.new_frame.set()
        await self.send(thin.ObsAckMessage(message.session_id, message.frame_id))

    async def call_model(self) -> None:
        while True:
            await self.new_frame.wait()
            self.new_frame.clear()
            while await self.call_once():
                pass

    async def call_once(self) -> bool:
        async with self.model_lock:
            call = None if self.closing else self.state.take_call()
            if call is None:
                return False
            started = time.perf_counter()
            result = await self.forward(call.fire)
            elapsed_ms = (time.perf_counter() - started) * 1000
            self.round_trips_ms.append(elapsed_ms)
            if not self.closing:
                await self.send_actions(call, result, elapsed_ms)
        return True

    async def forward(self, fire: Fire) -> FireResult:
        try:
            result = await self.runner.fire(fire)
        except Exception as error:
            log.exception("the model call failed")
            raise ModelCallFailed(f"the model call failed: {error}") from error
        checkpoint = self.runner.checkpoint
        if result.actions.shape != (checkpoint.chunk_size, checkpoint.action_dim):
            raise ModelCallFailed(
                f"the model call failed: it answered actions of shape {result.actions.shape}"
            )
        return result

    async def send_actions(
        self, call: ModelCall, result: FireResult, elapsed_ms: float
    ) -> None:
        first_frame_id = call.frame_id + self.runner.checkpoint.action_offset
        status = decide_step_status(result.task_status)
        await self.send(
            thin.ActionsMessage(
                call.session_id,
                tuple(map(tuple, result.actions.tolist())),
                first_frame_id,
                call.frame_id,
                float(elapsed_ms),
                status,
            )
        )

    def log_calls(self) -> None:
        times = sorted(self.round_trips_ms)
        if not times:
            log.info("connection ended, no model calls")
            return
        p95 = times[min(len(times) - 1, int(len(times) * 0.95))]
        log.info(
            "connection ended, %d model calls, round trip ms: median %.1f p95 %.1f max %.1f",
            len(times),
            statistics.median(times),
            p95,
            times[-1],
        )


def require_capture_size(frame: JpegFrame | None, capture: thin.Rect) -> None:
    if frame is not None and frame.hw != (capture.h, capture.w):
        raise Refused(
            f"the obs frame is {frame.hw[1]}x{frame.hw[0]}, the capture is {capture.w}x{capture.h}"
        )


def decide_step_status(task_status: tuple[float, float, float]) -> thin.StepStatus:
    return STEP_STATUSES[
        TaskStatus.crossed(task_status, COMPLETE_THRESHOLD, IMPOSSIBLE_THRESHOLD)
    ]
