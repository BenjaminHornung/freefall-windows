import logging
import queue
import socket
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import partial
from typing import Protocol, TypeVar

import httpx
import msgpack
import websockets.exceptions
import websockets.sync.client
from websockets.exceptions import ConnectionClosed, WebSocketException
from websockets.sync.client import connect

from vla_client.config import (
    ANSWER_TIMEOUT_S,
    CONNECT_S,
    DETAIL_TEXT_CHARS,
    DOUBLE_PRESS,
    HANDSHAKE_S,
    HTTP_KEY_REFUSED,
    KEY_REFUSED_PREFIX,
    KEY_REFUSED_STATUSES,
    LAN_OR_INTERNET_ROUND_TRIP_WITHIN_S,
    NOT_FOUND,
    OBS_QUEUE_MAX,
    OUTBOUND_S,
    POLL_S,
    QUEUE_WAIT_S,
    READY_POLL_S,
    REQUEST_TIMEOUT_S,
    SERVER_ERROR,
    SESSION_S,
    SOCKET_BUFFER_BYTES,
    THREAD_JOIN_S,
    UNSERVED_PROTOCOL_VERSION,
    WAIT_FLOOR_S,
    WAIT_SLICE_S,
    WARMUP_S,
    WATCH_S,
)
from vla_client.screen import (
    CaptureLost,
    CaptureRestart,
    CursorExecutor,
    Desktop,
    FrameSource,
    MouseCommand,
    MouseIntent,
    MousePolicy,
    ScreenPoint,
    screen_to_norm,
    sizeable,
)
from vla_protocol import (
    CLOSE_KEY_REFUSED,
    CLOSE_POLICY,
    CLOSE_REFUSED,
    RECONNECTED_CLOSES,
    ActionsMessage,
    CombineRuleName,
    ConfigMessage,
    InstructionMessage,
    Message,
    MessageType,
    ObsAckMessage,
    ObsMessage,
    Platform,
    Rect,
    ServerConfigMessage,
    SessionMessage,
    SignalMessage,
    StepStatus,
    ViewMessage,
    ViewRefusedMessage,
    ViewSetMessage,
    WarmupMessage,
    decode,
    encode,
)

log = logging.getLogger(__name__)


class LiveClock:

    def __init__(self, hz: int, timer: Callable[[], float] = time.monotonic):
        self.hz = hz
        self.timer = timer
        self.start = timer()

    def reset(self) -> None:
        self.start = self.timer()

    def frame_at(self) -> int:
        return int(self.time_s() * self.hz)

    def time_s(self) -> float:
        return self.timer() - self.start

    def seconds_until(self, frame: int) -> float:
        return max(0.0, frame / self.hz - self.time_s())


View = int | Rect


class Phase(Enum):
    OPENING = "opening"
    READY = "ready"
    RECONNECTING = "reconnecting"
    CLOSED = "closed"
    FAILED = "failed"


LIVE_PHASES = (Phase.OPENING, Phase.READY, Phase.RECONNECTING)
ENDED_PHASES = (Phase.CLOSED, Phase.FAILED)


@dataclass(frozen=True)
class SessionState:
    phase: Phase
    detail: str | None = None
    model: str | None = None

    def shown(self) -> str:
        suffix = "" if self.detail is None else f": {self.detail}"
        return f"session {self.phase.value}{suffix}"


class EndRule(Enum):
    RELEASE = "release"
    STATUS = "status"


class PointerHow(Enum):
    RELEASED = "released"
    COMPLETE = "complete"
    IMPOSSIBLE = "impossible"
    TIMED_OUT = "timed out"
    STOPPED = "stopped"


@dataclass(frozen=True)
class PointerEnd:
    how: PointerHow
    seconds: float


class Refused(Exception): ...


class Session(Protocol):
    def open(self) -> None: ...

    def close(self) -> None: ...

    def state(self) -> SessionState: ...

    def play_pointer(
        self,
        instruction: str,
        view: View | None,
        timeout_s: float,
        stopped: threading.Event,
        end_rule: EndRule = EndRule.RELEASE,
    ) -> PointerEnd: ...

    def send_keys(self, keys: list[str]) -> None: ...

    def type_text(self, text: str) -> None: ...

    def scroll(self, x: float, y: float, notches: int) -> None: ...

    def frame(self, view: View | None) -> bytes: ...

    def keepalive(self) -> None: ...

    def capture_restarts(self) -> tuple[CaptureRestart, ...]: ...


class SessionStatus(str, Enum):
    PENDING = "pending"
    OPEN = "open"
    CLOSED = "closed"
    FAILED = "failed"


class ApiError(RuntimeError):

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class KeyRefused(ApiError):
    pass


@dataclass(frozen=True)
class ModelInfo:
    name: str
    default: bool
    sessions_at_once: int


@dataclass(frozen=True)
class SessionView:
    id: str
    status: SessionStatus
    model: str | None
    client_url: str | None
    queue_position: int | None
    reason: str | None

    @classmethod
    def parse(cls, answer: dict) -> "SessionView":
        try:
            return cls(
                id=answer["id"],
                status=SessionStatus(answer["status"]),
                model=answer.get("model"),
                client_url=answer.get("client_url"),
                queue_position=answer.get("queue_position"),
                reason=answer.get("error") or answer.get("closing_reason"),
            )
        except (KeyError, ValueError, TypeError) as error:
            raise ApiError(f"the API answered an unknown session view: {error!r}") from error


@dataclass(frozen=True)
class OpenedSession:
    view: SessionView
    key: str = field(repr=False)


def read_detail(response: httpx.Response) -> str:
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        return response.text[:DETAIL_TEXT_CHARS]
    return detail if isinstance(detail, str) else str(detail)


def read_json(response: httpx.Response, method: str, path: str) -> dict:
    if response.status_code in KEY_REFUSED_STATUSES:
        raise KeyRefused(read_detail(response), response.status_code)
    if response.status_code >= httpx.codes.BAD_REQUEST:
        raise ApiError(f"{method} {path}: {read_detail(response)}", response.status_code)
    return response.json()


class HostedApi:
    def __init__(self, base_url: str, key: str, transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.http = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {key}"},
            timeout=REQUEST_TIMEOUT_S,
            transport=transport,
        )

    def models(self) -> list[ModelInfo]:
        answer = self.call("GET", "/api/vla/models")
        try:
            return [ModelInfo(item["name"], item["default"], item["sessions_at_once"]) for item in answer["items"]]
        except (KeyError, TypeError) as error:
            raise ApiError(f"the API answered an unknown model list: {error!r}") from error

    def open_session(self, model: str | None) -> OpenedSession:
        body = {} if model is None else {"model": model}
        answer = self.call("POST", "/api/vla/sessions", json=body)
        key = answer.get("key")
        if not key:
            raise ApiError(f"the API opened VLA session {answer.get('id')} without a key")
        return OpenedSession(SessionView.parse(answer), key)

    def wait(self, session_id: str) -> SessionView:
        path = f"/api/vla/sessions/{session_id}"
        try:
            response = self.request("GET", f"{path}/wait", timeout=httpx.Timeout(REQUEST_TIMEOUT_S, read=WAIT_SLICE_S))
        except httpx.ReadTimeout:
            return SessionView.parse(self.call("GET", path))
        except httpx.TransportError as error:
            raise ApiError(f"cannot reach the API at {self.base_url}: {error}") from error
        return SessionView.parse(read_json(response, "GET", f"{path}/wait"))

    def close(self, session_id: str) -> None:
        try:
            self.call("POST", f"/api/vla/sessions/{session_id}/close")
        except ApiError as error:
            if error.status_code != NOT_FOUND:
                raise

    def request(self, method: str, path: str, **kwargs) -> httpx.Response:
        return self.http.request(method, path, **kwargs)

    def call(self, method: str, path: str, **kwargs) -> dict:
        try:
            response = self.request(method, path, **kwargs)
        except httpx.TransportError as error:
            raise ApiError(f"cannot reach the API at {self.base_url}: {error}") from error
        return read_json(response, method, path)


class ProbeOutcome(Enum):
    FOUND = "found"
    BUSY = "busy"
    KEY_REFUSED = "key refused"
    NONE = "none"


@dataclass(frozen=True)
class ProbeResult:
    outcome: ProbeOutcome
    detail: str

    @property
    def found(self) -> bool:
        return self.outcome in (ProbeOutcome.FOUND, ProbeOutcome.BUSY)


def probe_server(url: str, key: str | None) -> ProbeResult:
    headers = None if key is None else {"Authorization": f"Bearer {key}"}
    try:
        with connect(
            url,
            compression=None,
            open_timeout=LAN_OR_INTERNET_ROUND_TRIP_WITHIN_S,
            close_timeout=LAN_OR_INTERNET_ROUND_TRIP_WITHIN_S,
            additional_headers=headers,
        ) as ws:
            ws.send(msgpack.packb({"protocol_version": UNSERVED_PROTOCOL_VERSION}))
            ws.recv(timeout=LAN_OR_INTERNET_ROUND_TRIP_WITHIN_S)
    except ConnectionClosed as closed:
        return read_close(closed)
    except (OSError, TimeoutError, WebSocketException) as error:
        return ProbeResult(ProbeOutcome.NONE, f"nothing answers there: {error or type(error).__name__}")
    return ProbeResult(ProbeOutcome.NONE, "the server answered a message a Dexter-1 server refuses")


def read_close(closed: ConnectionClosed) -> ProbeResult:
    received = closed.rcvd
    if received is None:
        return ProbeResult(ProbeOutcome.NONE, "the connection dropped without a close code")
    if received.code == CLOSE_REFUSED:
        return ProbeResult(ProbeOutcome.FOUND, "a Dexter-1 server answers")
    if received.code == CLOSE_POLICY:
        return ProbeResult(ProbeOutcome.BUSY, f"a Dexter-1 server answers and is busy: {received.reason}")
    if received.code == CLOSE_KEY_REFUSED:
        return ProbeResult(ProbeOutcome.KEY_REFUSED, "a Dexter-1 server answers and refuses the key")
    return ProbeResult(ProbeOutcome.NONE, f"the server closed with code {received.code}: {received.reason}")


State = tuple[float, float, float, float, float]


class NotAStepModel(ValueError):
    pass


def require_step_model(config: ServerConfigMessage) -> None:
    if config.combine.name is not CombineRuleName.PLAY_STEPS:
        raise NotAStepModel(
            f"this client plays step models only, the server's combine rule is {config.combine.name.value}"
        )
    if not config.image_schedule.image_on_every_capture:
        raise NotAStepModel("this client plays models that read an image of every capture, the server's model does not")


class MouseOutput(Protocol):
    def position(self) -> ScreenPoint: ...

    def apply(self, command: MouseCommand) -> None: ...


@dataclass(frozen=True)
class Step:
    start: int
    source: ActionsMessage

    @property
    def end(self) -> int:
        return self.start + len(self.source.rows)

    @property
    def next_request(self) -> int:
        if presses_twice(self.source.rows):
            return self.end
        offset = self.source.first_frame_id - self.source.read_frame_id
        return self.start + max(1, len(self.source.rows) - offset)


def presses_twice(rows: tuple[tuple[float, ...], ...], threshold: float = 0.5) -> bool:
    for column in (2, 3):
        down = [row[column] >= threshold for row in rows]
        if sum(1 for before, now in zip([False, *down[:-1]], down, strict=True) if now and not before) >= DOUBLE_PRESS:
            return True
    return False


@dataclass(frozen=True)
class Sample:
    state: State
    request: bool


class StepPlayer:
    def __init__(
        self, config: ServerConfigMessage, rect: Rect, mouse: MouseOutput, end_rule: EndRule = EndRule.RELEASE
    ):
        require_step_model(config)
        self.end_rule = end_rule
        self.request_stride = config.image_schedule.request_stride
        self.rect = rect
        self.mouse = mouse
        self.cursor = CursorExecutor(config.play.cursor_deadzone)
        self.policy = MousePolicy(config.play)
        self.steps: list[Step] = []
        self.last_request_frame: int | None = None
        self.request_before: int | None = None
        self.awaiting_step = False
        self.request_after = 0
        self.last_observed_frame = -1
        self.last_ticked_frame = -1
        self.released = False
        self.input_sent = False
        self.commanded: ScreenPoint | None = None

    def take_step(self, message: ActionsMessage, frame: int) -> Step:
        start = max([frame, *(step.end for step in self.steps)])
        step = Step(start, message)
        self.steps = [kept for kept in self.steps if kept.end > frame] + [step]
        self.awaiting_step = False
        self.request_after = step.next_request
        return step

    def tick(self, frame: int) -> None:
        if frame <= self.last_ticked_frame:
            raise ValueError(f"frame {frame} is not after the last ticked frame {self.last_ticked_frame}")
        missed = range(self.last_ticked_frame + 1, frame)
        self.last_ticked_frame = frame
        for missed_frame in missed:
            intent = self.plan(missed_frame)
            if intent is not None and self.policy.has_input(intent):
                self.execute(intent)
            if self.released:
                return
        intent = self.plan(frame)
        if intent is not None:
            self.execute(intent)

    def plan(self, frame: int) -> MouseIntent | None:
        step = next((step for step in self.steps if step.start <= frame < step.end), None)
        if step is None:
            return None
        row = frame - step.start
        x, y, left, right, scroll = step.source.rows[row]
        x, y = self.cursor.advance((x, y))
        return MouseIntent(x, y, left, right, scroll)

    def execute(self, intent: MouseIntent) -> None:
        decision = self.policy.decide(intent, self.rect)
        command = decision.command
        if decision.released:
            command = replace(command, position=self.commanded_point())
            self.released = self.end_rule is EndRule.RELEASE
        self.mouse.apply(command)
        self.commanded = command.position
        self.input_sent = self.input_sent or command.left_down or command.right_down or command.scroll_ticks != 0

    def commanded_point(self) -> ScreenPoint:
        if self.commanded is None:
            raise RuntimeError("a release that ends the action needs a press posted before it")
        return self.commanded

    def observe(self, frame: int, position: ScreenPoint) -> Sample:
        if frame <= self.last_observed_frame:
            raise ValueError(f"frame {frame} is not after the last observed frame {self.last_observed_frame}")
        self.last_observed_frame = frame
        request = self.request_due(frame)
        if request:
            self.request_before = self.last_request_frame
            self.last_request_frame = frame
            self.awaiting_step = True
        x, y = screen_to_norm(position, self.rect)
        state = (x, y, float(self.policy.left_down), float(self.policy.right_down), self.policy.take_scroll())
        return Sample(state, request)

    def request_dropped(self) -> None:
        self.last_request_frame = self.request_before
        self.awaiting_step = False

    def request_due(self, frame: int) -> bool:
        if self.last_request_frame is None:
            return True
        return (
            not self.awaiting_step
            and frame >= self.request_after
            and frame - self.last_request_frame >= self.request_stride
        )


Reply = TypeVar("Reply", bound=Message)


class SessionLost(RuntimeError): ...


class Cancelled(RuntimeError): ...


class ConnectionDropped(ConnectionError):

    def __init__(self, close: "CloseInfo"):
        super().__init__(f"the connection to the server closed: {close.shown()}")
        self.close = close


class ViewRefusedError(RuntimeError): ...


class ProtocolError(RuntimeError): ...


@dataclass(frozen=True)
class CloseInfo:
    code: int | None
    reason: str
    fatal: bool = False

    @property
    def reconnects(self) -> bool:
        return not self.fatal and (self.code is None or self.code in RECONNECTED_CLOSES)

    def shown(self) -> str:
        code = "no close code" if self.code is None else f"close code {self.code}"
        return f"{code}, {self.reason}" if self.reason else code


@dataclass(frozen=True)
class RetryPlan:
    attempts: int = 10
    first_wait_s: float = 2.0
    max_wait_s: float = 30.0
    busy_wait_s: float = 2.0
    busy_limit_s: float = 40.0


def close_info(error: websockets.exceptions.ConnectionClosed) -> CloseInfo:
    received = error.rcvd
    if received is None:
        return CloseInfo(None, str(error))
    return CloseInfo(received.code, received.reason)


def as_bytes(data: str | bytes) -> bytes:
    if not isinstance(data, bytes):
        raise ProtocolError(f"expected a binary WebSocket frame, got text: {data[:80]!r}")
    return data


class Connection:
    def __init__(
        self,
        url: str,
        key: str | None,
        on_close: Callable[["Connection", CloseInfo], None],
    ):
        self.url = url
        self.key = key
        self.on_close = on_close
        self.ending_session_ids: set[str] = set()
        self.awaited: dict[tuple[MessageType, str], float] = {}
        self.awaited_lock = threading.Lock()
        self.ws: websockets.sync.client.ClientConnection | None = None
        self.config: ServerConfigMessage | None = None
        self.replies: queue.Queue[Message] = queue.Queue()
        self.actions: queue.Queue[ActionsMessage] = queue.Queue()
        self.outbound: queue.Queue[bytes] = queue.Queue(maxsize=OBS_QUEUE_MAX)
        self.session_id: str | None = None
        self.closed: CloseInfo | None = None
        self.close_lock = threading.Lock()
        self.stopping = threading.Event()
        self.threads: list[threading.Thread] = []

    def open(self, cancelled: threading.Event, package_version: str, platform: Platform) -> ServerConfigMessage:
        headers = None if self.key is None else {"Authorization": f"Bearer {self.key}"}
        self.ws = websockets.sync.client.connect(
            self.url, compression=None, open_timeout=CONNECT_S, additional_headers=headers
        )
        try:
            self.ws.send(encode(ConfigMessage(package_version, platform)))
            self.config = self.read_server_config(self.ws, cancelled)
        except BaseException:
            self.ws.close()
            raise
        self.tune_socket()
        self.start_threads()
        return self.config

    def tune_socket(self) -> None:
        assert self.ws is not None
        options = (
            (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),
            (socket.SOL_SOCKET, socket.SO_SNDBUF, SOCKET_BUFFER_BYTES),
            (socket.SOL_SOCKET, socket.SO_RCVBUF, SOCKET_BUFFER_BYTES),
        )
        for level, option, value in options:
            try:
                self.ws.socket.setsockopt(level, option, value)
            except OSError as error:
                log.warning("setsockopt(%s) failed: %s", option, error)

    def read_server_config(
        self, ws: websockets.sync.client.ClientConnection, cancelled: threading.Event
    ) -> ServerConfigMessage:
        data = receive_handshake_frame(ws, cancelled, HANDSHAKE_S)
        try:
            message = decode(data)
        except ValueError as error:
            raise ProtocolError(f"bad server_config: {error}") from error
        if not isinstance(message, ServerConfigMessage):
            raise ProtocolError(f"expected server_config, got {type(message).__name__}")
        return self.check_server_config(message)

    def check_server_config(self, message: ServerConfigMessage) -> ServerConfigMessage:
        if message.allowed_features:
            raise ProtocolError(
                f"the server granted {feature_names(message.allowed_features)}, which this client did not ask for"
            )
        require_step_model(message)
        return message

    def start_threads(self) -> None:
        self.threads = [
            threading.Thread(target=self.receive_loop, name="vla-receive", daemon=True),
            threading.Thread(target=self.send_loop, name="vla-send", daemon=True),
        ]
        for thread in self.threads:
            thread.start()

    def receive_loop(self) -> None:
        assert self.ws is not None
        try:
            while True:
                data = as_bytes(self.ws.recv())
                self.route(decode(data))
        except websockets.exceptions.ConnectionClosed as error:
            self.finish(close_info(error))
        except (ValueError, ProtocolError) as error:
            self.finish(CloseInfo(None, f"the server sent a bad message: {error}", fatal=True))
        except OSError as error:
            self.finish(CloseInfo(None, f"receive failed: {error}"))
        except Exception as error:
            log.exception("the receive thread failed")
            self.finish(CloseInfo(None, f"receive failed: {type(error).__name__}: {error}", fatal=True))

    def send_loop(self) -> None:
        assert self.ws is not None
        while self.closed is None:
            try:
                data = self.outbound.get(timeout=POLL_S)
            except queue.Empty:
                continue
            try:
                self.ws.send(data)
            except websockets.exceptions.ConnectionClosed as error:
                self.finish(close_info(error))
            except OSError as error:
                self.finish(CloseInfo(None, f"send failed: {error}"))

    def route(self, message: Message) -> None:
        if isinstance(message, ActionsMessage):
            self.route_actions(message)
        elif isinstance(message, ObsAckMessage):
            return
        elif isinstance(message, SessionMessage):
            self.route_session_reply(message)
        else:
            self.replies.put(message)

    def route_session_reply(self, message: SessionMessage) -> None:
        with self.awaited_lock:
            sent_at = self.awaited.pop((message.type, message.session_id), None)
        if sent_at is None:
            raise ProtocolError(f"unexpected {message.type.value} for session {message.session_id}")
        if message.type is MessageType.SESSION_ENDED:
            self.ending_session_ids.discard(message.session_id)
        ms = round((time.monotonic() - sent_at) * 1000, 1)
        log.info("%s for session %s after %.1f ms", message.type.value, message.session_id, ms)

    def route_actions(self, message: ActionsMessage) -> None:
        if message.step_status is None:
            raise ProtocolError("actions carry no step status")
        if message.session_id in self.ending_session_ids:
            return
        if message.session_id != self.session_id:
            log.debug("dropped rows of session %s, the session in play is %s", message.session_id, self.session_id)
            return
        self.actions.put(message)

    def finish(self, info: CloseInfo) -> None:
        with self.close_lock:
            if self.closed is not None:
                return
            self.closed = info
        if self.ws is not None:
            self.ws.close()
        if not self.stopping.is_set():
            self.on_close(self, info)

    def close(self) -> None:
        self.settle_session_replies()
        self.stopping.set()
        self.finish(CloseInfo(1000, "closed by the client"))
        for thread in self.threads:
            if thread is not threading.current_thread():
                thread.join(THREAD_JOIN_S)

    def require_open(self) -> None:
        if self.closed is not None:
            raise ConnectionDropped(self.closed)

    def send(self, message: Message) -> None:
        self.require_open()
        try:
            self.outbound.put(encode(message), timeout=OUTBOUND_S)
        except queue.Full:
            raise TimeoutError(f"the send queue stayed full for {OUTBOUND_S:g} s") from None

    def expect(self, accepted: tuple[type[Reply], ...], what: str, timeout_s: float) -> Reply:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                message = self.replies.get(timeout=POLL_S)
            except queue.Empty:
                self.require_open()
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"no {what} within {timeout_s:g} s") from None
                continue
            if not isinstance(message, accepted):
                raise ProtocolError(f"expected {what}, got {type(message).__name__}")
            return message

    def set_view(self, display: Rect, wanted: Rect) -> Rect:
        self.send(ViewMessage(display, wanted))
        reply = self.expect((ViewSetMessage, ViewRefusedMessage), "view_set", SESSION_S)
        if isinstance(reply, ViewRefusedMessage):
            raise ViewRefusedError(reply.reason)
        return reply.capture

    def warm_up(self, jpeg: bytes) -> None:
        self.send(WarmupMessage(jpeg))
        reply = self.expect((SignalMessage,), "warmup_done", WARMUP_S)
        if reply.type is not MessageType.WARMUP_DONE:
            raise ProtocolError(f"expected warmup_done, got {reply.type.value}")

    def begin_session(self, session_id: str) -> None:
        self.require_session_replies()
        self.actions = queue.Queue()
        self.session_id = session_id
        self.await_reply(MessageType.SESSION_READY, session_id)
        self.send(SessionMessage(MessageType.SESSION_BEGIN, session_id))

    def end_session(self) -> None:
        if self.session_id is None:
            raise RuntimeError("no session is in play")
        session_id, self.session_id = self.session_id, None
        self.ending_session_ids.add(session_id)
        self.await_reply(MessageType.SESSION_ENDED, session_id)
        self.send(SessionMessage(MessageType.SESSION_END, session_id))
        self.require_session_replies()

    def await_reply(self, kind: MessageType, session_id: str) -> None:
        with self.awaited_lock:
            self.awaited[(kind, session_id)] = time.monotonic()

    def settle_session_replies(self) -> None:
        deadline = time.monotonic() + SESSION_S
        while self.closed is None and time.monotonic() < deadline:
            with self.awaited_lock:
                if not self.awaited:
                    return
            time.sleep(POLL_S)
        with self.awaited_lock:
            left = list(self.awaited)
        if self.closed is None and left:
            log.warning("closing with session replies that never came: %s", left)

    def require_session_replies(self) -> None:
        self.require_open()
        now = time.monotonic()
        with self.awaited_lock:
            late = [key for key, sent_at in self.awaited.items() if now - sent_at > SESSION_S]
        if late:
            kind, session_id = late[0]
            raise TimeoutError(f"no {kind.value} for session {session_id} within {SESSION_S:g} s")

    def send_instruction(self, text: str, frame_id: int) -> None:
        if self.session_id is None:
            raise RuntimeError("no session is in play")
        self.send(InstructionMessage(self.session_id, text, frame_id))

    def send_obs(
        self,
        jpeg: bytes,
        state: State,
        frame_id: int,
        t: float,
        *,
        request: bool,
    ) -> bool:
        self.require_open()
        if self.session_id is None:
            raise RuntimeError("no session is in play")
        data = encode(ObsMessage(self.session_id, jpeg, state, frame_id, t, request))
        try:
            self.outbound.put_nowait(data)
        except queue.Full:
            log.warning("frame %d was not sent, the send queue is full", frame_id)
            return False
        return True

    def send_keepalive(self) -> None:
        self.require_open()
        try:
            self.outbound.put_nowait(encode(SignalMessage(MessageType.KEEPALIVE)))
        except queue.Full:
            log.debug("keepalive skipped, the send queue is full")


def receive_handshake_frame(
    ws: websockets.sync.client.ClientConnection, cancelled: threading.Event, timeout_s: float
) -> bytes:
    deadline = time.monotonic() + timeout_s
    while True:
        if cancelled.is_set():
            raise Cancelled("the session closed during the handshake")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"no server_config within {timeout_s:g} s")
        try:
            return as_bytes(ws.recv(timeout=POLL_S))
        except TimeoutError:
            continue


def feature_names(features: frozenset) -> str:
    return ", ".join(sorted(feature.value for feature in features))


class EndpointUnavailable(Exception): ...


class Busy(Exception): ...


class Unreachable(Exception): ...


def open_once(
    url: str,
    key: str | None,
    on_close: Callable[[Connection, CloseInfo], None],
    cancelled: threading.Event,
    package_version: str,
    platform: Platform,
) -> Connection:
    connection = Connection(url, key, on_close)
    try:
        connection.open(cancelled, package_version, platform)
    except (websockets.exceptions.ConnectionClosed, websockets.exceptions.InvalidStatus) as error:
        raise refusal_of(error) from error
    except (OSError, websockets.exceptions.InvalidHandshake, TimeoutError) as error:
        raise Unreachable(str(error) or type(error).__name__) from error
    return connection


def refusal_of(
    error: websockets.exceptions.ConnectionClosed | websockets.exceptions.InvalidStatus,
) -> Busy | Unreachable | SessionLost:
    if isinstance(error, websockets.exceptions.InvalidStatus):
        status = error.response.status_code
        if status in HTTP_KEY_REFUSED:
            return SessionLost(f"the server refused the session key with HTTP {status}")
        return Unreachable(f"HTTP {status}")
    info = close_info(error)
    if info.code == CLOSE_POLICY:
        return Busy(info.reason)
    if info.reconnects:
        return Unreachable(info.shown())
    return SessionLost(info.reason or info.shown())


@dataclass
class Retries:
    plan: RetryPlan
    failures: int = 0
    wait_s: float = field(init=False)
    busy_since: float | None = None

    def __post_init__(self) -> None:
        self.wait_s = self.plan.first_wait_s

    def after_busy(self, reason: str) -> float:
        now = time.monotonic()
        self.busy_since = self.busy_since or now
        if now - self.busy_since >= self.plan.busy_limit_s:
            raise SessionLost(f"{reason}. It stayed busy for {self.plan.busy_limit_s:g} s")
        return self.plan.busy_wait_s

    def after_failure(self, reason: str) -> float:
        self.failures += 1
        if self.failures >= self.plan.attempts:
            raise SessionLost(f"cannot reach the server after {self.plan.attempts} attempts: {reason}")
        wait, self.wait_s = self.wait_s, min(self.wait_s * 2, self.plan.max_wait_s)
        return wait


def connect_with_retry(
    endpoint: Callable[[], tuple[str, str | None]],
    on_close: Callable[[Connection, CloseInfo], None],
    cancelled: threading.Event,
    package_version: str,
    platform: Platform,
    retries: Retries,
) -> Connection:
    while True:
        if cancelled.is_set():
            raise Cancelled("the session closed during the connect")
        try:
            url, key = endpoint()
            return open_once(url, key, on_close, cancelled, package_version, platform)
        except Busy as busy:
            wait = retries.after_busy(str(busy))
        except (Unreachable, EndpointUnavailable) as failure:
            wait = retries.after_failure(str(failure))
        log.info("connect retry in %gs", wait)
        if cancelled.wait(wait):
            raise Cancelled("the session closed during the connect")


Address = tuple[str, str | None]
News = Callable[[str], None]


class EndpointSource(Protocol):
    def open(self, cancelled: threading.Event, news: News) -> str | None: ...

    def endpoint(self) -> Address: ...

    def close(self) -> None: ...


class FixedEndpoint:
    def __init__(self, url: str, key: str | None) -> None:
        self.address = (url, key)

    def open(self, cancelled: threading.Event, news: News) -> str | None:
        return None

    def endpoint(self) -> Address:
        return self.address

    def close(self) -> None:
        return None


class HostedApiEndpoint:

    def __init__(self, api: HostedApi, model: str | None) -> None:
        self.api = api
        self.model = model
        self.lock = threading.Lock()
        self.session: SessionView | None = None
        self.key: str | None = None
        self.cancelled: threading.Event | None = None
        self.news: News | None = None

    def open(self, cancelled: threading.Event, news: News) -> str | None:
        opened = self.api.open_session(self.model)
        with self.lock:
            self.session, self.key = opened.view, opened.key
            self.cancelled, self.news = cancelled, news
        if cancelled.is_set():
            self.close()
            raise Cancelled("the session closed while the API opened it")
        return opened.view.model

    def endpoint(self) -> Address:
        with self.lock:
            session, key, cancelled, news = self.session, self.key, self.cancelled, self.news
        if session is None or key is None or cancelled is None or news is None:
            raise RuntimeError("the API session is not open")
        try:
            return self.await_worker(session, cancelled, news), key
        except ApiError as error:
            raise EndpointUnavailable(passing_api_error(error)) from error

    def await_worker(self, session: SessionView, cancelled: threading.Event, news: News) -> str:
        deadline = time.monotonic() + QUEUE_WAIT_S
        while True:
            if cancelled.is_set():
                raise Cancelled("the session closed while it waited for a worker")
            asked = time.monotonic()
            view = self.api.wait(session.id)
            if view.status is not SessionStatus.PENDING:
                return open_address(view)
            if asked >= deadline:
                raise SessionLost(f"no free worker came in {QUEUE_WAIT_S:g} s")
            news(queue_news(view))
            cancelled.wait(WAIT_FLOOR_S - (time.monotonic() - asked))

    def close(self) -> None:
        with self.lock:
            session = self.session
        if session is not None:
            self.api.close(session.id)
            with self.lock:
                self.session = None


def passing_api_error(error: ApiError) -> str:
    if isinstance(error, KeyRefused) or (error.status_code is not None and error.status_code < SERVER_ERROR):
        raise error
    return str(error)


def open_address(view: SessionView) -> str:
    if view.status in (SessionStatus.CLOSED, SessionStatus.FAILED):
        raise SessionLost(f"the session is {view.status.value}: {view.reason or 'no reason given'}")
    if not view.client_url:
        raise SessionLost(f"VLA session {view.id} is open without a worker address")
    return view.client_url


def queue_news(view: SessionView) -> str:
    if view.queue_position is None:
        return "waiting for a free worker"
    return f"waiting for a free worker, place {view.queue_position} in the queue"


ENDING_HOWS = {StepStatus.COMPLETE: PointerHow.COMPLETE, StepStatus.IMPOSSIBLE: PointerHow.IMPOSSIBLE}


class ActionFailed(RuntimeError): ...


class ActionDropped(Exception):

    def __init__(self, close: CloseInfo, *, input_sent: bool):
        super().__init__(close.shown())
        self.close = close
        self.input_sent = input_sent


@dataclass(frozen=True)
class PlayOutcome:

    end: PointerEnd | None
    error: Exception | None


@dataclass(frozen=True)
class Teardown:

    cause: PointerHow | Exception


def stop_of(stopped: threading.Event, deadline: float | None) -> PointerHow | None:
    if stopped.is_set():
        return PointerHow.STOPPED
    if deadline is not None and time.monotonic() >= deadline:
        return PointerHow.TIMED_OUT
    return None


class Play:
    def __init__(
        self,
        connection: Connection,
        config: ServerConfigMessage,
        desktop: Desktop,
        frames: FrameSource,
        rect: Rect,
        instruction: str,
        session_id: str,
        end_remote: Callable[[Connection], None],
        answer_timeout_s: float,
        end_rule: EndRule,
    ):
        self.connection = connection
        self.config = config
        self.desktop = desktop
        self.frames = frames
        self.instruction = instruction
        self.session_id = session_id
        self.capture_rect = rect
        self.end_remote = end_remote
        self.answer_timeout_s = answer_timeout_s
        self.end_rule = end_rule
        self.ending: PointerHow | None = None
        self.ending_frame: int | None = None
        self.player = StepPlayer(config, rect, desktop, end_rule)
        self.clock = LiveClock(config.control_hz)
        self.lock = threading.Lock()
        self.closing = False
        self.began = False
        self.done = threading.Event()
        self.outcome: PlayOutcome | None = None
        self.started_at = time.monotonic()
        self.last_answer_at = self.started_at
        self.restarts_seen = len(frames.restarts())

    @property
    def input_sent(self) -> bool:
        return self.player.input_sent

    @property
    def ended(self) -> bool:
        return self.done.is_set()

    def wait(self, timeout_s: float | None = None) -> PlayOutcome | None:
        return self.outcome if self.done.wait(timeout_s) else None

    def begin(self) -> None:
        try:
            self.connection.begin_session(self.session_id)
            self.began = True
            self.connection.send_instruction(self.instruction, 0)
            self.clock.reset()
            self.last_answer_at = time.monotonic()
        except ConnectionDropped as drop:
            raise self.fail_dropped(drop) from drop
        except BaseException as error:
            self.fail(error if isinstance(error, Exception) else ActionFailed("the play was interrupted"))
            raise

    def run(self, stopped: threading.Event, deadline: float | None = None) -> None:
        try:
            self.run_frames(stopped, deadline)
        except ConnectionDropped as drop:
            self.fail_dropped(drop)
        except Exception as error:  # noqa: BLE001
            self.fail(error)
        except BaseException:
            self.fail(ActionFailed("the play was interrupted"))
            raise
        self.done.wait()

    def run_frames(self, stopped: threading.Event, deadline: float | None) -> None:
        last = -1
        while not self.closing:
            how = stop_of(stopped, deadline)
            if how is not None:
                self.close(how)
                return
            frame = self.clock.frame_at()
            if frame > last:
                self.play_frame(frame)
                last = frame
            stopped.wait(self.clock.seconds_until(last + 1))

    def play_frame(self, frame: int) -> None:
        captured_at = self.clock.time_s()
        self.connection.require_open()
        self.take_steps(frame)
        self.player.tick(frame)
        self.capture(frame, captured_at)
        teardown = self.due_end(frame)
        if teardown is not None:
            self.end_with(teardown)

    def take_steps(self, frame: int) -> None:
        for message in drain(self.connection.actions):
            self.last_answer_at = time.monotonic()
            step = self.player.take_step(message, frame)
            self.note_ending(message, step)

    def note_ending(self, message: ActionsMessage, step: Step) -> None:
        if self.end_rule is not EndRule.STATUS or self.ending is not None:
            return
        how = ENDING_HOWS.get(message.step_status)
        if how is not None:
            self.ending = how
            self.ending_frame = step.end

    def capture(self, frame: int, captured_at: float) -> None:
        sample = self.player.observe(frame, self.desktop.position())
        jpeg = self.frames.newest(self.capture_rect)
        restarts = self.frames.restarts()
        if len(restarts) > self.restarts_seen:
            raise ActionFailed(restarts[-1].failure())
        sent = self.connection.send_obs(jpeg, sample.state, frame, captured_at, request=sample.request)
        if sample.request and not sent:
            self.player.request_dropped()

    def due_end(self, frame: int) -> Teardown | None:
        if self.player.released:
            return Teardown(PointerHow.RELEASED)
        if self.ending is not None and self.ending_frame is not None and frame + 1 >= self.ending_frame:
            return Teardown(self.ending)
        if time.monotonic() - self.last_answer_at >= self.answer_timeout_s:
            failure = f"the model gave no answer for {self.answer_timeout_s:g} s"
            log.warning("%s at frame %d", failure, frame)
            return Teardown(ActionFailed(failure))
        return None

    def end_with(self, teardown: Teardown) -> None:
        with self.lock:
            if self.closing:
                return
            self.closing = True
        self.tear_down(teardown)

    def close(self, how: PointerHow) -> None:
        self.end_with(Teardown(how))

    def fail(self, error: Exception) -> None:
        with self.lock:
            claimed = not self.closing
            self.closing = True
        if claimed:
            self.tear_down(Teardown(error))
        else:
            log.warning("the play failed while it ended: %s: %s", type(error).__name__, error)

    def fail_dropped(self, drop: ConnectionDropped) -> ActionDropped:
        dropped = ActionDropped(drop.close, input_sent=self.input_sent)
        self.fail(dropped)
        return dropped

    def tear_down(self, teardown: Teardown) -> None:
        cause = teardown.cause
        try:
            drain(self.connection.actions)
            self.desktop.release_all()
        except Exception as failed:
            cause = failed
            raise
        finally:
            try:
                if self.began:
                    self.end_remote(self.connection)
            except Exception as failed:
                cause = failed
                raise
            finally:
                self.finish(cause)

    def finish(self, cause: PointerHow | Exception) -> None:
        if isinstance(cause, PointerHow):
            self.outcome = PlayOutcome(self.pointer_end(cause), None)
        else:
            self.outcome = PlayOutcome(None, cause)
        self.done.set()

    def pointer_end(self, how: PointerHow) -> PointerEnd:
        seconds = round(time.monotonic() - self.started_at, 2)
        return PointerEnd(how, seconds)


def drain(items: queue.Queue) -> list:
    drained = []
    while True:
        try:
            drained.append(items.get_nowait())
        except queue.Empty:
            return drained


RETRY = RetryPlan()


@dataclass(frozen=True)
class Viewing:
    wanted: Rect
    capture: Rect


@dataclass
class Link:

    connection: Connection
    viewing: Viewing | None = None
    warmed: set[tuple[int, int]] = field(default_factory=set)


def require_inside(rect: Rect, display: Rect) -> Rect:
    inside = (
        rect.w > 0
        and rect.h > 0
        and rect.x >= display.x
        and rect.y >= display.y
        and rect.x + rect.w <= display.x + display.w
        and rect.y + rect.h <= display.y + display.h
    )
    if not inside:
        raise Refused(
            f"the view {rect.w}x{rect.h} at ({rect.x}, {rect.y}) is not inside the display {display.w}x{display.h} at ({display.x}, {display.y})"
        )
    return rect


class ThinSession:
    def __init__(
        self,
        endpoint: EndpointSource,
        desktop: Desktop,
        frames: FrameSource,
        platform: Platform,
        package_version: str,
    ):
        self.endpoint = endpoint
        self.desktop = desktop
        self.frames = frames
        self.platform = platform
        self.package_version = package_version
        self.play: Play | None = None
        self.play_lock = threading.Lock()
        self.lock = threading.RLock()
        self.cancelled = threading.Event()
        self.current = SessionState(Phase.CLOSED)
        self.opened = False
        self.display: Rect | None = None
        self.link: Link | None = None
        self.cleanup_errors: list[Exception] = []

    def open(self) -> None:
        with self.lock:
            if self.opened:
                raise RuntimeError("the session is already open")
            self.opened = True
            self.current = SessionState(Phase.OPENING)
        try:
            self.display = self.main_display()
            self.frames.start(self.display)
        except Exception as error:
            self.finish(Phase.FAILED, lost_text(error))
            raise
        for target, name in ((self.run_open, "vla-open"), (self.watch_stream, "vla-watch")):
            threading.Thread(target=target, name=name, daemon=True).start()

    def main_display(self) -> Rect:
        displays = self.desktop.display_rects()
        if not displays:
            raise RuntimeError("no display found")
        return displays[0]

    def state(self) -> SessionState:
        with self.lock:
            return self.current

    def advance(self, phase: Phase, detail: str | None = None, **changes: str | None) -> None:
        with self.lock:
            if self.current.phase not in ENDED_PHASES:
                self.current = replace(self.current, phase=phase, detail=detail, **changes)

    def finish(self, phase: Phase, detail: str | None) -> None:
        with self.lock:
            if self.current.phase not in ENDED_PHASES:
                self.current = replace(self.current, phase=phase, detail=detail)
            link, self.link = self.link, None
        self.cancelled.set()
        self.cleanup_errors = []
        for step in (self.frames.stop, self.desktop.release_all, partial(self.close_link, link), self.endpoint.close):
            try:
                step()
            except Exception as error:
                log.exception("closing the session failed")
                self.cleanup_errors.append(error)

    def close_link(self, link: Link | None) -> None:
        if link is not None:
            link.connection.close()

    def close(self) -> None:
        self.finish(Phase.CLOSED, None)
        if self.cleanup_errors:
            raise ExceptionGroup("closing the session", self.cleanup_errors)

    def watch_stream(self) -> None:
        while not self.cancelled.wait(WATCH_S):
            try:
                self.frames.check()
            except Exception as error:
                log.exception("the screen stream failed")
                self.finish(Phase.FAILED, lost_text(error))
                return
            self.check_session_replies()

    def check_session_replies(self) -> None:
        with self.lock:
            link = self.link
        if link is None:
            return
        try:
            link.connection.require_session_replies()
        except ConnectionDropped:
            return
        except TimeoutError as error:
            log.warning("a session reply did not come, so the connection is made again: %s", error)
            link.connection.close()
            self.on_close(link.connection, CloseInfo(None, f"a session reply did not come: {error}"))

    def run_open(self) -> None:
        try:
            model = self.endpoint.open(self.cancelled, self.news)
            self.advance(Phase.OPENING, model=model)
            self.establish()
        except Cancelled:
            log.info("the open was cancelled")
        except Exception as error:
            log.exception("the live session did not open")
            self.finish(Phase.FAILED, reason_of(error))

    def run_reconnect(self) -> None:
        try:
            self.establish()
        except Cancelled:
            log.info("the reconnect was cancelled")
        except Exception as error:
            log.exception("the live session did not reconnect")
            self.finish(Phase.FAILED, reason_of(error))

    def establish(self) -> None:
        retries = Retries(RETRY)
        while True:
            connection = connect_with_retry(
                self.endpoint.endpoint,
                self.on_close,
                self.cancelled,
                self.package_version,
                self.platform,
                retries,
            )
            try:
                link = Link(connection)
                self.fit_view(link, self.require_display())
                self.warm_windows(link)
            except ConnectionDropped as drop:
                connection.close()
                self.wait_after_drop(drop, retries)
                continue
            except ViewRefusedError as refused:
                connection.close()
                raise SessionLost(f"the server refused the view of the open: {refused}") from refused
            except BaseException:
                connection.close()
                raise
            self.install(link)
            return

    def wait_after_drop(self, drop: ConnectionDropped, retries: Retries) -> None:
        if not drop.close.reconnects:
            raise SessionLost(drop.close.reason or drop.close.shown()) from drop
        if self.cancelled.wait(retries.after_failure(drop.close.shown())):
            raise Cancelled("the session closed during the setup")

    def install(self, link: Link) -> None:
        config = served_config(link.connection)
        with self.lock:
            late = self.current.phase in ENDED_PHASES or self.cancelled.is_set()
            if not late:
                self.link = link
                model = self.current.model if config.model is None else config.model
                self.current = replace(self.current, phase=Phase.READY, detail=None, model=model)
        if late:
            link.connection.close()
            return
        dropped = link.connection.closed
        if dropped is not None:
            self.on_close(link.connection, dropped)

    def news(self, text: str) -> None:
        self.advance(self.current.phase, text)

    def on_close(self, connection: Connection, info: CloseInfo) -> None:
        with self.lock:
            if self.link is None or self.link.connection is not connection or self.current.phase in ENDED_PHASES:
                return
            self.link = None
            if info.reconnects:
                self.current = replace(self.current, phase=Phase.RECONNECTING, detail=info.shown())
        if info.reconnects:
            threading.Thread(target=self.run_reconnect, name="vla-reconnect", daemon=True).start()
        else:
            self.finish(Phase.FAILED, info.reason or info.shown())

    def require_display(self) -> Rect:
        if self.display is None:
            raise RuntimeError("the session has no display")
        return self.display

    def fit_view(self, link: Link, wanted: Rect) -> Rect:
        capture = link.connection.set_view(self.require_display(), wanted)
        size = (capture.w, capture.h)
        if size not in link.warmed:
            link.connection.warm_up(self.jpeg_of(capture))
            link.warmed.add(size)
        link.viewing = Viewing(wanted, capture)
        return capture

    def warm_windows(self, link: Link) -> None:
        opened = link.viewing
        if opened is None:
            raise RuntimeError("the link has no view of the open")
        rects = self.window_rects(opened.wanted)
        for rect in rects:
            try:
                self.fit_view(link, rect)
            except ViewRefusedError as refused:
                log.warning(
                    "the server refused the view of the window at %s, so it is not warmed up: %s", rect, refused
                )
        if rects:
            self.fit_view(link, opened.wanted)

    def window_rects(self, opened: Rect) -> list[Rect]:
        display = self.require_display()
        rects: list[Rect] = []
        for window in sizeable(list(self.desktop.list_windows())):
            try:
                rect = require_inside(window.rect, display)
            except Refused as refused:
                log.warning("the window %s is not warmed up: %s", window.id, refused)
                continue
            if rect != opened and rect not in rects:
                rects.append(rect)
        return rects

    def jpeg_of(self, rect: Rect) -> bytes:
        return self.frames.newest(rect)

    def require_ready(self, what: str) -> Link:
        with self.lock:
            state, link = self.current, self.link
        if state.phase is Phase.READY and link is not None:
            return link
        if state.phase in ENDED_PHASES:
            raise Refused(f"{what} refused, {state.shown()}")
        raise Refused(f"{what} refused, {state.shown()}: wait for 'session ready' first")

    def resolve_view(self, view: View | None) -> Rect:
        display = self.require_display()
        if view is None:
            return display
        if isinstance(view, Rect):
            return require_inside(view, display)
        for window in self.desktop.list_windows():
            if window.id == view:
                return require_inside(window.rect, display)
        listed = "; ".join(f"{window.id}: {window.label}" for window in self.desktop.list_windows())
        raise Refused(f"window {view} is not visible; visible windows: {listed}")

    def play_pointer(
        self,
        instruction: str,
        view: View | None,
        timeout_s: float,
        stopped: threading.Event,
        end_rule: EndRule = EndRule.RELEASE,
    ) -> PointerEnd:
        link = self.require_ready("the pointer action")
        if not instruction.strip():
            raise Refused("the instruction is empty")
        wanted = self.resolve_view(view)
        started = time.monotonic()
        replayed = False
        while True:
            try:
                end = self.play_once(link, wanted, instruction, started + timeout_s, stopped, end_rule)
                return replace(end, seconds=round(time.monotonic() - started, 2))
            except ActionDropped as dropped:
                self.require_replay(dropped, stopped, started + timeout_s, replayed=replayed)
                self.await_reconnected(link, stopped, started + timeout_s)
                replayed = True
                link = self.require_ready("the pointer action")

    def require_replay(
        self, dropped: ActionDropped, stopped: threading.Event, deadline: float, *, replayed: bool
    ) -> None:
        if not dropped.close.reconnects:
            raise ActionFailed(f"the session was lost: {dropped.close.reason or dropped.close.shown()}")
        if replayed:
            raise ActionFailed(f"the connection dropped again during the replay: {dropped.close.shown()}")
        if dropped.input_sent:
            raise ActionFailed(
                f"the connection dropped after the model sent input, so the action was not played again: {dropped.close.shown()}"
            )
        if stopped.is_set():
            raise ActionFailed(f"the connection dropped with a stop pending: {dropped.close.shown()}")
        if time.monotonic() >= deadline:
            raise ActionFailed(
                f"the connection dropped and no time is left to play the action again: {dropped.close.shown()}"
            )

    def await_reconnected(self, old: Link, stopped: threading.Event, deadline: float) -> None:
        while True:
            with self.lock:
                state, link = self.current, self.link
            if state.phase in ENDED_PHASES:
                raise ActionFailed(f"the session was lost: {state.shown()}")
            if state.phase is Phase.READY and link is not None and link is not old:
                return
            if time.monotonic() >= deadline:
                raise ActionFailed(f"the action's time ran out while the session reconnected: {state.shown()}")
            if stopped.wait(READY_POLL_S):
                raise ActionFailed("stopped while the session reconnected")

    def play_once(
        self,
        link: Link,
        wanted: Rect,
        instruction: str,
        deadline: float,
        stopped: threading.Event,
        end_rule: EndRule,
    ) -> PointerEnd:
        with self.play_lock:
            if self.play is not None and not self.play.ended:
                raise Refused("refused, another pointer action plays")
            capture = self.fit_pointer_view(link, wanted)
            play = self.new_play(link, capture, instruction, uuid.uuid4().hex, end_rule)
            self.play = play
            play.begin()
        play.run(stopped, deadline)
        outcome = final_outcome(play)
        if outcome.error is not None:
            raise outcome.error
        if outcome.end is None:
            raise RuntimeError("the pointer action ended without an end")
        return outcome.end

    def new_play(
        self,
        link: Link,
        capture: Rect,
        instruction: str,
        session_id: str,
        end_rule: EndRule,
    ) -> Play:
        return Play(
            link.connection,
            served_config(link.connection),
            self.desktop,
            self.frames,
            capture,
            instruction,
            session_id,
            end_remote=self.end_remote,
            answer_timeout_s=ANSWER_TIMEOUT_S,
            end_rule=end_rule,
        )

    def fit_pointer_view(self, link: Link, wanted: Rect) -> Rect:
        if link.viewing is not None and link.viewing.wanted == wanted:
            return link.viewing.capture
        try:
            return self.fit_view(link, wanted)
        except ViewRefusedError as refused:
            raise Refused(f"the server refused the view: {refused}") from refused
        except ConnectionDropped as drop:
            raise ActionDropped(drop.close, input_sent=False) from drop

    def end_remote(self, connection: Connection) -> None:
        try:
            connection.end_session()
        except ConnectionDropped as drop:
            log.warning("the connection dropped while the session ended: %s", drop)
        except (TimeoutError, ProtocolError) as error:
            log.warning("the session did not end cleanly, so the connection is made again: %s", error)
            connection.close()
            self.on_close(connection, CloseInfo(None, f"the session end failed: {error}"))

    def send_keys(self, keys: list[str]) -> None:
        self.require_ready("press_key")
        self.desktop.press_keys(keys)

    def type_text(self, text: str) -> None:
        self.require_ready("type")
        self.desktop.type_text(text)

    def scroll(self, x: float, y: float, notches: int) -> None:
        self.require_ready("scroll")
        self.desktop.apply(MouseCommand(ScreenPoint(round(x), round(y)), False, False, notches))

    def frame(self, view: View | None) -> bytes:
        phase = self.state().phase
        if phase not in LIVE_PHASES:
            raise Refused(f"no frame, {self.state().shown()}")
        return self.jpeg_of(self.resolve_view(view))

    def capture_restarts(self) -> tuple[CaptureRestart, ...]:
        return self.frames.restarts()

    def keepalive(self) -> None:
        with self.lock:
            link = self.link
        if link is None:
            return
        try:
            link.connection.send_keepalive()
        except ConnectionDropped:
            log.debug("keepalive skipped, the connection is down")


def served_config(connection: Connection) -> ServerConfigMessage:
    if connection.config is None:
        raise ProtocolError("the connection has no server_config yet")
    return connection.config


def final_outcome(play: Play) -> PlayOutcome:
    outcome = play.wait()
    if outcome is None:
        raise RuntimeError("the play ended without an outcome")
    return outcome


def lost_text(error: Exception) -> str:
    return str(error) if isinstance(error, CaptureLost) else f"screen capture lost: {error}"


def reason_of(error: Exception) -> str:
    if isinstance(error, CaptureLost):
        return str(error)
    text = str(error) or type(error).__name__
    return f"{KEY_REFUSED_PREFIX}: {text}" if isinstance(error, KeyRefused) else text
