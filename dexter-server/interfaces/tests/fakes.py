import socket
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field

import httpx
import numpy as np
import websockets.exceptions
from websockets.sync.server import Server, ServerConnection, serve

from vla_client.screen import (
    CaptureRestart,
    MouseCommand,
    PixelFrameSource,
    ScreenPoint,
    ScreenStream,
    StreamFrame,
    WindowInfo,
)
from vla_client.session import EndRule, HostedApi, HostedApiEndpoint, Phase, Play, PointerEnd, RetryPlan, ThinSession
from vla_protocol import (
    ActionsMessage,
    CombineRule,
    CombineRuleName,
    ConfigMessage,
    ImageSchedule,
    InstructionMessage,
    Message,
    MessageType,
    ObsAckMessage,
    ObsMessage,
    Platform,
    PlayNumbers,
    Rect,
    ServerConfigMessage,
    SessionMessage,
    SignalMessage,
    StepStatus,
    ViewMessage,
    ViewSetMessage,
    WarmupMessage,
    decode,
    encode,
)

PLAY = PlayNumbers(button_threshold=0.5, cursor_deadzone=0.001, scroll_threshold=0.05, scroll_gain=1.0)
SCHEDULE = ImageSchedule(request_stride=4, images_per_request=1, image_stride=1, image_on_every_capture=True)
RECT = Rect(100, 50, 1000, 600)
DISPLAY = Rect(0, 0, 1512, 982)
KEY = "session-key"
API_URL = "http://api.test"
HZ = 30
FAST = RetryPlan(attempts=3, first_wait_s=0.01, max_wait_s=0.04, busy_wait_s=0.01, busy_limit_s=0.2)


def server_config(
    schedule: ImageSchedule = SCHEDULE,
    play: PlayNumbers = PLAY,
    combine: CombineRuleName = CombineRuleName.PLAY_STEPS,
) -> ServerConfigMessage:
    return ServerConfigMessage(30, schedule, play, CombineRule(combine, {}))


def rows_message(
    first_frame: int, rows: list[list[float]], read_frame: int | None = None, status: StepStatus = StepStatus.NONE
) -> ActionsMessage:
    read = first_frame - 2 if read_frame is None else read_frame
    return ActionsMessage("a1", tuple(tuple(row) for row in rows), first_frame, read, 1.0, status)


def wait_until(condition: Callable[[], bool], timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


@dataclass
class FakeMouse:
    start: ScreenPoint = field(default_factory=lambda: ScreenPoint(500, 300))
    applied: list[MouseCommand] = field(default_factory=list)
    point: ScreenPoint | None = None

    def position(self) -> ScreenPoint:
        return self.point or self.start

    def apply(self, command: MouseCommand) -> None:
        self.applied.append(command)
        self.point = command.position


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class FakeStream(ScreenStream):
    def __init__(self) -> None:
        self.display: Rect | None = None
        self.stopped = False
        self.started = False
        self.start_error: Exception | None = None
        self.error: Exception | None = None
        self.number = 0
        self.restart_notes: list[CaptureRestart] = []

    def start(self, display: Rect) -> None:
        if self.start_error is not None:
            raise self.start_error
        self.display, self.started, self.stopped = display, True, False

    def latest(self) -> StreamFrame:
        if self.error is not None:
            raise self.error
        if self.display is None or self.stopped:
            raise RuntimeError("screen stream is not started")
        self.number += 1
        pixels = np.full((self.display.h, self.display.w, 4), 90, dtype=np.uint8)
        return StreamFrame(pixels, time.monotonic(), self.number, self.display)

    def stop(self) -> None:
        self.stopped = True

    def restarts(self) -> tuple[CaptureRestart, ...]:
        return tuple(self.restart_notes)


class FakeDesktop:
    def __init__(self, windows: tuple[WindowInfo, ...] = ()) -> None:
        self.windows = windows
        self.mouse = FakeMouse()
        self.released = 0
        self.keys: list[list[str]] = []
        self.typed: list[str] = []

    def display_rects(self) -> tuple[Rect, ...]:
        return (DISPLAY,)

    def list_windows(self) -> tuple[WindowInfo, ...]:
        return self.windows

    def position(self) -> ScreenPoint:
        return self.mouse.position()

    def apply(self, command: MouseCommand) -> None:
        self.mouse.apply(command)

    def release_all(self) -> None:
        self.released += 1

    def type_text(self, text: str) -> None:
        self.typed.append(text)

    def press_keys(self, keys) -> None:
        self.keys.append(list(keys))


class FakeApiServer:
    def __init__(self, answers: list[dict] | None = None, model: str = "dexter") -> None:
        self.model = model
        self.answers = answers or []
        self.calls: list[tuple[str, str, bytes]] = []
        self.waits = 0
        self.open_error: tuple[int, str] | None = None

    def session(self, status: str = "pending", **fields) -> dict:
        return {
            "id": "s1",
            "status": status,
            "model": self.model,
            "client_url": None,
            "queue_position": None,
            "error": None,
            "closing_reason": None,
            **fields,
        }

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append((request.method, request.url.path, request.content))
        path = request.url.path
        if path == "/api/vla/sessions" and request.method == "POST":
            if self.open_error is not None:
                return httpx.Response(self.open_error[0], json={"detail": self.open_error[1]})
            return httpx.Response(201, json={**self.session(queue_position=5), "key": KEY})
        if path.endswith("/wait"):
            self.waits += 1
            return httpx.Response(200, json=self.answers[min(self.waits - 1, len(self.answers) - 1)])
        if path.endswith("/close"):
            return httpx.Response(200, json=self.session("closed", closing_reason="request"))
        return httpx.Response(200, json=self.answers[-1])

    def api(self) -> HostedApi:
        return HostedApi(API_URL, "org-key", httpx.MockTransport(self.handler))

    def closed(self) -> bool:
        return any(path.endswith("/close") for _, path, _ in self.calls)


@dataclass
class ServerConn:
    ws: ServerConnection
    received: list[Message] = field(default_factory=list)
    obs_seen: int = 0

    def send(self, message: Message) -> None:
        self.ws.send(encode(message))

    def drop(self) -> None:
        self.ws.socket.shutdown(socket.SHUT_RDWR)

    def kinds(self) -> list[str]:
        return [type(m).__name__ if not isinstance(m, SessionMessage | SignalMessage) else m.type.value for m in self.received]


class FakeSessionServer:
    def __init__(
        self,
        config: ServerConfigMessage | None = None,
        on_message: Callable[[ServerConn, Message], None] | None = None,
        handshake_closes: list[tuple[int, str]] | None = None,
        warms_up: bool = True,
    ) -> None:
        self.config = config or server_config()
        self.on_message = on_message
        self.handshake_closes = list(handshake_closes or [])
        self.warms_up = warms_up
        self.connections: list[ServerConn] = []
        self.headers: list[str | None] = []
        self.server: Server | None = None

    def __enter__(self) -> "FakeSessionServer":
        self.server = serve(self.handle, "127.0.0.1", 0, compression=None)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        assert self.server is not None
        self.server.shutdown()

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.server.socket.getsockname()[1]}/ws"

    def handle(self, ws: ServerConnection) -> None:
        conn = ServerConn(ws)
        self.headers.append(ws.request.headers.get("Authorization"))
        self.connections.append(conn)
        if self.handshake_closes:
            code, reason = self.handshake_closes.pop(0)
            ws.close(code, reason)
            return
        try:
            self.serve_connection(conn)
        except websockets.exceptions.ConnectionClosed:
            return

    def serve_connection(self, conn: ServerConn) -> None:
        first = decode(conn.ws.recv())
        assert isinstance(first, ConfigMessage)
        conn.received.append(first)
        conn.send(self.config)
        for data in conn.ws:
            message = decode(data)
            conn.received.append(message)
            self.answer(conn, message)
            if self.on_message is not None:
                self.on_message(conn, message)

    def answer(self, conn: ServerConn, message: Message) -> None:
        if isinstance(message, ViewMessage):
            conn.send(ViewSetMessage(message.wanted))
        elif isinstance(message, WarmupMessage) and self.warms_up:
            conn.send(SignalMessage(MessageType.WARMUP_DONE))
        elif isinstance(message, SessionMessage) and message.type is MessageType.SESSION_BEGIN:
            conn.send(SessionMessage(MessageType.SESSION_READY, message.session_id))
        elif isinstance(message, SessionMessage) and message.type is MessageType.SESSION_END:
            conn.send(SessionMessage(MessageType.SESSION_ENDED, message.session_id))
        elif isinstance(message, ObsMessage):
            conn.obs_seen += 1
            conn.send(ObsAckMessage(message.session_id, message.frame_id))


def ready_api(url: str, server: FakeApiServer | None = None) -> FakeApiServer:
    api = server or FakeApiServer()
    api.answers = [api.session("open", client_url=url)]
    return api


def release_after_first_image(rows_before: int = 2, status: StepStatus | None = StepStatus.NONE):
    def on_message(conn: ServerConn, message: Message) -> None:
        if not isinstance(message, ObsMessage) or message.jpeg is None or conn.obs_seen != 1:
            return
        rows = [[0.5, 0.5, 0.0, 0.0, 0.0]] * rows_before + [[0.5, 0.5, 1.0, 0.0, 0.0]] * 2 + [[0.5, 0.5, 0.0, 0.0, 0.0]] * 4
        conn.send(ActionsMessage(message.session_id, tuple(tuple(r) for r in rows), message.frame_id + 2, message.frame_id, 5.0, status))

    return on_message


class Rig:
    def __init__(self, server: FakeSessionServer, session: ThinSession, desktop: FakeDesktop):
        self.server = server
        self.session = session
        self.desktop = desktop
        self.now = 0.0
        self.play: Play
        self.thread: threading.Thread | None = None
        self.stopped = threading.Event()
        self.end: PointerEnd | None = None
        self.error: Exception | None = None

    @property
    def conn(self) -> ServerConn:
        return self.server.connections[-1]

    def start(self, instruction: str = "click the button", timeout_s: float = 60.0, end_rule: EndRule = EndRule.RELEASE) -> Play:
        previous = self.session.play
        self.thread = threading.Thread(target=self.play_pointer, args=(instruction, timeout_s, end_rule), daemon=True)
        self.thread.start()
        assert wait_until(lambda: self.session.play is not previous and self.session.play.began)
        self.play = self.session.play
        self.play.clock.timer = lambda: self.now
        self.play.clock.start = 0.0
        return self.play

    def play_pointer(self, instruction: str, timeout_s: float, end_rule: EndRule) -> None:
        try:
            self.end = self.session.play_pointer(instruction, None, timeout_s, self.stopped, end_rule)
        except Exception as error:  # noqa: BLE001
            self.error = error

    def finished(self):
        assert self.thread is not None
        self.thread.join(5)
        assert not self.thread.is_alive()
        return self.error if self.error is not None else self.end

    def frame(self, frame: int) -> None:
        self.now = (frame + 0.5) / HZ
        self.play.play_frame(frame)

    def frames(self, *frames: int) -> None:
        for frame in frames:
            self.frame(frame)

    def arrive(self, rows, read: int, **fields) -> None:
        before = self.play.connection.actions.qsize()
        self.conn.send(self.message(rows, read, **fields))
        assert wait_until(lambda: self.play.connection.actions.qsize() > before)

    def message(self, rows, read: int, first: int | None = None, status: StepStatus = StepStatus.NONE, inference_ms: float = 5.0):
        return ActionsMessage(
            self.play.session_id,
            tuple(tuple(float(v) for v in row) for row in rows),
            read + 2 if first is None else first,
            read,
            inference_ms,
            status,
        )

    def instructions(self) -> list[InstructionMessage]:
        self.settle()
        return [message for message in self.conn.received if isinstance(message, InstructionMessage)]

    def settle(self) -> None:
        count = len(self.keepalives())
        self.play.connection.send(SignalMessage(MessageType.KEEPALIVE))
        assert wait_until(lambda: len(self.keepalives()) > count)

    def keepalives(self) -> list[SignalMessage]:
        return [message for message in self.conn.received if isinstance(message, SignalMessage)]


@contextmanager
def open_rig(monkeypatch, config: ServerConfigMessage | None = None, on_message=None, parked: bool = True):
    if parked:
        monkeypatch.setattr(Play, "run", lambda self, stopped, deadline=None: self.done.wait())
    with FakeSessionServer(config=config or server_config(), on_message=on_message) as server:
        desktop = FakeDesktop()
        session = ThinSession(
            HostedApiEndpoint(ready_api(server.url).api(), None),
            desktop,
            PixelFrameSource(FakeStream()),
            Platform.MACOS,
            "0.1.0",
        )
        session.open()
        assert wait_until(lambda: session.state().phase is Phase.READY), session.state().shown()
        try:
            yield Rig(server, session, desktop)
        finally:
            session.close()
