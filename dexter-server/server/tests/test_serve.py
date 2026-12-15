import asyncio
import io
import socket
import threading
import time
from collections.abc import Sequence
from contextlib import contextmanager

import numpy as np
import pytest
import websockets
from PIL import Image
from websockets.datastructures import Headers
from websockets.sync.client import connect

from dexter_server.runner import Fire, FireResult
from dexter_server.server import SessionServer
from dexter_server.session import ConnectionState, JpegFrame, Observation, build_probe, decide_step_status, read_jpeg_hw
from tests.fake_runner import FakeRunner
from tests.support import CHECKPOINT, checkpoint, jpeg
from tests.thin_client import CONFIG, DISPLAY, MODEL, NATIVE, PLAY, STILL, Client
from vla_client.screen import MouseCommand, ScreenPoint, WindowInfo
from vla_client.session import FixedEndpoint, Phase, PointerHow, ThinSession
from vla_protocol import Platform, Rect
from vla_protocol import messages as thin

KEY = "secret-key-of-this-session"
HELLO = thin.encode(CONFIG)
VIEW = thin.encode(thin.ViewMessage(DISPLAY, NATIVE))


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Running:
    def __init__(self, runner: FakeRunner, key: str | None = KEY):
        self.runner, self.key, self.port, self.opened = runner, key, free_port(), threading.Event()
        self.thread = threading.Thread(target=lambda: asyncio.run(self.serve()))
        self.thread.start()
        assert self.opened.wait(10)

    async def serve(self):
        self.loop = asyncio.get_running_loop()
        self.server = SessionServer(self.runner, self.key)
        await self.server.run("127.0.0.1", self.port, self.opened.set)

    def stop(self):
        if self.thread.is_alive():
            self.loop.call_soon_threadsafe(self.server.stop)
        self.thread.join(10)
        assert not self.thread.is_alive()

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/ws"


@contextmanager
def open_client(url: str):
    with connect(url, compression=None, additional_headers=bearer(), max_size=None) as ws:
        yield Client(ws)


def bearer(key: str = KEY) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def close_code(url: str, *messages: bytes | str, headers: dict[str, str] | None = None) -> tuple[int, str]:
    with connect(url, compression=None, additional_headers=bearer() if headers is None else headers) as ws:
        for message in messages:
            ws.send(message)
        with pytest.raises(websockets.ConnectionClosed) as caught:
            read_until_closed(ws)
    return caught.value.rcvd.code, caught.value.rcvd.reason


def read_until_closed(ws) -> None:
    while True:
        ws.recv(timeout=10)


def closed_with(client: Client) -> tuple[int, str]:
    with pytest.raises(websockets.ConnectionClosed) as caught:
        read_until_closed(client.ws)
    return caught.value.rcvd.code, caught.value.rcvd.reason


def wait_until(check, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(0.02)
    raise AssertionError("not reached")


def receive_actions(client: Client) -> thin.ActionsMessage:
    while not isinstance(message := client.receive(), thin.ActionsMessage):
        assert isinstance(message, thin.ObsAckMessage), message
    return message


def send_frames(client: Client, capture: thin.Rect, count: int, pause_s: float = 1 / 30) -> None:
    for frame_id in range(count):
        client.send(thin.ObsMessage("s1", jpeg(frame_id, (capture.h, capture.w)), STILL, frame_id, frame_id / 30, True))
        time.sleep(pause_s)


def start_instruction(client: Client, text: str = "Click Save") -> thin.Rect:
    capture = client.ready()
    client.send(thin.InstructionMessage("s1", text, 0))
    return capture


def test_two_sessions_play_live_on_one_connection(runner, running):
    with open_client(running.url) as client:
        capture = start_instruction(client)
        for _ in range(2):
            actions = client.play(capture)
            assert (4, 5) == (len(actions.rows), len(actions.rows[0]))
            client.send(thin.SessionMessage(thin.MessageType.SESSION_END, "s1"))
            while not isinstance(client.receive(), thin.SessionMessage):
                pass
            client.begin("s1")
            client.send(thin.InstructionMessage("s1", "Click Save", 0))
    assert "Device: pc. Screen: 960x512. Task: Click Save" == runner.fires[-1].task
    assert all(len(fire.jpegs) == 2 and len(fire.states) == 60 for fire in runner.fires)






def test_a_refused_size_closes_with_the_reason(runner, running):
    runner.failure = "capture size 960x512 is not warm"
    code, reason = close_code(running.url, HELLO, VIEW, thin.encode(thin.WarmupMessage(jpeg(hw=(512, 960)))))
    assert code == 1011
    assert "not warm" in reason


@pytest.mark.parametrize(
    "message",
    [
        b"\x00",
        "a text frame",
        thin.encode(thin.ObsMessage("other", jpeg(hw=(512, 960)), STILL, 0, 0.0, True)),
        thin.encode(thin.ObsMessage("s1", jpeg(hw=(512, 960)), STILL, 0, 0.0, True))[:-1],
        thin.encode(thin.SessionMessage(thin.MessageType.SESSION_BEGIN, "again")),
        thin.encode(CONFIG),
    ],
    ids=["not a map", "text", "other session", "truncated", "second begin", "second config"],
)
def test_a_broken_protocol_is_refused(running, message):
    with open_client(running.url) as client:
        client.ready()
        client.send(thin.InstructionMessage("s1", "Click Save", 0))
        client.ws.send(message)
        assert 4400 == closed_with(client)[0]






def test_the_end_of_a_session_drops_the_answer_in_flight(runner, running):
    with open_client(running.url) as client:
        capture = start_instruction(client)
        runner.delay_s = 0.3
        send_frames(client, capture, 1)
        wait_until(lambda: len(runner.fires) == 2)
        client.send(thin.SessionMessage(thin.MessageType.SESSION_END, "s1"))
        received = []
        while not isinstance(message := client.receive(), thin.SessionMessage):
            received.append(type(message))
    assert [thin.ObsAckMessage] == received




@pytest.mark.parametrize("break_it", ["error", "shape"])
def test_a_failed_call_closes_the_connection_and_keeps_the_session(runner, running, break_it):
    with open_client(running.url) as client:
        capture = start_instruction(client)
        if break_it == "error":
            runner.failure = "out of memory"
        if break_it == "shape":
            runner.chunk_size = 3
        send_frames(client, capture, 1)
        code, reason = closed_with(client)
    assert code == 1011
    assert "model call failed" in reason


def test_a_stop_closes_the_client_with_4410(runner):
    server = Running(runner)
    with connect(server.url, compression=None, additional_headers=bearer()) as ws:
        ws.send(HELLO)
        ws.recv(timeout=5)
        server.loop.call_soon_threadsafe(server.server.stop)
        with pytest.raises(websockets.ConnectionClosed) as caught:
            read_until_closed(ws)
    server.thread.join(5)
    assert caught.value.rcvd.code == 4410






@pytest.fixture
def keyless(runner):
    server = Running(runner, key=None)
    yield server
    server.stop()


def greets(url: str, headers: dict[str, str] | Headers) -> bool:
    with connect(url, compression=None, additional_headers=headers) as ws:
        ws.send(HELLO)
        return isinstance(thin.decode(ws.recv(timeout=5)), thin.ServerConfigMessage)


def test_without_a_key_any_client_gets_in(keyless):
    assert greets(keyless.url, {})
    assert greets(keyless.url, bearer("anything"))






def test_with_a_key_the_right_bearer_gets_in(running):
    assert greets(running.url, bearer())


@pytest.mark.parametrize(
    "headers",
    [
        {},
        bearer("other"),
        bearer(KEY[:-1]),
        bearer(KEY + "x"),
        {"Authorization": "Bearer "},
        {"Authorization": KEY},
        {"Authorization": f"Basic {KEY}"},
        {"Authorization": f"bearer {KEY}"},
    ],
    ids=["missing", "wrong", "prefix", "extended", "empty", "no scheme", "other scheme", "lower scheme"],
)
def test_with_a_key_a_missing_or_wrong_bearer_closes_with_4401(running, headers):
    assert close_code(running.url, headers=headers)[0] == 4401










def test_a_second_client_while_one_is_live_is_closed_with_1008_and_the_first_plays_on(running):
    with open_client(running.url) as first:
        capture = start_instruction(first)
        assert close_code(running.url)[0] == 1008
        assert first.play(capture).rows




def test_the_place_is_free_again_when_the_first_client_leaves(running):
    with connect(running.url, compression=None, additional_headers=bearer()) as first:
        first.send(HELLO)
        first.recv(timeout=5)
    assert greets(running.url, bearer())




TWO_FRAME = checkpoint(n_history_cursor_states=8, input_frame_stride_ms=100)
UP = [0.5, 0.5, 0.0, 0.0, 0.0]
LEFT_DOWN = [0.5, 0.5, 1.0, 0.0, 0.0]


def test_a_probe_is_one_full_window_of_the_frame():
    frame = JpegFrame.read(jpeg(3))
    fire = build_probe(checkpoint(), "Click", frame)
    assert fire.jpegs == [frame.jpeg, frame.jpeg]
    assert len(fire.states) == len(fire.times) == 60


def test_bytes_that_are_no_jpeg_are_refused():
    with pytest.raises(ValueError, match="no JPEG"):
        read_jpeg_hw(b"no jpeg")


@pytest.mark.parametrize("case", ["no-session", "other-observation", "other-instruction", "no-image", "stale"])
def test_a_bad_call_is_refused(case):
    if case == "no-session":
        state = ConnectionState(checkpoint(), "Click")
        assert state.take_call() is None
        state.begin("s")
        assert state.take_call() is None
        with pytest.raises(ValueError, match="still active"):
            state.begin("t")
        with pytest.raises(ValueError, match="not the active session"):
            state.end("t")
        return
    if case == "other-observation":
        state = ConnectionState(checkpoint(), "Click")
        state.begin("s")
        with pytest.raises(ValueError, match="not the active session"):
            state.observe(Observation("t", JpegFrame.read(jpeg()), [0.0] * 5, 0, 0.0, True))
        return
    if case == "other-instruction":
        state = ConnectionState(checkpoint(), "Click")
        state.begin("s")
        with pytest.raises(ValueError, match="not the active session"):
            state.switch_task("t", "Open", 3)
        return
    if case == "no-image":
        state = ConnectionState(TWO_FRAME, "Click")
        state.begin("s")
        with pytest.raises(ValueError, match="has no image"):
            state.observe(Observation("s", None, [0.5, 0.5, 0.0, 0.0, 0.0], 0, 0.0, True))
        return
    state = ConnectionState(TWO_FRAME, "Click")
    frame = JpegFrame.read(jpeg())
    state.begin("s")
    state.observe(Observation("s", frame, [0.5, 0.5, 0.0, 0.0, 0.0], 3, 0.1, True))
    with pytest.raises(ValueError, match="not after the newest one 3"):
        state.observe(Observation("s", frame, [0.5, 0.5, 0.0, 0.0, 0.0], 3, 0.1, True))


def kept_rows(states: list[list[float]]) -> list[int]:
    connection = ConnectionState(TWO_FRAME, "Drag the card")
    connection.begin("s")
    for frame_id, row in enumerate(states):
        connection.observe(Observation("s", JpegFrame.read(jpeg(frame_id)), row, frame_id, frame_id / 30, False))
    return list(connection.history.frame_ids)


def test_a_still_hold_keeps_only_its_newest_row():
    moved = [0.6, 0.5, 1.0, 0.0, 0.0]
    assert kept_rows([UP, UP, *[LEFT_DOWN] * 6, moved]) == [0, 1, 7, 8]





@pytest.fixture
def client(running):
    with connect(running.url, compression=None, additional_headers=bearer(), max_size=None) as ws:
        yield Client(ws)


def test_the_handshake_gives_what_the_client_plays_with(client):
    client.send(CONFIG)
    expected = thin.ServerConfigMessage(
        30, thin.ImageSchedule(4, 1, 1, image_on_every_capture=True), PLAY, thin.CombineRule(thin.CombineRuleName.PLAY_STEPS, {}), model=MODEL
    )
    assert expected == client.receive()


def test_a_view_the_client_never_saw_is_fitted_by_the_server(client):
    client.send(CONFIG)
    client.receive()
    assert thin.ViewSetMessage(thin.Rect(100, 50, 960, 512)) == client.view(thin.Rect(100, 50, 960, 512))
    assert thin.ViewSetMessage(thin.Rect(100, 106, 1024, 655)) == client.view(thin.Rect(100, 50, 1024, 768))
    assert thin.ViewSetMessage(thin.Rect(0, 0, 880, 529)) == client.view(thin.Rect(0, 0, 100, 100))


def test_a_refused_view_keeps_the_connection(client):
    client.send(CONFIG)
    client.receive()
    small = thin.Rect(0, 0, 100, 100)
    refused = client.view(small, display=small)
    assert thin.ViewRefusedMessage is type(refused)
    assert thin.ViewSetMessage(NATIVE) == client.view(NATIVE)






@pytest.mark.parametrize("case", ["warmup-early", "begin-early", "wrong-size", "begin-without-warmup"])
def test_a_handshake_out_of_order_is_refused(client, case):
    client.send(CONFIG)
    client.receive()
    if case == "wrong-size":
        client.view(NATIVE)
        client.send(thin.WarmupMessage(jpeg(hw=(64, 96))))
        code, reason = closed_with(client)
        assert (code, "960x512" in reason) == (4400, True)
        return
    if case == "begin-without-warmup":
        client.view(NATIVE)
        client.send(thin.SessionMessage(thin.MessageType.SESSION_BEGIN, "s1"))
        code, reason = closed_with(client)
        assert (code, "warmup" in reason) == (4400, True)
        return
    early = thin.WarmupMessage(jpeg(hw=(512, 960))) if case == "warmup-early" else thin.SessionMessage(thin.MessageType.SESSION_BEGIN, "s1")
    client.send(early)
    assert closed_with(client)[0] == 4400




def test_the_model_gets_the_prompt_of_the_instruction_and_the_capture_size(client, runner):
    capture = client.ready()
    client.send(thin.InstructionMessage("s1", "Click Save", 0))
    client.play(capture)
    assert "Device: pc. Screen: 960x512. Task: Click Save" == runner.fires[-1].task




def test_actions_carry_five_columns_and_the_offset_from_the_frame_they_read(client):
    capture = client.ready()
    client.send(thin.InstructionMessage("s1", "Click Save", 0))
    actions = client.play(capture)
    assert (4, {5}, 2) == (len(actions.rows), {len(row) for row in actions.rows}, actions.first_frame_id - actions.read_frame_id)





@pytest.mark.parametrize(
    ("task_status", "expected"),
    [
        ((0.11, 0.89, 0.0), thin.StepStatus.NONE),
        ((0.1, 0.9, 0.0), thin.StepStatus.COMPLETE),
        ((0.11, 0.0, 0.89), thin.StepStatus.NONE),
        ((0.1, 0.0, 0.9), thin.StepStatus.IMPOSSIBLE),
        ((0.0, 0.92, 0.95), thin.StepStatus.IMPOSSIBLE),
        ((0.0, 0.95, 0.92), thin.StepStatus.COMPLETE),
        ((0.0, 0.93, 0.93), thin.StepStatus.COMPLETE),
    ],
)
def test_the_step_status_is_the_crossed_threshold(task_status, expected):
    assert expected == decide_step_status(task_status)





READY_S = 30.0


class StillDesktop:

    def __init__(self) -> None:
        self.point = ScreenPoint(DISPLAY.w // 2, DISPLAY.h // 2)

    def display_rects(self) -> tuple[Rect, ...]:
        return (DISPLAY,)

    def list_windows(self) -> tuple[WindowInfo, ...]:
        return ()

    def position(self) -> ScreenPoint:
        return self.point

    def apply(self, command: MouseCommand) -> None:
        self.point = command.position

    def release_all(self) -> None:
        pass

    def type_text(self, text: str) -> None:
        pass

    def press_keys(self, keys: Sequence[str]) -> None:
        pass


class MovingFrames:

    def __init__(self) -> None:
        self.started = time.monotonic()

    def start(self, display: Rect) -> None:
        self.started = time.monotonic()

    def newest(self, rect: Rect) -> bytes:
        image = Image.new("RGB", (rect.w, rect.h))
        offset = int((time.monotonic() - self.started) * 30) % max(1, rect.w - 40)
        image.paste((255, 255, 255), (offset, 0, offset + 40, 40))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=50)
        return buffer.getvalue()

    def check(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def restarts(self) -> tuple:
        return ()


def wait_ready(session: ThinSession) -> None:
    deadline = time.monotonic() + READY_S
    while (state := session.state()).phase is not Phase.READY:
        assert state.phase not in (Phase.CLOSED, Phase.FAILED), state.shown()
        assert time.monotonic() < deadline, state.shown()
        time.sleep(0.05)


def test_the_real_client_plays_a_pointer_action_to_its_timeout(runner, running):
    session = ThinSession(FixedEndpoint(running.url, KEY), StillDesktop(), MovingFrames(), Platform.LINUX, "test")
    try:
        session.open()
        wait_ready(session)
        end = session.play_pointer("Click Save", None, 0.05, threading.Event())
    finally:
        session.close()
    assert PointerHow.TIMED_OUT is end.how
    assert runner.fires[-1].task.startswith("Device: pc. Screen: ")
    assert runner.fires[-1].task.endswith(". Task: Click Save")





STEP_MODEL = CHECKPOINT
INSTRUCTION = "Drag the card"
INFERENCE_S = 0.12
ONE_WAY_S = 0.075
FRAME_S = 1 / STEP_MODEL.control_hz


class MovingStepRunner(FakeRunner):
    async def fire(self, fire: Fire) -> FireResult:
        self.fires.append(fire)
        await asyncio.sleep(self.delay_s)
        call = len(self.fires)
        actions = np.zeros((self.chunk_size, self.checkpoint.action_dim), dtype=np.float32)
        actions[:, 0] = (call % 100) / 100
        actions[:, 1] = np.linspace(0.2, 0.8, self.chunk_size)
        return FireResult(actions, (0.5, 0.5), (1.0, 0.0, 0.0))


class DelayedLink:
    def __init__(self, target_port: int, one_way_s: float):
        self.target_port, self.one_way_s, self.port = (
            target_port,
            one_way_s,
            free_port(),
        )
        self.opened = threading.Event()
        self.thread = threading.Thread(target=lambda: asyncio.run(self.serve()), daemon=True)
        self.thread.start()
        assert self.opened.wait(10)

    async def serve(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.stopped = asyncio.Event()
        server = await asyncio.start_server(self.relay, "127.0.0.1", self.port)
        self.opened.set()
        async with server:
            await self.stopped.wait()

    async def relay(self, client_reader, client_writer) -> None:
        server_reader, server_writer = await asyncio.open_connection("127.0.0.1", self.target_port)
        await asyncio.gather(
            self.pump(client_reader, server_writer),
            self.pump(server_reader, client_writer),
        )

    async def pump(self, reader, writer) -> None:
        while data := await reader.read(65536):
            self.loop.call_later(self.one_way_s, writer.write, data)
        self.loop.call_later(self.one_way_s, writer.close)

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.stopped.set)
        self.thread.join(10)

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/ws"


def session_fires(runner: FakeRunner) -> list[Fire]:
    return [fire for fire in runner.fires if fire.task.endswith(f"Task: {INSTRUCTION}")]


@pytest.fixture(scope="module")
def played() -> tuple[MovingStepRunner, object]:
    runner = MovingStepRunner(checkpoint=STEP_MODEL)
    runner.delay_s = INFERENCE_S
    running = Running(runner)
    link = DelayedLink(running.port, ONE_WAY_S)
    session = ThinSession(
        FixedEndpoint(link.url, KEY),
        StillDesktop(),
        MovingFrames(),
        Platform.MACOS,
        "test",
    )
    try:
        session.open()
        wait_ready(session)
        end = session.play_pointer(INSTRUCTION, None, 0.2, threading.Event())
    finally:
        session.close()
        link.stop()
        running.stop()
    return runner, end


def test_the_play_runs_to_its_timeout(played):
    _, end = played
    assert PointerHow.TIMED_OUT is end.how
