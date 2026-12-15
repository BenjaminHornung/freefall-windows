import queue
import threading
import time
from dataclasses import replace

import httpx
import pytest

from interfaces.tests.fakes import (
    KEY,
    RECT,
    FakeApiServer,
    FakeDesktop,
    FakeMouse,
    FakeSessionServer,
    FakeStream,
    ready_api,
    rows_message,
    server_config,
    wait_until,
)
from vla_client import session as connection
from vla_client.screen import CaptureLost, CaptureRestart, ScreenPoint
from vla_client.session import (
    ActionFailed,
    ApiError,
    CloseInfo,
    EndRule,
    KeyRefused,
    ModelInfo,
    Phase,
    Play,
    PointerHow,
    Refused,
    SessionStatus,
    StepPlayer,
)
from vla_protocol import (
    ActionsMessage,
    CombineRule,
    CombineRuleName,
    ImageSchedule,
    ObsMessage,
    StepStatus,
)

PRESS_RELEASE_HOLD = [(0.2, 0.2, 1.0, 0, 0), (0.9, 0.9, 0.0, 0, 0), (0.9, 0.9, 0, 0, 0)]
SESSION = {
    "id": "s1",
    "status": "pending",
    "model": "dexter",
    "client_url": None,
    "queue_position": 2,
    "error": None,
    "closing_reason": None,
}


def ready(session):
    session.open()
    assert wait_until(lambda: session.state().phase is Phase.READY), session.state().shown()
    return session


@pytest.mark.parametrize(
    ("code", "reconnects"),
    [
        (None, True),
        (1011, True),
        (1012, True),
        (1008, True),
        (4410, False),
        (4401, False),
        (4400, False),
        (1000, False),
    ],
)
def test_which_closes_are_reconnected(code, reconnects):
    assert reconnects is CloseInfo(code, "why").reconnects
    assert not CloseInfo(None, "bad message", fatal=True).reconnects


def _models(api):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer the-key"
        assert request.url.path == "/api/vla/models"
        body = {"items": [{"name": "dexter", "default": True, "sessions_at_once": 2}], "total": 1}
        return httpx.Response(200, json=body)

    assert api(handler).models() == [ModelInfo("dexter", True, 2)]


def _open(api, model, body):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        return httpx.Response(201, json={**SESSION, "key": "k1"})

    opened = api(handler).open_session(model)
    assert seen == [body]
    assert (opened.view.id, opened.view.status, opened.key) == ("s1", SessionStatus.PENDING, "k1")


def _bad_answer(api):
    with pytest.raises(ApiError, match="without a key"):
        api(lambda request: httpx.Response(201, json=SESSION)).open_session(None)
    detail = api(lambda request: httpx.Response(422, json={"detail": "no model is served; served: dexter"}))
    with pytest.raises(ApiError, match="served: dexter") as caught:
        detail.open_session("other")
    assert caught.value.status_code == 422
    for code in (401, 403):
        refused = api(lambda request, code=code: httpx.Response(code, json={"detail": "bad key"}))
        with pytest.raises(KeyRefused, match="bad key"):
            refused.models()


def _down(api):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ApiError, match="cannot reach the API"):
        api(handler).models()


def _wait(api):
    def opened(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/vla/sessions/s1/wait"
        return httpx.Response(200, json={**SESSION, "status": "open", "client_url": "ws://pod/ws", "queue_position": None})

    view = api(opened).wait("s1")
    assert (view.status, view.client_url) == (SessionStatus.OPEN, "ws://pod/ws")
    paths = []

    def quiet(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path.endswith("/wait"):
            raise httpx.ReadTimeout("no answer", request=request)
        return httpx.Response(200, json={**SESSION, "queue_position": 3})

    assert api(quiet).wait("s1").queue_position == 3
    assert paths == ["/api/vla/sessions/s1/wait", "/api/vla/sessions/s1"]
    closed = api(lambda request: httpx.Response(200, json={**SESSION, "status": "closed", "closing_reason": "idle"}))
    view = closed.wait("s1")
    assert (view.status, view.reason) == (SessionStatus.CLOSED, "idle")


def _unknown_status(api):
    hosted = api(lambda request: httpx.Response(200, json={**SESSION, "status": "paused"}))
    with pytest.raises(ApiError, match="unknown session view"):
        hosted.wait("s1")


def _close(api):
    api(lambda request: httpx.Response(404, json={"detail": "Session not found"})).close("s1")
    with pytest.raises(ApiError, match="boom"):
        api(lambda request: httpx.Response(500, json={"detail": "boom"})).close("s1")


@pytest.mark.parametrize(
    "check",
    [_models, lambda api: _open(api, None, b"{}"), lambda api: _open(api, "dexter", b'{"model":"dexter"}'), _bad_answer, _down, _wait, _unknown_status, _close],
    ids=["models", "open", "open-named", "bad-answer", "down", "wait", "unknown-status", "close"],
)
def test_the_hosted_api(api, check):
    check(api)


def test_the_session_opens_through_the_queue_and_names_the_model(session_on):
    with FakeSessionServer() as server:
        hosted = FakeApiServer()
        hosted.answers = [
            hosted.session(queue_position=2),
            hosted.session(queue_position=1),
            hosted.session("open", client_url=server.url),
        ]
        session = session_on(hosted)
        news = []
        send_news = session.news
        session.news = lambda text: (news.append(text), send_news(text))
        ready(session)
        assert "waiting for a free worker, place 2 in the queue" in news
        assert "waiting for a free worker, place 1 in the queue" in news
        final = session.state()
        assert (final.phase, final.model, final.detail) == (Phase.READY, "dexter", None)
        conn = server.connections[0]
        assert conn.kinds() == ["ConfigMessage", "ViewMessage", "WarmupMessage"]
        assert server.headers[0] == f"Bearer {KEY}"
        assert (conn.received[0].package_version, conn.received[0].platform.value) == ("0.1.0", "macos")
    with FakeSessionServer() as server:
        hosted = ready_api(server.url)
        ready(session_on(hosted, model="dexter-2026"))
        post = next(content for method, path, content in hosted.calls if method == "POST" and path == "/api/vla/sessions")
        assert post == b'{"model":"dexter-2026"}'


def test_actions_before_ready_are_refused_and_keys_play_after(session_on):
    hosted = FakeApiServer()
    hosted.answers = [hosted.session(queue_position=1)]
    session = session_on(hosted)
    session.open()
    with pytest.raises(Refused, match="wait for 'session ready'"):
        session.play_pointer("click", None, 5.0, threading.Event())
    with pytest.raises(Refused):
        session.send_keys(["a"])
    with FakeSessionServer() as server:
        desktop = FakeDesktop()
        opened = ready(session_on(ready_api(server.url), desktop))
        opened.send_keys(["cmd", "a"])
        opened.type_text("hello")
        opened.scroll(10.4, 20.6, -3)
        assert (desktop.keys, desktop.typed) == ([["cmd", "a"]], ["hello"])
        command = desktop.mouse.applied[-1]
        assert (command.position.x, command.position.y, command.scroll_ticks) == (10, 21, -3)


def test_a_drop_is_reconnected_and_the_api_is_asked_again(session_on):
    with FakeSessionServer() as server:
        hosted = ready_api(server.url)
        session = ready(session_on(hosted))
        server.connections[0].ws.close(1012, "moving")
        assert wait_until(lambda: len(server.connections) == 2 and session.state().phase is Phase.READY)
        assert hosted.waits == 2
        assert server.connections[1].kinds() == ["ConfigMessage", "ViewMessage", "WarmupMessage"]


def test_a_terminal_close_is_not_reconnected(session_on):
    with FakeSessionServer() as server:
        hosted = ready_api(server.url)
        stream, desktop = FakeStream(), FakeDesktop()
        session = ready(session_on(hosted, desktop, stream))
        server.connections[0].ws.close(4410, "the idle time ran out")
        assert wait_until(lambda: session.state().phase is Phase.FAILED)
        assert session.state().detail == "the idle time ran out"
        assert wait_until(lambda: stream.stopped and hosted.closed())
        time.sleep(0.2)
        assert len(server.connections) == 1
        with pytest.raises(Refused, match="session failed"):
            session.play_pointer("click", None, 5.0, threading.Event())


@pytest.mark.parametrize(
    ("code", "text"),
    [(4401, "the session key is wrong"), (4400, "this protocol version is not served: update the client")],
)
def test_a_refused_key_or_version_is_not_retried(session_on, code, text):
    with FakeSessionServer(handshake_closes=[(code, text)]) as server:
        session = session_on(ready_api(server.url))
        session.open()
        assert wait_until(lambda: session.state().phase is Phase.FAILED)
        assert session.state().detail == text
        assert len(server.connections) == 1


def test_a_drop_after_a_press_fails(session_on):
    def press_then_drop(conn, message) -> None:
        if isinstance(message, ObsMessage) and message.jpeg is not None and conn.obs_seen == 1:
            rows = tuple((0.5, 0.5, 1.0, 0.0, 0.0) for _ in range(30))
            conn.send(ActionsMessage(message.session_id, rows, message.frame_id + 2, message.frame_id, 1.0, StepStatus.NONE))
        elif isinstance(message, ObsMessage) and conn.obs_seen == 6:
            conn.ws.close(1012, "moving")

    with FakeSessionServer(on_message=press_then_drop) as server:
        desktop = FakeDesktop()
        session = ready(session_on(ready_api(server.url), desktop))
        with pytest.raises(ActionFailed, match="after the model sent input"):
            session.play_pointer("click", None, 20.0, threading.Event())
        assert desktop.released >= 1


def test_close_and_a_failed_open_free_the_capture_and_the_api(session_on):
    with FakeSessionServer() as server:
        hosted = ready_api(server.url)
        stream, desktop = FakeStream(), FakeDesktop()
        session = ready(session_on(hosted, desktop, stream))
        session.close()
        assert (session.state().phase, stream.stopped, hosted.closed()) == (Phase.CLOSED, True, True)
        assert desktop.released >= 1
    hosted = FakeApiServer()
    hosted.answers = [hosted.session("failed", error="no worker could take it")]
    stream = FakeStream()
    session = session_on(hosted, stream=stream)
    session.open()
    assert wait_until(lambda: session.state().phase is Phase.FAILED)
    assert "no worker could take it" in session.state().detail
    assert wait_until(lambda: stream.stopped and hosted.closed())
    refused = FakeApiServer()
    refused.open_error = (401, "Invalid token")
    stream = FakeStream()
    session = session_on(refused, stream=stream)
    session.open()
    assert wait_until(lambda: session.state().detail == "the API refused the key: Invalid token")
    stream = FakeStream()
    stream.start_error = CaptureLost("screen capture lost: Screen Recording is off")
    unstarted = session_on(FakeApiServer(), stream=stream)
    with pytest.raises(CaptureLost, match="Screen Recording is off"):
        unstarted.open()
    assert unstarted.state().detail == "screen capture lost: Screen Recording is off"


@pytest.mark.parametrize(
    ("error", "detail"),
    [
        (RuntimeError("SCStream stopped"), "screen capture lost: SCStream stopped"),
        (CaptureLost("screen capture lost: 5 capture children failed"), "screen capture lost: 5 capture children failed"),
    ],
)
def test_a_dead_stream_ends_the_session_with_one_text(session_on, monkeypatch, error, detail):
    monkeypatch.setattr(connection, "WATCH_S", 0.02)
    with FakeSessionServer() as server:
        hosted = ready_api(server.url)
        stream = FakeStream()
        session = ready(session_on(hosted, stream=stream))
        stream.error = error
        assert wait_until(lambda: session.state().phase is Phase.FAILED)
        assert session.state().detail == detail
        assert wait_until(lambda: stream.stopped and hosted.closed())


def test_a_capture_restart_fails_the_playing_pointer_action_and_the_session_stays_ready(session_on):
    stream = FakeStream()

    def press_then_restart(conn, message) -> None:
        if isinstance(message, ObsMessage) and message.jpeg is not None and conn.obs_seen == 1:
            rows = tuple((0.5, 0.5, 1.0, 0.0, 0.0) for _ in range(30))
            conn.send(ActionsMessage(message.session_id, rows, message.frame_id + 2, message.frame_id, 1.0, StepStatus.NONE))
        elif isinstance(message, ObsMessage) and conn.obs_seen == 4:
            stream.restart_notes.append(CaptureRestart("macOS ended the stream", 0.4, ended_by_system=True))

    with FakeSessionServer(on_message=press_then_restart) as server:
        desktop = FakeDesktop()
        session = ready(session_on(ready_api(server.url), desktop, stream))
        started = time.monotonic()
        with pytest.raises(ActionFailed, match="^screen capture restarted after macOS ended it$"):
            session.play_pointer("click", None, 20.0, threading.Event())
        assert time.monotonic() - started < 5
        assert desktop.released >= 1
        assert session.state().phase is Phase.READY
        assert session.capture_restarts() == tuple(stream.restart_notes)


@pytest.mark.parametrize(
    "config",
    [
        replace(server_config(), combine=CombineRule(CombineRuleName.PLAY_TO_END, {})),
        replace(server_config(), image_schedule=ImageSchedule(4, 1, 1)),
    ],
)
def test_a_server_config_that_is_not_a_step_model_fails_the_session(session_on, config):
    with FakeSessionServer(config=config) as server:
        session = session_on(ready_api(server.url))
        session.open()
        assert wait_until(lambda: session.state().phase is Phase.FAILED)
        assert "this client plays" in session.state().detail


def test_the_warmup_deadline_fails_the_open(session_on, monkeypatch):
    monkeypatch.setattr(connection, "WARMUP_S", 0.2)
    with FakeSessionServer(warms_up=False) as server:
        session = session_on(ready_api(server.url))
        session.open()
        assert wait_until(lambda: session.state().phase is Phase.FAILED)
        assert "no warmup_done within 0.2 s" in session.state().detail


def test_a_play_sends_the_instruction_at_frame_zero(rig):
    with rig() as play:
        started = play.start()
        assert not started.ended
        assert [(message.text, message.frame_id) for message in play.instructions()] == [("click the button", 0)]


@pytest.mark.parametrize(
    ("rule", "status", "last_open", "how"),
    [
        (EndRule.STATUS, StepStatus.COMPLETE, 1, PointerHow.COMPLETE),
        (EndRule.STATUS, StepStatus.IMPOSSIBLE, 1, PointerHow.IMPOSSIBLE),
        (EndRule.STATUS, StepStatus.NONE, 2, None),
        (EndRule.RELEASE, StepStatus.COMPLETE, 0, PointerHow.RELEASED),
    ],
)
def test_the_end_rule_decides_when_the_play_stops(rig, rule, status, last_open, how):
    with rig() as play:
        started = play.start(end_rule=rule)
        play.arrive(PRESS_RELEASE_HOLD, read=-2, status=status)
        play.frames(*range(last_open + 1))
        assert not started.ended
        if how is None:
            started.close(PointerHow.STOPPED)
            return
        play.frame(last_open + 1)
        assert play.finished().how is how


def test_a_capture_that_raises_ends_the_play_and_releases_the_inputs(rig, monkeypatch):
    with rig(parked=False) as play:
        released = play.desktop.released
        monkeypatch.setattr(Play, "capture", lambda *args: (_ for _ in ()).throw(RuntimeError("capture failed")))
        with pytest.raises(RuntimeError, match="capture failed"):
            play.session.play_pointer("click", None, 10.0, threading.Event())
        assert play.desktop.released > released


def _row(x: float, left: float = 0, right: float = 0, scroll: float = 0, y: float = 0.5) -> list[float]:
    return [x, y, left, right, scroll]


def _play(mouse: FakeMouse, rows: list[list[float]]):
    player = StepPlayer(server_config(), RECT, mouse)
    player.take_step(rows_message(2, rows), 2)
    for frame in range(player.steps[-1].start, player.steps[-1].end):
        player.tick(frame)
    return player


def _deadzone():
    mouse = FakeMouse()
    player = _play(mouse, [_row(0.1), _row(0.2)])
    for frame in range(player.last_ticked_frame + 1, 9):
        player.tick(frame)
    held = [command.position.x for command in mouse.applied]
    mouse = FakeMouse()
    _play(mouse, [_row(0.5), _row(0.5005), _row(0.502)])
    assert held == [200, 300]
    assert [command.position.x for command in mouse.applied] == [600, 600, 602]


def _held_button():
    mouse = FakeMouse()
    rows = [_row(0.1, 1.0, y=0.1), _row(0.3, 1.0, y=0.3), _row(0.5, 0.0), _row(0.9, right=1.0, y=0.9)]
    _play(mouse, rows)
    assert [command.left_down for command in mouse.applied] == [True, True, False, False]
    assert [command.right_down for command in mouse.applied] == [False, False, False, True]
    assert mouse.applied[0].position == ScreenPoint(200, 110)
    assert mouse.applied[3].position == ScreenPoint(1000, 590)


def _scroll():
    mouse = FakeMouse()
    _play(mouse, [_row(0.5, scroll=1.0), _row(0.5, scroll=1.0), _row(0.5, scroll=-1.0), _row(0.6, y=0.6)])
    assert sum(command.scroll_ticks for command in mouse.applied) == 1
    assert mouse.applied[-1].scroll_ticks == 0


@pytest.mark.parametrize("check", [_deadzone, _held_button, _scroll], ids=["deadzone", "held", "scroll"])
def test_rows_become_pointer_commands(check):
    check()


def _requested(player: StepPlayer, frames) -> list[int]:
    return [frame for frame in frames if player.observe(frame, ScreenPoint(500, 300)).request]


@pytest.mark.parametrize(
    ("stride", "before", "message_first", "read", "rows", "taken_at", "after", "expected"),
    [
        (4, 30, None, None, None, None, None, [0]),
        (4, 9, 2, 0, [_row(0.1)] * 4, 9, 20, [11]),
        (4, 1, 2, 0, [_row(0.1)] * 4, 1, 8, [4]),
        (4, 9, 2, 0, [_row(0.1, left=1), _row(0.1), _row(0.1, left=1), _row(0.1)], 9, 20, [13]),
        (2, 5, 7, 5, [_row(0.1)] * 4, 5, 12, [7]),
    ],
)
def test_the_next_request_waits_out_the_step_and_the_stride(stride, before, message_first, read, rows, taken_at, after, expected):
    schedule = ImageSchedule(stride, 1, 1, image_on_every_capture=True)
    player = StepPlayer(server_config(schedule), RECT, FakeMouse())
    assert _requested(player, range(before)) == [0]
    if rows is None:
        return
    player.take_step(rows_message(message_first, rows, read_frame=read), taken_at)
    assert _requested(player, range(taken_at, after)) == expected


def test_a_dropped_request_is_asked_again_on_the_next_frame():
    player = StepPlayer(server_config(ImageSchedule(4, 1, 1, image_on_every_capture=True)), RECT, FakeMouse())
    assert _requested(player, [0]) == [0]
    player.request_dropped()
    assert _requested(player, [1, 2]) == [1]


def test_a_request_frame_the_full_send_queue_drops_is_asked_again(rig, monkeypatch):
    with rig() as play:
        started = play.start()
        outbound = started.connection.outbound
        put = outbound.put_nowait
        dropped = []

        def full_once(data):
            if not dropped:
                dropped.append(data)
                raise queue.Full
            put(data)

        monkeypatch.setattr(outbound, "put_nowait", full_once)
        play.frames(0, 1)
        play.settle()
        sent = [message for message in play.conn.received if isinstance(message, ObsMessage)]
        assert [(message.frame_id, message.request) for message in sent] == [(1, True)]
