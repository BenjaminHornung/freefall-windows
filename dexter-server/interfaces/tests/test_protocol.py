import http.server
import socket
import threading
from dataclasses import replace

import msgpack
import pytest
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import ServerConnection, serve

from vla_client.session import ProbeOutcome, probe_server
from vla_protocol import (
    PROTOCOL_VERSION,
    SERVED_VERSIONS,
    ActionsMessage,
    CombineRule,
    CombineRuleName,
    ConfigMessage,
    Feature,
    ImageSchedule,
    InstructionMessage,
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
    ViewRefusedMessage,
    ViewSetMessage,
    WarmupMessage,
    decode,
    encode,
)
from vla_protocol.messages import (
    CLOSE_KEY_REFUSED,
    CLOSE_POLICY,
    CLOSE_REFUSED,
    DECODERS,
    MESSAGE_TYPES,
    SESSION_TYPES,
    SIGNAL_TYPES,
)

SERVER_CONFIG = ServerConfigMessage(
    control_hz=30,
    image_schedule=ImageSchedule(
        request_stride=4, images_per_request=1, image_stride=1
    ),
    play=PlayNumbers(
        button_threshold=0.5,
        cursor_deadzone=0.001,
        scroll_threshold=0.05,
        scroll_gain=1.0,
    ),
    combine=CombineRule(CombineRuleName.PLAY_TO_END, {}),
)
ALL_FEATURES = frozenset(Feature)
ACTIONS_WITHOUT_STATUS = ActionsMessage(
    "s-1", ((0.3, 0.5, 0.0, 0.0, 0.0),), 5, 3, 41.5, None
)
OBS = ObsMessage("s-1", None, (0.25, 0.5, 0.0, 0.0, -0.2), 4, 0.133, False)
MAC = ConfigMessage("0.1.0", Platform.MACOS)

MESSAGES = [
    MAC,
    ConfigMessage("0.1.0", Platform.LINUX),
    ConfigMessage("0.4.0", Platform.MACOS, features=ALL_FEATURES),
    ConfigMessage("0.4.0", Platform.LINUX, features=frozenset({Feature.STEP_MODE})),
    SERVER_CONFIG,
    replace(SERVER_CONFIG, image_schedule=ImageSchedule(4, 1, 1, True)),
    replace(SERVER_CONFIG, model="dexter-2026-dec-09"),
    replace(SERVER_CONFIG, allowed_features=ALL_FEATURES),
    replace(SERVER_CONFIG, combine=CombineRule(CombineRuleName.PLAY_STEPS, {})),
    replace(SERVER_CONFIG, combine=CombineRule(CombineRuleName.REPLACE, {})),
    ViewMessage(Rect(0, 0, 1512, 982), Rect(10, 20, 800, 600)),
    ViewSetMessage(Rect(10, 20, 1024, 768)),
    ViewRefusedMessage("no served size fits a 300x200 display"),
    WarmupMessage(b"\xff\xd8jpeg"),
    SignalMessage(MessageType.WARMUP_DONE),
    SignalMessage(MessageType.KEEPALIVE),
    SessionMessage(MessageType.SESSION_BEGIN, "s-1"),
    SessionMessage(MessageType.SESSION_READY, "s-1"),
    SessionMessage(MessageType.SESSION_END, "s-1"),
    SessionMessage(MessageType.SESSION_ENDED, "s-1"),
    InstructionMessage("s-1", "Click the red button", 12),
    ObsMessage("s-1", b"\xff\xd8jpeg", (0.25, 0.5, 1.0, 0.0, 0.0), 3, 0.1, True),
    OBS,
    ObsAckMessage("s-1", 3),
    ActionsMessage(
        "s-1",
        ((0.3, 0.5, 0.0, 0.0, 0.0), (0.31, 0.5, 1.0, 0.0, 0.0)),
        5,
        3,
        41.5,
        StepStatus.NONE,
    ),
    ActionsMessage(
        "s-1", ((0.3, 0.5, 0.0, 0.0, 0.0),), 5, 3, 41.5, StepStatus.COMPLETE
    ),
    ActionsMessage(
        "s-1", ((0.3, 0.5, 0.0, 0.0, 0.0),), 5, 3, 41.5, StepStatus.IMPOSSIBLE
    ),
    ACTIONS_WITHOUT_STATUS,
]


def _at(raw, path):
    node = raw
    for key in path:
        node = node[key]
    return node


def _parent(raw, path):
    return _at(raw, path[:-1])


def _edit(message, drop=(), set_=()):
    raw = msgpack.unpackb(encode(message))
    for path in drop:
        del _parent(raw, path)[path[-1]]
    for path, value in set_:
        _parent(raw, path)[path[-1]] = value
    return msgpack.packb(raw)


def _bad_play(value):
    raw = SERVER_CONFIG.to_map() | {"type": "server_config"}
    raw["play"] = raw["play"] | {"button_threshold": value}
    return msgpack.packb(raw), "button_threshold"


def _old(version):
    blob = _edit(MAC, set_=((("protocol_version",), version),))
    return blob, f"protocol version {version}"


REFUSED = [
    (
        msgpack.packb({"type": "config", "protocol_version": 16, "task": "x"}),
        "protocol version 16",
    ),
    *(_old(version) for version in (100, 101, 102, 103, 104, 105)),
    (
        msgpack.packb(
            {
                "type": "obs",
                "session_id": "s",
                "frame": None,
                "state": [0.1, 0.2, 1.0],
                "frame_id": 1,
                "t": 0.0,
                "request": False,
            }
        ),
        "state must have 5 values",
    ),
    (
        encode(
            ActionsMessage(
                "s", ((0.0, 0.0, 0.0, 0.0, 0.0),), 3, 3, 1.0, StepStatus.NONE
            )
        ),
        "not after read_frame_id",
    ),
    *(_bad_play(value) for value in (float("nan"), True, "0.5")),
    (msgpack.packb({"type": "bogus"}), "unknown message type"),
    (encode(InstructionMessage("s", "  ", 0)), "blank"),
    (_edit(ACTIONS_WITHOUT_STATUS, set_=((("step_status",), "done"),)), "step_status"),
    (_edit(ConfigMessage("0.4.0", Platform.MACOS), drop=(("features",),)), "features"),
    (_edit(SERVER_CONFIG, drop=(("allowed_features",),)), "features"),
    (
        _edit(
            ConfigMessage("0.4.0", Platform.MACOS),
            set_=((("features",), ["time_travel"]),),
        ),
        "time_travel",
    ),
    (
        _edit(
            ConfigMessage("0.4.0", Platform.MACOS),
            set_=((("features",), ["step_mode", "step_mode"]),),
        ),
        "twice",
    ),
    (
        _edit(SERVER_CONFIG, drop=(("image_schedule", "image_on_every_capture"),)),
        "image_on_every_capture",
    ),
    (
        _edit(SERVER_CONFIG, set_=((("image_schedule", "image_on_every_capture"), 1),)),
        "image_on_every_capture",
    ),
    (_edit(OBS, drop=(("request",),)), "request"),
    (_edit(OBS, set_=((("request",), 1),)), "request"),
]


@pytest.mark.parametrize(
    "message", MESSAGES, ids=lambda message: type(message).__name__
)
def test_every_message_survives_a_round_trip(message):
    assert message == decode(encode(message))


def test_only_version_106_is_served():
    assert (106,) == SERVED_VERSIONS
    assert PROTOCOL_VERSION == 106
    assert PROTOCOL_VERSION == msgpack.unpackb(encode(MAC))["protocol_version"]
    other = msgpack.packb({"type": "config", "protocol_version": 16, "task": "x"})
    assert 16 == msgpack.unpackb(other)["protocol_version"]


@pytest.mark.parametrize(("blob", "match"), REFUSED)
def test_a_bad_message_is_refused(blob, match):
    with pytest.raises(ValueError, match=match):
        decode(blob)


def test_optional_keys_are_omitted_until_they_are_set():
    server = msgpack.unpackb(encode(SERVER_CONFIG))
    assert "guidance" not in server
    assert "model" not in server
    assert decode(msgpack.packb(server)).model is None
    bare = msgpack.unpackb(encode(ACTIONS_WITHOUT_STATUS))
    named = replace(ACTIONS_WITHOUT_STATUS, step_status=StepStatus.COMPLETE)
    wire = msgpack.unpackb(encode(named))
    assert "step_status" not in bare
    assert "complete" == wire["step_status"]
    assert set(wire) - {"step_status"} == set(bare)
    assert decode(encode(ACTIONS_WITHOUT_STATUS)).step_status is None


def test_every_message_type_has_one_class_and_one_decoder():
    assert (
        set(MESSAGE_TYPES.values()) == set(MessageType) - SESSION_TYPES - SIGNAL_TYPES
    )
    assert set(DECODERS) == set(MESSAGE_TYPES.values())
    assert all(DECODERS[kind] == cls.from_map for cls, kind in MESSAGE_TYPES.items())


ASKED = ConfigMessage("0.4.0", Platform.MACOS, features=frozenset(Feature))


def test_features_are_written_sorted_and_empty_when_none_are_asked():
    bare = msgpack.unpackb(encode(ConfigMessage("0.4.0", Platform.MACOS)))
    assert PROTOCOL_VERSION == bare["protocol_version"]
    assert [] == bare["features"]
    assert ["debug_data", "play_settings", "step_mode"] == msgpack.unpackb(encode(ASKED))["features"]


class StandInServer:
    def __init__(self, key: str | None = None, busy: bool = False) -> None:
        self.key = key
        self.busy = busy
        self.server = serve(self.handle, "127.0.0.1", 0, compression=None)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "StandInServer":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.thread.join()

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.server.socket.getsockname()[1]}/ws"

    def handle(self, ws: ServerConnection) -> None:
        if (
            self.key is not None
            and ws.request.headers.get("Authorization") != f"Bearer {self.key}"
        ):
            ws.close(CLOSE_KEY_REFUSED, "wrong or missing key")
            return
        if self.busy:
            ws.close(CLOSE_POLICY, "another client is connected to this server")
            return
        try:
            first = ws.recv()
        except ConnectionClosed:
            return
        if msgpack.unpackb(first).get("protocol_version") not in SERVED_VERSIONS:
            ws.close(CLOSE_REFUSED, "This server serves vla-protocol versions 106.")


def test_a_server_without_a_key_is_found():
    with StandInServer() as server:
        result = probe_server(server.url, None)
    assert (result.outcome, result.found) == (ProbeOutcome.FOUND, True)


def test_a_server_with_a_key_refuses_a_probe_without_one_and_is_found_with_it():
    with StandInServer(key="secret") as server:
        without = probe_server(server.url, None)
        wrong = probe_server(server.url, "other")
        right = probe_server(server.url, "secret")
    assert (without.outcome, without.found) == (ProbeOutcome.KEY_REFUSED, False)
    assert wrong.outcome is ProbeOutcome.KEY_REFUSED
    assert right.outcome is ProbeOutcome.FOUND


def test_a_busy_server_is_found_and_says_why():
    with StandInServer(busy=True) as server:
        result = probe_server(server.url, None)
    assert (result.outcome, result.found) == (ProbeOutcome.BUSY, True)
    assert "another client" in result.detail


def test_a_closed_port_is_no_server():
    spot = socket.socket()
    spot.bind(("127.0.0.1", 0))
    port = spot.getsockname()[1]
    spot.close()
    result = probe_server(f"ws://127.0.0.1:{port}/ws", None)
    assert (result.outcome, result.found) == (ProbeOutcome.NONE, False)
    assert "nothing answers there" in result.detail


@pytest.fixture
def plain_http_url():
    server = http.server.HTTPServer(
        ("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"ws://127.0.0.1:{server.server_address[1]}/ws"
    finally:
        server.shutdown()
        thread.join()


def test_a_plain_http_server_is_no_server(plain_http_url):
    result = probe_server(plain_http_url, None)
    assert (result.outcome, result.found) == (ProbeOutcome.NONE, False)
