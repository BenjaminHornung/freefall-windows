import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import msgpack

from vla_protocol.config import (
    CLOSE_KEY_REFUSED,
    CLOSE_MODEL_FAILED,
    CLOSE_POLICY,
    CLOSE_REFUSED,
    CLOSE_RESTART,
    CLOSE_SESSION_OVER,
    MAX_CLOSE_REASON_BYTES,
    PROTOCOL_VERSION,
    RECONNECTED_CLOSES,
    ROW_WIDTH,
    SERVED_VERSIONS,
    SESSION_ID_PATTERN,
    STATE_WIDTH,
)


class MessageType(str, Enum):
    CONFIG = "config"
    SERVER_CONFIG = "server_config"
    VIEW = "view"
    VIEW_SET = "view_set"
    VIEW_REFUSED = "view_refused"
    WARMUP = "warmup"
    WARMUP_DONE = "warmup_done"
    SESSION_BEGIN = "session_begin"
    SESSION_READY = "session_ready"
    SESSION_END = "session_end"
    SESSION_ENDED = "session_ended"
    INSTRUCTION = "instruction"
    OBS = "obs"
    OBS_ACK = "obs_ack"
    ACTIONS = "actions"
    KEEPALIVE = "keepalive"


SESSION_TYPES = frozenset(
    {
        MessageType.SESSION_BEGIN,
        MessageType.SESSION_READY,
        MessageType.SESSION_END,
        MessageType.SESSION_ENDED,
    }
)
SIGNAL_TYPES = frozenset({MessageType.WARMUP_DONE, MessageType.KEEPALIVE})


class Platform(str, Enum):
    MACOS = "macos"
    LINUX = "linux"


class Feature(str, Enum):
    PLAY_SETTINGS = "play_settings"
    STEP_MODE = "step_mode"
    DEBUG_DATA = "debug_data"


class StepStatus(str, Enum):

    NONE = "none"
    COMPLETE = "complete"
    IMPOSSIBLE = "impossible"


class CombineRuleName(str, Enum):
    PLAY_TO_END = "play_to_end"
    REPLACE = "replace"
    PLAY_STEPS = "play_steps"


@dataclass(frozen=True)
class Rect:

    x: int
    y: int
    w: int
    h: int

    def to_map(self) -> dict:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}

    @classmethod
    def from_map(cls, raw: Any) -> "Rect":
        rect = cls(*(read_int(raw, name) for name in ("x", "y", "w", "h")))
        if rect.w < 1 or rect.h < 1:
            raise ValueError(f"a rect needs a positive size, got {rect}")
        return rect


@dataclass(frozen=True)
class ConfigMessage:
    package_version: str
    platform: Platform
    protocol_version: int = PROTOCOL_VERSION
    features: frozenset[Feature] = frozenset()

    def to_map(self) -> dict:
        raw = {
            "protocol_version": self.protocol_version,
            "package_version": self.package_version,
            "platform": self.platform.value,
        }
        return raw | write_features("features", self.features)

    @classmethod
    def from_map(cls, raw: dict) -> "ConfigMessage":
        version = require_version(raw)
        features = read_features(raw, "features")
        return cls(
            read_str(raw, "package_version"),
            Platform(read_str(raw, "platform")),
            version,
            features,
        )


@dataclass(frozen=True)
class ImageSchedule:

    request_stride: int
    images_per_request: int
    image_stride: int
    image_on_every_capture: bool = False

    def to_map(self) -> dict:
        return {
            "request_stride": self.request_stride,
            "images_per_request": self.images_per_request,
            "image_stride": self.image_stride,
            "image_on_every_capture": self.image_on_every_capture,
        }

    @classmethod
    def from_map(cls, raw: Any) -> "ImageSchedule":
        values = [
            read_positive_int(raw, name)
            for name in ("request_stride", "images_per_request", "image_stride")
        ]
        return cls(*values, read_field(raw, "image_on_every_capture", bool))


@dataclass(frozen=True)
class PlayNumbers:

    button_threshold: float
    cursor_deadzone: float
    scroll_threshold: float
    scroll_gain: float

    def to_map(self) -> dict:
        return {
            "button_threshold": self.button_threshold,
            "cursor_deadzone": self.cursor_deadzone,
            "scroll_threshold": self.scroll_threshold,
            "scroll_gain": self.scroll_gain,
        }

    @classmethod
    def from_map(cls, raw: Any) -> "PlayNumbers":
        names = (
            "button_threshold",
            "cursor_deadzone",
            "scroll_threshold",
            "scroll_gain",
        )
        return cls(*(read_float(raw, name) for name in names))


@dataclass(frozen=True)
class CombineRule:
    name: CombineRuleName
    numbers: dict[str, float]

    def to_map(self) -> dict:
        return {"name": self.name.value, "numbers": dict(self.numbers)}

    @classmethod
    def from_map(cls, raw: Any) -> "CombineRule":
        numbers = read_field(raw, "numbers", dict)
        return cls(
            CombineRuleName(read_str(raw, "name")),
            {str(k): read_float(numbers, k) for k in numbers},
        )


@dataclass(frozen=True)
class ServerConfigMessage:
    control_hz: int
    image_schedule: ImageSchedule
    play: PlayNumbers
    combine: CombineRule
    protocol_version: int = PROTOCOL_VERSION
    allowed_features: frozenset[Feature] = frozenset()
    model: str | None = None

    def to_map(self) -> dict:
        raw = {
            "protocol_version": self.protocol_version,
            "control_hz": self.control_hz,
            "image_schedule": self.image_schedule.to_map(),
            "play": self.play.to_map(),
            "combine": self.combine.to_map(),
        }
        if self.model is not None:
            raw["model"] = self.model
        return raw | write_features("allowed_features", self.allowed_features)

    @classmethod
    def from_map(cls, raw: dict) -> "ServerConfigMessage":
        version = require_version(raw)
        return cls(
            control_hz=read_positive_int(raw, "control_hz"),
            image_schedule=ImageSchedule.from_map(raw.get("image_schedule")),
            play=PlayNumbers.from_map(raw.get("play")),
            combine=CombineRule.from_map(raw.get("combine")),
            protocol_version=version,
            allowed_features=read_features(raw, "allowed_features"),
            model=read_optional(raw, "model", read_str),
        )


@dataclass(frozen=True)
class ViewMessage:
    display: Rect
    wanted: Rect

    def to_map(self) -> dict:
        return {"display": self.display.to_map(), "wanted": self.wanted.to_map()}

    @classmethod
    def from_map(cls, raw: dict) -> "ViewMessage":
        return cls(Rect.from_map(raw.get("display")), Rect.from_map(raw.get("wanted")))


@dataclass(frozen=True)
class ViewSetMessage:
    capture: Rect

    def to_map(self) -> dict:
        return {"capture": self.capture.to_map()}

    @classmethod
    def from_map(cls, raw: dict) -> "ViewSetMessage":
        return cls(Rect.from_map(raw.get("capture")))


@dataclass(frozen=True)
class ViewRefusedMessage:
    reason: str

    def to_map(self) -> dict:
        return {"reason": self.reason}

    @classmethod
    def from_map(cls, raw: dict) -> "ViewRefusedMessage":
        return cls(read_str(raw, "reason"))


@dataclass(frozen=True)
class WarmupMessage:
    jpeg: bytes

    def to_map(self) -> dict:
        return {"frame": self.jpeg}

    @classmethod
    def from_map(cls, raw: dict) -> "WarmupMessage":
        return cls(read_field(raw, "frame", bytes))


@dataclass(frozen=True)
class SessionMessage:

    type: MessageType
    session_id: str

    def to_map(self) -> dict:
        return {"session_id": validate_session_id(self.session_id)}

    @classmethod
    def from_map(cls, raw: dict, message_type: MessageType) -> "SessionMessage":
        return cls(message_type, validate_session_id(read_str(raw, "session_id")))


@dataclass(frozen=True)
class SignalMessage:

    type: MessageType

    def to_map(self) -> dict:
        return {}


@dataclass(frozen=True)
class InstructionMessage:
    session_id: str
    text: str
    frame_id: int

    def to_map(self) -> dict:
        return {
            "session_id": validate_session_id(self.session_id),
            "text": self.text,
            "frame_id": self.frame_id,
        }

    @classmethod
    def from_map(cls, raw: dict) -> "InstructionMessage":
        text = read_str(raw, "text")
        if not text.strip():
            raise ValueError("the instruction is blank")
        return cls(
            validate_session_id(read_str(raw, "session_id")),
            text,
            read_int(raw, "frame_id"),
        )


@dataclass(frozen=True)
class ObsMessage:
    session_id: str
    jpeg: bytes | None
    state: tuple[float, float, float, float, float]
    frame_id: int
    t: float
    request: bool

    def to_map(self) -> dict:
        return {
            "session_id": validate_session_id(self.session_id),
            "frame": self.jpeg,
            "state": list(self.state),
            "frame_id": self.frame_id,
            "t": self.t,
            "request": self.request,
        }

    @classmethod
    def from_map(cls, raw: dict) -> "ObsMessage":
        jpeg = raw.get("frame")
        if jpeg is not None and not isinstance(jpeg, bytes):
            raise ValueError("obs frame must be JPEG bytes or nil")
        return cls(
            session_id=validate_session_id(read_str(raw, "session_id")),
            jpeg=jpeg,
            state=read_row(raw, "state", STATE_WIDTH),
            frame_id=read_int(raw, "frame_id"),
            t=read_float(raw, "t"),
            request=read_field(raw, "request", bool),
        )


@dataclass(frozen=True)
class ObsAckMessage:
    session_id: str
    frame_id: int

    def to_map(self) -> dict:
        return {
            "session_id": validate_session_id(self.session_id),
            "frame_id": self.frame_id,
        }

    @classmethod
    def from_map(cls, raw: dict) -> "ObsAckMessage":
        return cls(
            validate_session_id(read_str(raw, "session_id")), read_int(raw, "frame_id")
        )


@dataclass(frozen=True)
class ActionsMessage:
    session_id: str
    rows: tuple[tuple[float, float, float, float, float], ...]
    first_frame_id: int
    read_frame_id: int
    inference_ms: float
    step_status: StepStatus | None

    def to_map(self) -> dict:
        raw = {
            "session_id": validate_session_id(self.session_id),
            "rows": [list(row) for row in self.rows],
            "first_frame_id": self.first_frame_id,
            "read_frame_id": self.read_frame_id,
            "inference_ms": self.inference_ms,
        }
        if self.step_status is not None:
            raw["step_status"] = self.step_status.value
        return raw

    @classmethod
    def from_map(cls, raw: dict) -> "ActionsMessage":
        rows = read_field(raw, "rows", list)
        if not rows:
            raise ValueError("actions carry no rows")
        message = cls(
            session_id=validate_session_id(read_str(raw, "session_id")),
            rows=tuple(read_row({"row": row}, "row", ROW_WIDTH) for row in rows),
            first_frame_id=read_int(raw, "first_frame_id"),
            read_frame_id=read_int(raw, "read_frame_id"),
            inference_ms=read_float(raw, "inference_ms"),
            step_status=read_step_status(raw),
        )
        if message.first_frame_id <= message.read_frame_id:
            raise ValueError(
                f"first_frame_id {message.first_frame_id} is not after read_frame_id {message.read_frame_id}"
            )
        return message


Decodable = (
    ConfigMessage
    | ServerConfigMessage
    | ViewMessage
    | ViewSetMessage
    | ViewRefusedMessage
    | WarmupMessage
    | InstructionMessage
    | ObsMessage
    | ObsAckMessage
    | ActionsMessage
)

Message = Decodable | SessionMessage | SignalMessage

MESSAGE_TYPES: dict[type[Decodable], MessageType] = {
    ConfigMessage: MessageType.CONFIG,
    ServerConfigMessage: MessageType.SERVER_CONFIG,
    ViewMessage: MessageType.VIEW,
    ViewSetMessage: MessageType.VIEW_SET,
    ViewRefusedMessage: MessageType.VIEW_REFUSED,
    WarmupMessage: MessageType.WARMUP,
    InstructionMessage: MessageType.INSTRUCTION,
    ObsMessage: MessageType.OBS,
    ObsAckMessage: MessageType.OBS_ACK,
    ActionsMessage: MessageType.ACTIONS,
}
DECODERS = {message_type: cls.from_map for cls, message_type in MESSAGE_TYPES.items()}


def encode(message: Message) -> bytes:
    message_type = (
        message.type
        if isinstance(message, SessionMessage | SignalMessage)
        else MESSAGE_TYPES[type(message)]
    )
    return msgpack.packb({"type": message_type.value, **message.to_map()})


def decode(data: bytes) -> Message:
    raw = unpack(data)
    try:
        message_type = MessageType(raw.get("type"))
    except ValueError:
        raise ValueError(f"unknown message type {raw.get('type')!r}") from None
    try:
        if message_type in SESSION_TYPES:
            return SessionMessage.from_map(raw, message_type)
        if message_type in SIGNAL_TYPES:
            return SignalMessage(message_type)
        return DECODERS[message_type](raw)
    except (KeyError, TypeError) as error:
        raise ValueError(f"bad {message_type.value} message: {error!r}") from error


def unpack(data: bytes) -> dict:
    if not isinstance(data, bytes):
        raise ValueError("expected a binary message")
    try:
        raw = msgpack.unpackb(data, raw=False)
    except Exception as error:
        raise ValueError(f"not msgpack: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError("a message must be a map")
    return raw


def require_version(raw: dict) -> int:
    version = raw.get("protocol_version")
    if isinstance(version, bool) or version not in SERVED_VERSIONS:
        raise ValueError(
            f"protocol version {version!r} is not one of {', '.join(map(str, SERVED_VERSIONS))}"
        )
    return version


def write_features(name: str, features: frozenset[Feature]) -> dict:
    return {name: sorted(feature.value for feature in features)}


def read_features(raw: dict, name: str) -> frozenset[Feature]:
    values = read_field(raw, name, list)
    features = frozenset(read_enum(Feature, name, value) for value in values)
    if len(features) != len(values):
        raise ValueError(f"field {name!r} names a feature twice: {values!r}")
    return features


def read_enum(kind: type[Enum], name: str, value: Any) -> Any:
    try:
        return kind(value)
    except ValueError:
        raise ValueError(
            f"unknown {kind.__name__.lower()} {value!r} in field {name!r}"
        ) from None


def read_optional(raw: Any, name: str, read: Any) -> Any:
    if not isinstance(raw, dict):
        raise ValueError(f"expected a map holding {name!r}")
    return None if raw.get(name) is None else read(raw, name)


def read_step_status(raw: dict) -> StepStatus | None:
    if "step_status" not in raw:
        return None
    try:
        return StepStatus(read_str(raw, "step_status"))
    except ValueError:
        raise ValueError(f"unknown step_status {raw['step_status']!r}") from None


def validate_session_id(session_id: str) -> str:
    if not SESSION_ID_PATTERN.match(session_id):
        raise ValueError(f"bad session id {session_id!r}")
    return session_id


def read_field(raw: Any, name: str, kind: type) -> Any:
    if not isinstance(raw, dict) or name not in raw:
        raise ValueError(f"missing field {name!r}")
    value = raw[name]
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise ValueError(f"field {name!r} must be {kind.__name__}, got {value!r}")
    return value


def read_str(raw: Any, name: str) -> str:
    return read_field(raw, name, str)


def read_int(raw: Any, name: str) -> int:
    return read_field(raw, name, int)


def read_positive_int(raw: Any, name: str) -> int:
    value = read_int(raw, name)
    if value < 1:
        raise ValueError(f"field {name!r} must be at least 1, got {value}")
    return value


def read_float(raw: Any, name: str) -> float:
    if not isinstance(raw, dict) or name not in raw:
        raise ValueError(f"missing field {name!r}")
    value = raw[name]
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
    ):
        raise ValueError(f"field {name!r} must be a finite number, got {value!r}")
    return float(value)


def read_row(raw: dict, name: str, width: int) -> tuple:
    values = read_field(raw, name, list)
    if len(values) != width:
        raise ValueError(f"{name} must have {width} values, got {len(values)}")
    return tuple(read_float({"value": value}, "value") for value in values)
