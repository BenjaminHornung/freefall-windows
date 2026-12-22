"""Line-command grammar, incremental parser and validation.

One command per line; a line is executed as soon as its newline arrives.

    move X Y            click X Y [left|right|middle] [xN]     double X Y
    drag X1 Y1 X2 Y2    stroke X1 Y1 X2 Y2 [X3 Y3 ...]
    scroll X Y DX DY | scroll up|down|left|right [N]            type "text"
    press KEY[+KEY]     hold KEY | release KEY                  wait MS
    wait_settle [QUIET_MS] [MAX_MS]    expect ui:".."|text:".."|window:".."|visual:".." [MS]
    click ui:"Name" | ui#e12 | text:"OK"    type ui:"Name" "value"
    hold mouse [left|right|middle] | release mouse
    clipboard "text"            focus "window title"
    inspect X Y W H     say "short spoken reply"                done "summary"
    task add "..." | task activate ID | task done ID | note "..."
    point "Click the Apply button"   (hand one mouse step to the pointer lane)

Coordinates are screenshot pixels. The parser is lenient with what models
actually write: bullets, numbering, backticks, code fences, commas between
numbers, `click(10, 20)` and smart quotes are accepted. Prose lines that do
not start with a verb are ignored (kept in `LineParser.prose`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Union

from .act.keys import MODIFIERS, normalize_key, parse_combo
from .act.errors import error_message

VERBS = {
    "move", "click", "double", "drag", "stroke", "scroll", "type", "press", "hold", "release",
    "wait", "wait_change", "wait_ui", "wait_settle", "expect",
    "clipboard", "focus",
    "inspect", "say", "done", "task", "note", "point",
}
VERB_ALIASES = {
    "doubleclick": "double", "double_click": "double", "dblclick": "double",
    "rightclick": "click", "right_click": "click", "mouse_move": "move", "hover": "move",
    "key": "press", "hotkey": "press", "keypress": "press", "sleep": "wait",
    "finish": "done", "write": "type",
}
# Commands that change the outside world (used by safety and timing).
MUTATING = {"click", "double", "drag", "stroke", "type", "press", "hold", "scroll", "clipboard", "focus"}
POINTER = {"move", "click", "double", "drag", "scroll", "inspect"}
STRING_VERBS = {"type", "say", "done", "note", "point", "clipboard", "focus"}
MAX_WAIT_MS = 10_000
MAX_SETTLE_QUIET_MS = 500
MAX_SETTLE_TIMEOUT_MS = 30_000
MAX_TYPE_CHARS = 2_000
MAX_CLIPBOARD_CHARS = 16_000
MAX_POINT_CHARS = 200
STROKE_MAX_COORDS = 128
POINT_LANES = {"auto", "ground", "dexter"}
DEFAULT_SCROLL_PX = 400
# Unit (DX, DY) per direction; DY > 0 scrolls down and DX > 0 scrolls right.
SCROLL_DIRECTIONS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


class _PointInstruction(str):
    """Point instruction text that also carries its optional routing lane.

    A plain str subclass keeps existing callers and JSON serialization intact
    while letting the pointer router read the `via=` override from the command
    without changing the Brain dispatch signature.
    """

    lane: str

    def __new__(cls, text: str, lane: str = "auto"):
        obj = super().__new__(cls, text)
        obj.lane = lane
        return obj


@dataclass
class Command:
    verb: str
    args: dict[str, Any]
    raw: str
    index: int = 0
    # The line as the model wrote it, when `raw` was rewritten (coordinates
    # converted from the model's grid). Shown back to that model.
    source: str | None = None

    def summary(self) -> str:
        return self.raw

    @property
    def as_written(self) -> str:
        return self.source or self.raw


@dataclass(frozen=True)
class Target:
    """A semantic target: ui:"Save", ui#e12, text:"OK", window:"Title", or visual:"..."."""

    kind: str  # ui | ui_id | text | window | visual
    value: str

    def __str__(self) -> str:
        if self.kind == "ui_id":
            return f"ui#{self.value}"
        return f'{self.kind}:"{self.value}"'


@dataclass
class Rejected:
    raw: str
    reason: str
    index: int = 0


Parsed = Union[Command, Rejected]

_PREFIX = re.compile(r"^\s*(?:[-*•>]+\s*|\d+[.)]\s+|`+)?")
_NUM = r"-?\d+(?:\.\d+)?"
_SMART = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'"})


def normalize_batch_line(line: str) -> str:
    """Escape embedded newlines inside a single quoted `clipboard "..."` batch line."""
    if not isinstance(line, str) or ("\n" not in line and "\r" not in line):
        return line
    stripped = line.strip()
    if stripped.lower().startswith("clipboard "):
        rest = stripped[len("clipboard ") :].strip()
        if len(rest) >= 2 and rest[0] in "\"'" and rest[-1] == rest[0]:
            quote = rest[0]
            inner = rest[1:-1]
            # Reject embedded unescaped quotes so a second command cannot hide across lines.
            escaped = False
            for ch in inner:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == quote:
                    return line
            safe_inner = inner.replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\n")
            return f"clipboard {quote}{safe_inner}{quote}"
    return line


def _unquote(text: str) -> str:
    s = text.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        s = s[1:-1]
        out, i = [], 0
        while i < len(s):
            ch = s[i]
            if ch == "\\" and i + 1 < len(s):
                nxt = s[i + 1]
                out.append({"n": "\n", "t": "\t", '"': '"', "'": "'", "\\": "\\"}.get(nxt, "\\" + nxt))
                i += 2
                continue
            out.append(ch)
            i += 1
        return "".join(out)
    return s


def _clean(line: str) -> str:
    s = line.translate(_SMART).strip()
    s = _PREFIX.sub("", s, count=1)
    s = s.rstrip("`").strip()
    # click(10, 20) / click 10,20 -> click 10 20
    s = re.sub(r"^([A-Za-z_]+)\((.*)\)\s*;?$", r"\1 \2", s)
    return s


def _nums(tokens: list[str], n: int) -> list[int] | None:
    if len(tokens) < n:
        return None
    out = []
    for t in tokens[:n]:
        if not re.fullmatch(_NUM, t):
            return None
        value = float(t)
        if not -(2**31) <= value <= 2**31 - 1:
            return None
        out.append(round(value))
    return out


def _tokenize_args(text: str) -> list[str]:
    """Split arguments on whitespace, keeping quoted strings as one token."""
    tokens: list[str] = []
    current: list[str] = []
    has_token = False
    quote: str | None = None
    i = 0
    while i < len(text):
        ch = text[i]
        i += 1
        if quote is not None:
            if ch == "\\" and i < len(text):
                nxt = text[i]
                i += 1
                escaped = {"n": "\n", "t": "\t", '"': '"', "'": "'", "\\": "\\"}.get(nxt, "\\" + nxt)
                current.append(escaped)
            elif ch == quote:
                quote = None
            else:
                current.append(ch)
            continue
        if ch in "\"'":
            quote = ch
            has_token = True
        elif ch.isspace():
            if has_token:
                tokens.append("".join(current))
                current = []
                has_token = False
        else:
            current.append(ch)
            has_token = True
    if quote is not None:
        raise ValueError("unterminated quoted string")
    if has_token:
        tokens.append("".join(current))
    return tokens


def _parse_uint(token: str, label: str) -> int:
    if not re.fullmatch(r"[0-9]+", token):
        raise ValueError(f"invalid {label} {token!r}")
    if len(token) > 10:
        raise ValueError(f"{label} too large")
    value = int(token)
    if value > 2**31 - 1:
        raise ValueError(f"{label} too large")
    return value


def _non_empty_target(value: str, kind: str) -> str:
    if not value.strip():
        raise ValueError(f"{kind} target needs a non-empty value")
    return value


def _parse_semantic_target(token: str) -> Target:
    if token.startswith("ui#"):
        return Target("ui_id", _non_empty_target(token[3:], "ui"))
    if token.startswith("ui:"):
        return Target("ui", _non_empty_target(token[3:], "ui"))
    if token.startswith("text:"):
        return Target("text", _non_empty_target(token[5:], "text"))
    raise ValueError(f'expected semantic target ui:"...", ui#id, or text:"..." (got {token!r})')


def _parse_expect_target(token: str) -> Target:
    if token.startswith("ui:"):
        return Target("ui", _non_empty_target(token[3:], "ui"))
    if token.startswith("text:"):
        return Target("text", _non_empty_target(token[5:], "text"))
    if token.startswith("window:"):
        return Target("window", _non_empty_target(token[7:], "window"))
    if token.startswith("visual:"):
        return Target("visual", _non_empty_target(token[7:], "visual"))
    raise ValueError(
        f'expected expect target ui:"...", text:"...", window:"...", or visual:"..." (got {token!r})'
    )


def parse_line(line: str, *, width: int | None = None, height: int | None = None, index: int = 0) -> Parsed | None:
    """Parse one line. Returns None for blank lines and prose."""
    s = _clean(line)
    if not s or s.startswith("#") or s.startswith("//"):
        return None
    m = re.match(r"([A-Za-z_]+)\b(.*)$", s)
    if not m:
        return None
    verb = m.group(1).lower()
    rest = m.group(2).strip()
    verb_raw = verb
    verb = VERB_ALIASES.get(verb, verb)
    if verb not in VERBS:
        return None
    # A capitalised prose sentence like "Move the mouse to..." has no numbers;
    # treat verb lines that clearly aren't commands as prose, not errors.
    raw = s

    def bad(reason: str) -> Rejected:
        return Rejected(raw=raw, reason=reason, index=index)

    def in_bounds(x: int, y: int) -> bool:
        if width is None or height is None:
            return x >= 0 and y >= 0
        return 0 <= x < width and 0 <= y < height

    if verb == "type":
        body = rest[1:].strip() if rest.startswith(":") else rest
        if body.startswith(("ui:", "ui#", "text:")):
            try:
                toks = _tokenize_args(body)
                target = _parse_semantic_target(toks[0]) if toks else None
            except ValueError as exc:
                return bad(str(exc))
            if target is None:
                return bad("type semantic target needs a target")
            text = " ".join(toks[1:])
            if not text:
                return bad("type semantic target needs non-empty text")
            if len(text) > MAX_TYPE_CHARS:
                return bad(f"type text longer than {MAX_TYPE_CHARS} chars")
            return Command("type", {"target": target, "text": text}, raw, index)

    if verb in STRING_VERBS:
        if verb == "point":
            body = rest
            lane = "auto"
            has_via = False
            m_via = re.match(r"(?i)^via\s*=\s*([A-Za-z_]+)\s*[,;:]?\s*", body)
            if m_via:
                lane = m_via.group(1).lower()
                if lane not in POINT_LANES:
                    return bad("point via must be auto, ground, or dexter")
                body = body[m_via.end():].strip()
                has_via = True
            m_tail = re.search(r"(?i)(?:^|[\s,;]+)via\s*=\s*([A-Za-z_]+)\s*$", body)
            if m_tail:
                lane = m_tail.group(1).lower()
                if lane not in POINT_LANES:
                    return bad("point via must be auto, ground, or dexter")
                body = body[:m_tail.start()].strip()
                has_via = True
            quoted = len(body) >= 2 and body[0] in "\"'" and body[-1] == body[0]
            if not quoted and not has_via and m.group(1)[0].isupper():
                return None  # "Point the mouse at..." is prose, not a command
            if body.startswith(":"):
                body = body[1:].strip()
            text = _unquote(body)
            if not (text.strip() and len(text) <= MAX_POINT_CHARS and text.isprintable()):
                return bad(f"point needs one short instruction (1-{MAX_POINT_CHARS} printable chars)")
            instruction = _PointInstruction(text, lane)
            args: dict[str, Any] = {"text": instruction}
            if has_via:
                args["via"] = lane
                args["lane"] = lane
            return Command("point", args, raw, index)
        quoted = len(rest) >= 2 and rest[0] in "\"'" and rest[-1] == rest[0]
        if not quoted and m.group(1)[0].isupper():
            return None  # "Type the query into..." is prose, not a command
        if rest.startswith(":"):
            rest = rest[1:].strip()
        text = _unquote(rest)
        if verb in {"type", "clipboard", "focus"} and not text:
            return bad(f"{verb} needs text")
        if verb == "type" and len(text) > MAX_TYPE_CHARS:
            return bad(f"type text longer than {MAX_TYPE_CHARS} chars")
        if verb == "clipboard" and len(text) > MAX_CLIPBOARD_CHARS:
            return bad(f"clipboard text longer than {MAX_CLIPBOARD_CHARS} chars")
        if verb == "focus" and (not text.strip() or len(text) > 256):
            return bad("focus needs a window title (1-256 chars)")
        return Command(verb, {"text": text}, raw, index)

    tokens = [t for t in re.split(r"[\s,]+", rest) if t]

    if verb in {"move", "double"}:
        xy = _nums(tokens, 2)
        if xy is None:
            return bad(f"{verb} needs X Y") if tokens and re.match(_NUM, tokens[0]) else None
        if not in_bounds(*xy):
            return bad(error_message("offscreen", f"point {xy[0]},{xy[1]} outside screenshot"))
        return Command(verb, {"x": xy[0], "y": xy[1]}, raw, index)

    if verb == "click":
        if rest.startswith(("ui:", "ui#", "text:")):
            try:
                toks = _tokenize_args(rest)
                if len(toks) != 1:
                    return bad("click semantic target takes a single target")
                target = _parse_semantic_target(toks[0])
            except ValueError as exc:
                return bad(str(exc))
            return Command("click", {"target": target}, raw, index)
        xy = _nums(tokens, 2)
        if xy is None:
            return bad("click needs X Y") if tokens and re.match(_NUM, tokens[0]) else None
        if not in_bounds(*xy):
            return bad(error_message("offscreen", f"point {xy[0]},{xy[1]} outside screenshot"))
        button = "right" if verb_raw in {"rightclick", "right_click"} else "left"
        count = 1
        for t in tokens[2:]:
            tl = t.lower()
            if tl in {"left", "right", "middle"}:
                button = tl
            elif re.fullmatch(r"x[1-3]", tl):
                count = int(tl[1:])
            else:
                return bad(f"unknown click option {t!r}")
        if not 1 <= count <= 3:
            return bad("click count must be 1-3")
        return Command("click", {"x": xy[0], "y": xy[1], "button": button, "count": count}, raw, index)

    if verb == "drag":
        v = _nums(tokens, 4)
        if v is None:
            return bad("drag needs X1 Y1 X2 Y2")
        if not (in_bounds(v[0], v[1]) and in_bounds(v[2], v[3])):
            return bad(error_message("offscreen", "drag point outside screenshot"))
        return Command("drag", {"x1": v[0], "y1": v[1], "x2": v[2], "y2": v[3]}, raw, index)

    if verb == "stroke":
        if not tokens:
            return bad("stroke needs X1 Y1 X2 Y2 [X3 Y3 ...]")
        if not re.fullmatch(_NUM, tokens[0]):
            return None if m.group(1)[0].isupper() else bad("stroke needs X1 Y1 X2 Y2 [X3 Y3 ...]")
        if len(tokens) < 4:
            return bad("stroke needs at least 2 points (4 coordinates)")
        if len(tokens) > STROKE_MAX_COORDS:
            return bad(f"stroke takes at most {STROKE_MAX_COORDS} coordinates (64 points)")
        if len(tokens) % 2 != 0:
            return bad("stroke needs an even number of coordinates")
        coords = _nums(tokens, len(tokens))
        if coords is None:
            return bad("stroke coordinates must be numbers")
        points = [[coords[i], coords[i + 1]] for i in range(0, len(coords), 2)]
        if not all(in_bounds(x, y) for x, y in points):
            return bad(error_message("offscreen", "stroke point outside screenshot"))
        return Command("stroke", {"points": points}, raw, index)

    if verb == "scroll" and tokens and tokens[0].lower() in SCROLL_DIRECTIONS:
        amount = _nums(tokens[1:], 1) if len(tokens) > 1 else [DEFAULT_SCROLL_PX]
        if len(tokens) > 2 or amount is None or amount[0] < 0:
            return bad("scroll up|down|left|right takes one optional amount in pixels")
        unit_x, unit_y = SCROLL_DIRECTIONS[tokens[0].lower()]
        delta = {"dx": unit_x * amount[0], "dy": unit_y * amount[0]}
        if width is None or height is None:
            # There is no center to aim at yet: the line stays directional until
            # it is parsed again for a frame.
            return Command("scroll", delta, raw, index)
        command = Command("scroll", {"x": width // 2, "y": height // 2, **delta}, raw, index, source=raw)
        command.raw = format_command(command)
        return command

    if verb == "scroll":
        v = _nums(tokens, 4)
        if v is None:
            return bad("scroll needs X Y DX DY or up|down|left|right [N]")
        if not in_bounds(v[0], v[1]):
            return bad(error_message("offscreen", "scroll point outside screenshot"))
        return Command("scroll", {"x": v[0], "y": v[1], "dx": v[2], "dy": v[3]}, raw, index)

    if verb == "inspect":
        v = _nums(tokens, 4)
        if v is None:
            return bad("inspect needs X Y W H")
        if v[2] <= 0 or v[3] <= 0:
            return bad("inspect needs positive W H")
        return Command("inspect", {"x": v[0], "y": v[1], "w": v[2], "h": v[3]}, raw, index)

    if verb == "press":
        if not tokens:
            return bad("press needs KEY[+KEY]")
        combo = parse_combo(rest.replace(" ", "")) if "+" in rest else parse_combo(tokens[0])
        if combo is None:
            return bad(f"unknown key in {rest!r}")
        return Command("press", {"keys": combo}, raw, index)

    if verb in {"hold", "release"}:
        if not tokens:
            return bad(f"{verb} needs KEY")
        if tokens[0].lower() == "mouse":
            # hold mouse [left|right|middle] / release mouse: press or release a
            # button at the current pointer (pair with move for drags).
            button = tokens[1].lower() if len(tokens) > 1 else "left"
            if button not in {"left", "right", "middle"}:
                return bad(f"unknown mouse button {tokens[1]!r}")
            return Command(verb, {"key": "mouse", "button": button, "modifier": False}, raw, index)
        key = normalize_key(tokens[0])
        if key is None:
            if verb == "release" and tokens[0].lower() == "all":
                return Command("release", {"key": "all"}, raw, index)
            return bad(f"unknown key {tokens[0]!r}")
        return Command(verb, {"key": key, "modifier": key in MODIFIERS}, raw, index)

    if verb == "wait":
        v = _nums(tokens, 1)
        if v is None:
            return bad("wait needs MS")
        if not 0 <= v[0] <= MAX_WAIT_MS:
            return bad(error_message("timeout", f"wait must be 0-{MAX_WAIT_MS} ms"))
        return Command("wait", {"ms": v[0]}, raw, index)

    if verb == "wait_change":
        if tokens:
            v = _nums(tokens, 1)
            if v is None:
                return bad("wait_change needs MS")
            ms = v[0]
        else:
            ms = 1000
        if not 1 <= ms <= MAX_WAIT_MS:
            return bad(error_message("timeout", f"wait_change must be 1-{MAX_WAIT_MS} ms"))
        return Command("wait_change", {"ms": ms}, raw, index)

    if verb == "wait_ui":
        if not rest:
            return bad("wait_ui needs needle text")
        ms = 2000
        needle = rest
        if rest[0] in "\"'":
            m_q = re.match(r"""^(['"])(.*?)\1(.*)$""", rest)
            if m_q:
                needle = _unquote(m_q.group(1) + m_q.group(2) + m_q.group(1))
                tail = [t for t in re.split(r"[\s,]+", m_q.group(3).strip()) if t]
                if tail:
                    v = _nums(tail, 1)
                    if v is None:
                        return bad("wait_ui trailing timeout must be MS")
                    ms = v[0]
            else:
                needle = _unquote(rest)
        elif len(tokens) >= 2 and re.fullmatch(_NUM, tokens[-1]):
            ms = round(float(tokens[-1]))
            needle = " ".join(tokens[:-1])
        else:
            needle = _unquote(rest)
        if not needle.strip():
            return bad("wait_ui needs non-empty needle")
        if not 1 <= ms <= MAX_WAIT_MS:
            return bad(error_message("timeout", f"wait_ui must be 1-{MAX_WAIT_MS} ms"))
        return Command("wait_ui", {"text": needle, "ms": ms}, raw, index)

    if verb == "wait_settle":
        try:
            toks = _tokenize_args(rest)
        except ValueError as exc:
            return bad(str(exc))
        if len(toks) > 2:
            return bad("wait_settle takes at most quiet_ms and max_ms")
        quiet_ms, max_ms = 120, 1200
        try:
            if toks:
                quiet_ms = _parse_uint(toks[0], "wait_settle quiet_ms")
            if len(toks) > 1:
                max_ms = _parse_uint(toks[1], "wait_settle max_ms")
        except ValueError as exc:
            return bad(str(exc))
        if quiet_ms > MAX_WAIT_MS:
            return bad(error_message("timeout", f"wait_settle quiet_ms must be 0-{MAX_WAIT_MS} ms"))
        if max_ms > MAX_SETTLE_TIMEOUT_MS:
            return bad(error_message("timeout", f"wait_settle max_ms must be 0-{MAX_SETTLE_TIMEOUT_MS} ms"))
        # Keep quiet_ms snappy (<= 500 ms) so models confusing quiet_ms for a full
        # sleep do not stall every step for 1.5-3.0 seconds while waiting for quiet.
        effective_quiet_ms = min(quiet_ms, MAX_SETTLE_QUIET_MS)
        return Command("wait_settle", {"quiet_ms": effective_quiet_ms, "max_ms": max_ms}, raw, index)

    if verb == "expect":
        if not rest:
            return bad("expect needs a target")
        try:
            toks = _tokenize_args(rest)
        except ValueError as exc:
            return bad(str(exc))
        if not toks:
            return bad("expect needs a target")
        if len(toks) > 2:
            return bad("expect takes a target and optional timeout_ms")
        try:
            target = _parse_expect_target(toks[0])
        except ValueError as exc:
            if verb_raw[:1].isupper() and not toks[0].startswith(("ui:", "text:", "window:")):
                return None  # prose such as "Expect the dialog to open"
            return bad(str(exc))
        timeout_ms = 0
        if len(toks) > 1:
            try:
                timeout_ms = _parse_uint(toks[1], "expect timeout_ms")
            except ValueError as exc:
                return bad(str(exc))
            if timeout_ms > MAX_SETTLE_TIMEOUT_MS:
                return bad(error_message("timeout", f"expect timeout_ms must be 0-{MAX_SETTLE_TIMEOUT_MS} ms"))
        return Command("expect", {"target": target, "timeout_ms": timeout_ms}, raw, index)

    if verb == "task":
        sub, _, tail = rest.partition(" ")
        sub = sub.lower()
        if sub == "add":
            text = _unquote(tail)
            if not text:
                return bad("task add needs text")
            return Command("task", {"op": "add", "text": text}, raw, index)
        if sub in {"activate", "done"}:
            tid = tail.strip().strip('"')
            if not re.fullmatch(r"[0-9]{1,18}", tid):
                return bad(f"task {sub} needs a numeric ID")
            return Command("task", {"op": sub, "id": int(tid)}, raw, index)
        return bad("task needs add|activate|done")

    return None


# --------------------------------------------------------------- coordinates
# How a model writes X and Y. "pixels": screenshot pixels (the grammar's
# native space). "norm1000": a 0-1000 grid over the screenshot, x then y,
# which Gemini models use whatever the prompt says. Lines in "norm1000" are
# validated on the grid, then converted to the frame's pixels (the whole
# display or the app crop, whichever the frame is) and rewritten, so the
# safety gate, the logs and the client only ever see pixels.
PIXELS, NORM1000 = "pixels", "norm1000"
COORDINATE_SPACES = (PIXELS, NORM1000)
GRID = 1000


def grid_to_px(value: int, size: int) -> int:
    """0-1000 grid -> [0, size - 1] pixels (same rule as Gemini computer use)."""
    v = max(0, min(GRID - 1, value))
    return max(0, min(size - 1, int(v / GRID * size)))


def grid_len_to_px(value: int, size: int) -> int:
    """A width or height on the grid -> pixels, at least 1."""
    return max(1, round(max(0, min(GRID, value)) / GRID * size))


def format_command(cmd: Command) -> str:
    """Canonical line for a pointer command (used after a coordinate change)."""
    a = cmd.args
    if cmd.verb in {"move", "double"}:
        return f"{cmd.verb} {a['x']} {a['y']}"
    if cmd.verb == "click":
        if "x" not in a:
            return cmd.raw
        tail = f" {a['button']}" + (f" x{a['count']}" if a["count"] > 1 else "")
        return f"click {a['x']} {a['y']}{tail}"
    if cmd.verb == "drag":
        return f"drag {a['x1']} {a['y1']} {a['x2']} {a['y2']}"
    if cmd.verb == "stroke":
        points = a.get("points") or []
        if points:
            return "stroke " + " ".join(f"{x} {y}" for x, y in points)
        return cmd.raw
    if cmd.verb == "scroll":
        return f"scroll {a['x']} {a['y']} {a['dx']} {a['dy']}"
    if cmd.verb == "inspect":
        return f"inspect {a['x']} {a['y']} {a['w']} {a['h']}"
    return cmd.raw


def grid_to_frame(cmd: Command, width: int, height: int) -> Command:
    """Convert a command written on the 0-1000 grid to frame pixels.

    Points and inspect sizes are scaled; scroll amounts (DX DY) stay as they
    are, since the grammar defines them as an amount to scroll, not a place.
    """
    if cmd.verb == "stroke":
        raw_points = cmd.args.get("points")
        if not isinstance(raw_points, list) or not raw_points:
            return cmd
        points = [
            [grid_to_px(int(point[0]), width), grid_to_px(int(point[1]), height)]
            for point in raw_points
            if isinstance(point, (list, tuple)) and len(point) >= 2
        ]
        if not points:
            return cmd
        out = Command("stroke", {**cmd.args, "points": points}, cmd.raw, cmd.index, source=cmd.raw)
        out.raw = format_command(out)
        return out
    if cmd.verb not in POINTER or ("x" not in cmd.args and "x1" not in cmd.args):
        return cmd
    a = dict(cmd.args)
    for kx, ky in (("x", "y"), ("x1", "y1"), ("x2", "y2")):
        if kx in a:
            a[kx], a[ky] = grid_to_px(a[kx], width), grid_to_px(a[ky], height)
    if cmd.verb == "inspect":
        a["w"], a["h"] = grid_len_to_px(a["w"], width), grid_len_to_px(a["h"], height)
    out = Command(cmd.verb, a, cmd.raw, cmd.index, source=cmd.as_written)
    out.raw = format_command(out)
    return out


@dataclass
class LineParser:
    """Feed streamed text; get complete, validated commands back immediately.

    `width`/`height` are the frame's pixel size. With `space="norm1000"` the
    model's numbers are read on a 0-1000 grid and converted to that size.
    """

    width: int | None = None
    height: int | None = None
    buffer: str = ""
    count: int = 0
    in_fence: bool = False
    prose: list[str] = field(default_factory=list)
    space: str = PIXELS

    def __post_init__(self) -> None:
        if self.space not in COORDINATE_SPACES:
            raise ValueError(f"unknown coordinate space {self.space!r}; use one of {COORDINATE_SPACES}")
        if self.space == NORM1000 and not (self.width and self.height and self.width > 0 and self.height > 0):
            # Without the frame size, grid points cannot be converted and
            # would reach the client as if they were pixels.
            raise ValueError(f"{NORM1000} needs the frame width and height, got {self.width}x{self.height}")

    def feed(self, chunk: str) -> list[Parsed]:
        self.buffer += chunk
        out: list[Parsed] = []
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            out.extend(self._line(line))
        return out

    def flush(self) -> list[Parsed]:
        line, self.buffer = self.buffer, ""
        return self._line(line) if line.strip() else []

    def _line(self, line: str) -> list[Parsed]:
        stripped = line.strip()
        if stripped.startswith("```"):
            self.in_fence = not self.in_fence
            rest = stripped.lstrip("`").strip()
            # ```text  -> language tag, ignore; ```click 1 2``` -> command
            if not rest or re.fullmatch(r"[A-Za-z0-9_-]+", rest) and rest.lower() not in VERBS:
                return []
            line = rest
        if self.space == NORM1000:
            # Validate on the grid (0..1000 inclusive), then convert.
            p = parse_line(line, width=GRID + 1, height=GRID + 1, index=self.count)
            if isinstance(p, Command):
                p = grid_to_frame(p, self.width, self.height)
        else:
            p = parse_line(line, width=self.width, height=self.height, index=self.count)
        if p is None:
            if stripped:
                self.prose.append(stripped)
            return []
        self.count += 1
        return [p]


def parse_all(text: str, *, width: int | None = None, height: int | None = None, space: str = PIXELS) -> list[Parsed]:
    p = LineParser(width=width, height=height, space=space)
    return p.feed(text) + p.flush()


def coordinate_space(provider, override: str | None = None) -> str:
    """The space a planner writes coordinates in: `override` (config) when it
    names a space, else the provider's own `coordinate_space`, else pixels."""
    if override and override != "auto":
        if override not in COORDINATE_SPACES:
            raise ValueError(f"unknown coordinate space {override!r}; use auto or one of {COORDINATE_SPACES}")
        return override
    space = getattr(provider, "coordinate_space", PIXELS)
    return space if space in COORDINATE_SPACES else PIXELS


def model_space(model: str) -> str:
    """Convention by model id, for adapters that serve many vendors' models."""
    return NORM1000 if "gemini" in model.lower() else PIXELS
