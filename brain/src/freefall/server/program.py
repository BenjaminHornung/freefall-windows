"""Cross-lane program runner and shared act-failure diagnostics."""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import TYPE_CHECKING, Any

from ..capture.annotate import format_ui_tree_compact
from ..commands import Command, parse_line
from .lease import BusyVoiceError
from .office_com import MUTATING_OFFICE_OPS

if TYPE_CHECKING:
    from .session import Session

ALLOWED_PROGRAM_OPS: frozenset[str] = frozenset(
    {
        "window",
        "ui",
        "office",
        "act",
        "browser",
        "point",
        "say",
        "observe",
        "clipboard",
        "read",
    }
)

FAILED_STEP_STATUSES: frozenset[str] = frozenset(
    {"failed", "error", "denied", "not_found", "occluded", "ambiguous", "timeout"}
)

ON_FAIL_MODES: frozenset[str] = frozenset({"stop", "skip", "retry"})

# When a step runs, judged by the step that ran before it. Only `on_fail="skip"` lets a
# program go on after a failure, so the default also runs after such a passed-over step.
WHEN_MODES: frozenset[str] = frozenset({"always", "on_prev_ok", "on_prev_fail"})
DEFAULT_WHEN = "on_prev_ok"

# What a step may expect of the desktop or of its own result once it has run.
EXPECT_KEYS: frozenset[str] = frozenset(
    {"active_window_contains", "ui_contains", "result_contains"}
)

# Lanes whose MCP tool calls its sub-operation `op` while `Session._call` reads `subop`.
SUBOP_LANES: frozenset[str] = frozenset({"window", "ui", "browser", "clipboard"})

# Sub-operations that leave the captured screen as it is.
READ_ONLY_WINDOW_OPS: frozenset[str] = frozenset({"list", "set_target"})
READ_ONLY_BROWSER_OPS: frozenset[str] = frozenset({"tabs", "snapshot", "screenshot"})
# Macro sub-operations that run the stored steps.
REPLAY_MACRO_OPS: frozenset[str] = frozenset({"replay", "replay_program", "auto_replay"})

DEFAULT_MAX_STEPS = 32
MAX_PROGRAM_STEPS = 100

RETRY_DELAY_S = 0.12
# Bounded wait for slower app repaints (e.g. Excel COM layout) before final_state="image".
POST_MUTATION_FRAME_TIMEOUT_S = 0.50
# The client pushes a window switch, and an app builds its UI, only after the step replied.
EXPECT_TIMEOUT_S = 0.50
EXPECT_POLL_S = 0.05
EXPECT_EVENT_WAIT_S = 0.15
FAILURE_SNAPSHOT_ELEMENTS = 25
ACT_FAILURE_SNAPSHOT_ELEMENTS = 20

INTERRUPTED_ERROR = "interrupted: the user stopped the session or voice took over"
# `stopped_reason` of a program that ended early for a live user correction.
USER_STEER_REASON = "user_steer"
# Lanes that can take queued corrections and return them as `steering`. Others, such as
# `browser`, may return page content, which must never pass for the user's own words.
STEERING_LANES: frozenset[str] = frozenset({"act", "point", "observe", "ui"})
# Parts of their results that are results of their own: the `act` of a plan, the replay
# of a macro and the frame of an `act`.
NESTED_RESULT_KEYS: tuple[str, ...] = ("act", "result", "frame")

_TIMEOUT_RE = re.compile(r"time(?:d)?[_ ]?out", re.IGNORECASE)
# The brain appends "[strategy=..., attempts=..., readback=...]" after the status.
_ACT_LINE_SUFFIX_RE = re.compile(r"(?<=\)) \[(?:strategy|attempts|readback)=.*\]$", re.DOTALL)
# A clean status closes the line: "(ok)", "(ok, simulated)" or "(pointer pressed, setup 3 ms)".
_ACT_LINE_OK_RE = re.compile(
    r"\((?:ok\b[^()]*|pointer (?:done|pressed)\b(?:(?!\(pointer ).)*)\)$",
    re.IGNORECASE | re.DOTALL,
)
_ACT_LINE_FAILURE_RE = re.compile(
    r"\((?:failed|error|denied|not[_ ]found|occluded|ambiguous|time(?:d)?[_ ]?out|skipped|stale_(?:state|target)"
    r"|pointer (?!done\b|pressed\b)\w+)\b",
    re.IGNORECASE,
)


def _dict_error_message(value: dict, default: str = "step failed") -> str:
    """Return the clearest short error string from a result dict."""
    for key in ("error", "aborted", "reason", "detail", "message"):
        item = value.get(key)
        if isinstance(item, str) and item.strip():
            return item.strip()
    status = value.get("status")
    if isinstance(status, str) and status.strip():
        return status.strip()
    return default


def act_line_error(line: str) -> str | None:
    """Return the stripped act result line when its status reports a failure.

    The status is the group that closes the line, so quoted command text such as
    `click text:"Retry (failed)" (ok)` never counts as a failure.
    """
    text = str(line or "").strip()
    if text.lower() in FAILED_STEP_STATUSES:
        return text
    status_line = _ACT_LINE_SUFFIX_RE.sub("", text)
    if _ACT_LINE_OK_RE.search(status_line):
        return None
    return text if _ACT_LINE_FAILURE_RE.search(status_line) else None


def _act_item_error(item: Any) -> str | None:
    """Return a failure description when one `act` result item failed."""
    if isinstance(item, dict):
        if item.get("ok") is False:
            return _dict_error_message(item)
        status = str(item.get("status") or item.get("reason_code") or "").strip().lower()
        raw_error = item.get("error")
        has_error = raw_error is not None and str(raw_error).strip() != ""
        if status not in FAILED_STEP_STATUSES and not has_error:
            return None
        parts: list[str] = []
        if status in FAILED_STEP_STATUSES:
            parts.append(status)
        if has_error:
            error_text = str(raw_error).strip()
            if error_text and error_text.lower() != status:
                parts.append(error_text)
        detail = str(item.get("detail") or item.get("message") or "").strip()
        if detail and detail.lower() not in {part.lower() for part in parts}:
            parts.append(detail)
        return ": ".join(parts) or status or "step failed"
    if isinstance(item, (str, bytes)):
        return act_line_error(item.decode() if isinstance(item, bytes) else item)
    return None


def _focus_failure(result: dict) -> str | None:
    """Return an error when a `window focus` reply denies having the foreground.

    The native client answers `ok=True` with `data.focused=False` when Windows
    kept another window in front, so `ok` alone does not prove the focus.
    """
    data = result.get("data")
    for reply in (result, data):
        if not isinstance(reply, dict) or reply.get("focused") is not False:
            continue
        title = str(reply.get("title") or "").strip()
        note = str(reply.get("note") or "").strip()
        message = "window focus did not reach the foreground"
        if title:
            message += f" for {title!r}"
        return f"{message}: {note}" if note else message
    return None


def _step_failure(op: str, result: Any, *, subop: str = "") -> str | None:
    """Classify a lane result as success (None) or a short failure message."""
    if isinstance(result, dict):
        if result.get("replayed") is True and result.get("passed") is False:
            return _dict_error_message(result, default="macro replay did not pass")
        if result.get("ok") is False:
            return _dict_error_message(result)
        if op == "window" and subop == "focus":
            focus_error = _focus_failure(result)
            if focus_error is not None:
                return focus_error
        if op in ("act", "point"):
            nested = result.get("results")
            if isinstance(nested, (list, tuple)):
                for item in nested:
                    error = _act_item_error(item)
                    if error is not None:
                        return error
            error = _act_item_error(result)
            if error is not None:
                return error
            top_error = result.get("error")
            if top_error:
                return _dict_error_message(result)
            return None
        top_error = result.get("error")
        if top_error:
            return str(top_error).strip() or "step failed"
        status = str(result.get("status") or "").strip().lower()
        if status in FAILED_STEP_STATUSES:
            return _dict_error_message(result, default=status)
        return None
    if isinstance(result, (list, tuple)):
        for item in result:
            if op == "act" or isinstance(item, dict):
                error = _act_item_error(item)
                if error is not None:
                    return error
    return None


def _is_point_line(line: str) -> bool:
    parsed = parse_line(line)
    return isinstance(parsed, Command) and parsed.verb == "point"


def extract_act_failure_context(lines, results) -> dict | None:
    """Locate the first failed `act` step and the unexecuted lines after it.

    Pure helper shared by `act` response shaping and `run_program`.
    """
    if isinstance(results, dict):
        nested = results.get("results")
        results = nested if isinstance(nested, (list, tuple)) else []
    if not isinstance(results, (list, tuple)):
        return None
    line_list = [str(line) for line in (lines or [])]
    index = 0
    for item in results:
        failed_line = line_list[index] if index < len(line_list) else ""
        error = _act_item_error(item)
        if error is not None:
            return {
                "failed_step_index": index,
                "remaining_lines": line_list[index + 1 :],
                "failed_line": failed_line,
                "error": error,
            }
        # A `point` line first reports each pointer command it ran, then itself.
        is_pointer_substep = (
            isinstance(item, str)
            and not item.lstrip().lower().startswith("point")
            and _is_point_line(failed_line)
        )
        if not is_pointer_substep:
            index += 1
    return None


async def _current_ui_elements(session: "Session") -> list[dict]:
    """Return the UIA elements of the window the session acts on now.

    The session's cache answers only while it still describes that window. Without a
    current one the tree is walked afresh, so a snapshot after an app switch never
    shows the previous app.
    """
    return session._cached_ax_elements() or await _walk_ui_elements(session)


async def _walk_ui_elements(session: "Session") -> list[dict]:
    """Walk the UIA tree afresh. A failed walk yields no elements instead of old ones."""
    tracker = getattr(session, "_epoch_tracker", None)
    epoch_before = getattr(tracker, "epoch", 0)
    queried = await session.ax_query(fresh=True)
    if getattr(tracker, "epoch", 0) != epoch_before:
        # The window switched during the walk, so that tree may show the previous one.
        queried = await session.ax_query(fresh=True)
    if isinstance(queried, dict):
        queried = queried.get("elements")
    if not isinstance(queried, list):
        return []
    return [el for el in queried if isinstance(el, dict)]


def _active_window(session: "Session") -> str:
    """Return the title of the foreground window, or the best known name for it."""
    tracker = getattr(session, "_epoch_tracker", None)
    state = getattr(session, "state", None)
    if not isinstance(state, dict):
        state = {}
    candidates = (
        getattr(tracker, "foreground_title", ""),
        getattr(tracker, "foreground_exe", ""),
        state.get("active_window") or state.get("window"),
        getattr(session, "target_app", ""),
    )
    names = (str(candidate or "").strip() for candidate in candidates)
    return next((name for name in names if name), "")


async def collect_state_snapshot(session: "Session", *, max_elements: int = 25) -> dict:
    """Return compact `{active_window, elements}` UI state, never raising."""
    try:
        limit = max(0, int(max_elements))
    except (TypeError, ValueError, OverflowError):
        limit = FAILURE_SNAPSHOT_ELEMENTS

    try:
        raw_elements = await _current_ui_elements(session)
    except Exception:
        raw_elements = []

    # Read after the UIA walk, so the title belongs to the window of these elements.
    try:
        active_window = _active_window(session)
    except Exception:
        active_window = ""

    elements: list[dict] = []
    if limit > 0 and raw_elements:
        try:
            actionable = [el for el in raw_elements if el.get("patterns")]
            other = [el for el in raw_elements if not el.get("patterns")]
            ordered = (actionable + other)[:limit]
            for compact in format_ui_tree_compact(ordered, max_items=limit):
                if not isinstance(compact, dict):
                    continue
                cleaned = dict(compact)
                value = cleaned.get("value")
                if isinstance(value, str) and len(value) > 160:
                    cleaned["value"] = value[:157] + "..."
                elements.append(cleaned)
        except Exception:
            elements = []
    return {"active_window": active_window, "elements": elements}


def _normalize_return_final(return_final: Any) -> str:
    if isinstance(return_final, bool):
        return "text" if return_final else "none"
    if return_final is None:
        return "none"
    mode = str(return_final).strip().lower()
    if mode in ("", "none", "off", "false", "0", "no"):
        return "none"
    if mode in ("text", "true", "1", "yes", "auto"):
        return "text"
    if mode == "image":
        return "image"
    raise ValueError(
        f"unknown return_final mode {return_final!r}; expected 'text', 'image' or 'none'"
    )


def normalize_return_frame(value: Any) -> Any:
    """Clean up the stringified `return_frame` values MCP callers send.

    Accepts booleans, `"True"` and over-quoted modes such as `'"image"'`.
    Unknown modes are returned as-is so the `act` lane can reject them.
    """
    if value is None:
        return False
    if not isinstance(value, str):
        return value
    mode = value.strip("\\\"' \t\r\n").lower()
    if mode in ("", "false", "none", "null", "off", "no", "0"):
        return False
    if mode in ("true", "on", "yes", "1"):
        return True
    return mode


def normalize_subop_args(args: dict) -> dict:
    """Return a copy of `args` that names the sub-operation `subop`, never `op`.

    `Session._call(op, **args)` reserves `op` for the lane, so a nested `op` would
    collide with it. An explicit `subop` wins over `op`.
    """
    normalized = dict(args)
    nested_op = normalized.pop("op", None)
    if normalized.get("subop") is None:
        normalized.pop("subop", None)
        if nested_op is not None:
            normalized["subop"] = nested_op
    return normalized


def _office_params(args: dict) -> dict:
    """Merge the flat and the `params`-nested spelling of an `office` step."""
    nested = args.get("params")
    if nested is not None and not isinstance(nested, dict):
        raise ValueError("office params must be an object")
    flat = {key: value for key, value in args.items() if key != "params"}
    return {**normalize_subop_args(nested or {}), **normalize_subop_args(flat)}


def resolve_step_call(op: str, args: dict) -> tuple[str, dict]:
    """Translate one program step into the lane and kwargs for `Session._call`."""
    if op == "office":
        return "ui", {"subop": "office", "params": _office_params(args)}
    if op in SUBOP_LANES:
        return op, normalize_subop_args(args)
    call_args = {key: value for key, value in args.items() if key != "op"}
    if op == "act" and "return_frame" in call_args:
        call_args["return_frame"] = normalize_return_frame(call_args["return_frame"])
    return op, call_args


def _validated_expect(index: int, expect: Any) -> dict[str, str]:
    """Return a copy of a step's `expect`, or raise ValueError when it proves nothing."""
    if not isinstance(expect, dict):
        raise ValueError(f"step {index} expect must be an object")
    unknown = [key for key in expect if key not in EXPECT_KEYS]
    if unknown:
        raise ValueError(
            f"step {index} expect has unknown keys {unknown!r}; "
            f"allowed keys: {', '.join(sorted(EXPECT_KEYS))}"
        )
    for key, text in expect.items():
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"step {index} expect {key} must be a non-empty string")
    return dict(expect)


def validate_program_steps(steps: Any, *, max_steps: Any = DEFAULT_MAX_STEPS) -> list[dict]:
    """Return allowlisted `{op, args, label, on_fail}` steps or raise ValueError.

    `expect` and a `when` other than the default are added only to steps that set
    them, so a stored program macro still equals the same program saved again.
    """
    if not isinstance(steps, (list, tuple)):
        raise ValueError("program steps must be a list")
    if isinstance(max_steps, bool):
        raise ValueError("max_steps must be a positive integer")
    try:
        limit = int(max_steps)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("max_steps must be a positive integer") from None
    if limit < 1:
        raise ValueError("max_steps must be a positive integer")
    limit = min(limit, MAX_PROGRAM_STEPS)
    if len(steps) > limit:
        raise ValueError(f"program has {len(steps)} steps, exceeding max_steps={limit}")

    normalized: list[dict] = []
    allowed_text = ", ".join(sorted(ALLOWED_PROGRAM_OPS))
    for index, raw in enumerate(steps):
        if not isinstance(raw, dict):
            raise ValueError(f"step {index} must be an object")
        op = raw.get("op")
        if not isinstance(op, str) or op not in ALLOWED_PROGRAM_OPS:
            raise ValueError(
                f"step {index} op {op!r} is not allowed; allowed ops: {allowed_text}"
            )
        args = raw.get("args")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ValueError(f"step {index} args must be an object")
        label = raw.get("label")
        if label is None:
            label = ""
        if not isinstance(label, str):
            raise ValueError(f"step {index} label must be a string")
        on_fail = raw.get("on_fail")
        if on_fail is None:
            on_fail = "stop"
        if not isinstance(on_fail, str) or on_fail not in ON_FAIL_MODES:
            raise ValueError(
                f"step {index} on_fail {on_fail!r} must be 'stop', 'skip' or 'retry'"
            )
        when = raw.get("when")
        if when is None:
            when = DEFAULT_WHEN
        if not isinstance(when, str) or when not in WHEN_MODES:
            raise ValueError(
                f"step {index} when {when!r} must be 'always', 'on_prev_ok' or 'on_prev_fail'"
            )
        step = {"op": op, "args": dict(args), "label": label, "on_fail": on_fail}
        if when != DEFAULT_WHEN:
            step["when"] = when
        if raw.get("expect") is not None:
            step["expect"] = _validated_expect(index, raw["expect"])
        normalized.append(step)
    return normalized


def _elapsed_ms(started: float) -> float:
    return round(max(0.0, (time.perf_counter() - started) * 1000.0), 1)


def _exception_message(exc: BaseException) -> str:
    text = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {text}" if text else name


def _is_user_halt(exc: BaseException) -> bool:
    """True when the user stopped the step or voice owns the desktop."""
    return isinstance(exc, BusyVoiceError) or (
        isinstance(exc, ValueError) and str(exc) == "interrupted"
    )


def _contains(value: Any, text: str) -> bool:
    return text.casefold() in str(value or "").casefold()


def _element_contains(element: dict, text: str) -> bool:
    """Match a UIA element by title or value, but never by the value of a password field."""
    if _contains(element.get("title"), text):
        return True
    return element.get("is_password") is not True and _contains(element.get("value"), text)


def _result_contains(result: Any, text: str) -> bool:
    """Look for `text` in the JSON of a step result, either as is or JSON-escaped.

    The escaped form finds quotes and the backslashes of a Windows path as well.
    """
    serialized = json.dumps(result, ensure_ascii=False, default=str)
    return text in serialized or json.dumps(text, ensure_ascii=False)[1:-1] in serialized


async def _screen_expect_error(session: "Session", expect: dict[str, str]) -> str | None:
    """Return why the desktop does not match `expect` right now."""
    ui_text = expect.get("ui_contains")
    if ui_text is not None:
        try:
            elements = await _walk_ui_elements(session)
        except Exception as exc:
            return f"expect failed: UI query failed ({_exception_message(exc)})"
        if not any(_element_contains(element, ui_text) for element in elements):
            return f"expect failed: no UI element contains {ui_text!r}"
    # Read last, because the next step sends its input to this window.
    window_text = expect.get("active_window_contains")
    if window_text is not None:
        active_window = _active_window(session)
        if not _contains(active_window, window_text):
            return f"expect failed: active window {active_window!r} does not contain {window_text!r}"
    return None


async def _expect_error(session: "Session", expect: dict[str, str], result: Any) -> str | None:
    """Return why a step that ran without an error still missed its `expect`.

    The desktop gets a short time to catch up with the step; the result is final.
    """
    result_text = expect.get("result_contains")
    if result_text is not None and not _result_contains(result, result_text):
        return f"expect failed: step result does not contain {result_text!r}"
    wait_ui_event = getattr(session, "wait_ui_event", None)
    deadline = time.perf_counter() + EXPECT_TIMEOUT_S
    while True:
        seq = getattr(session, "_ui_event_seq", 0)
        error = await _screen_expect_error(session, expect)
        remaining = deadline - time.perf_counter()
        if error is None or remaining <= 0:
            return error
        if callable(wait_ui_event):
            wait_s = min(remaining, EXPECT_EVENT_WAIT_S)
            new_seq = await wait_ui_event(seq, wait_s)
            if wait_s == remaining and new_seq == seq:
                return error
        else:
            await asyncio.sleep(min(remaining, EXPECT_POLL_S))


def _retry_call_args(
    lane: str, call_args: dict, result: Any, error: str, *, expect_failed: bool
) -> dict | None:
    """Return the kwargs for the `on_fail="retry"` attempt.

    None means that a retry could repeat something that already happened: a
    launch that timed out may still open its window, and an `act` without a known
    failed line may already have sent its input. Both did happen when only the
    `expect` of the step failed.
    """
    if expect_failed and (lane == "act" or call_args.get("subop") == "launch"):
        return None
    if call_args.get("subop") == "launch" and _TIMEOUT_RE.search(error):
        return None
    if lane != "act":
        return call_args
    results = result.get("results") if isinstance(result, dict) else result
    if results == []:
        return call_args  # Rejected before the first line ran.
    context = extract_act_failure_context(call_args.get("lines"), results)
    if context is None or not context["failed_line"]:
        return None
    return {**call_args, "lines": [context["failed_line"], *context["remaining_lines"]]}


def _repaints_after_reply(lane: str, call_args: dict) -> bool:
    """True when the step changes the screen but may reply before the app repaints.

    These lanes return as soon as the app accepted the input or the change, so the
    newest captured frame can still show the old screen.
    """
    if lane == "point":
        return True
    if lane == "act":
        # `return_frame` already waited for a frame newer than the last command.
        return not call_args.get("return_frame")
    subop = str(call_args.get("subop") or "")
    if lane == "window":
        return bool(subop) and subop not in READ_ONLY_WINDOW_OPS
    if lane == "browser":
        return bool(subop) and subop not in READ_ONLY_BROWSER_OPS
    if lane == "ui":
        return _ui_step_repaints(subop, call_args)
    return False


def _ui_step_repaints(subop: str, call_args: dict) -> bool:
    """True when a `ui` step invokes a control or runs an office, macro or plan change."""
    if subop == "act":
        return True
    params = call_args.get("params")
    if not isinstance(params, dict):
        params = {}
    if subop == "plan":
        return bool(params.get("execute") or params.get("loop"))
    # `freefall_ui` also accepts the nested sub-operation as `value`.
    nested_subop = str(normalize_subop_args(params).get("subop") or call_args.get("value") or "")
    if subop == "office":
        return nested_subop in MUTATING_OFFICE_OPS
    if subop == "macro":
        return nested_subop in REPLAY_MACRO_OPS
    return False


def _newest_frame_seq(session: "Session") -> int | None:
    """Return the sequence number of the newest frame, None without any frame."""
    newest = getattr(getattr(session, "ring", None), "newest", None)
    frame = newest() if callable(newest) else None
    return None if frame is None else frame.seq


async def _wait_post_mutation_frame(
    session: "Session", seq_after: int, timeout_s: float = POST_MUTATION_FRAME_TIMEOUT_S
) -> None:
    """Wait briefly for a frame that arrived after the mutating step replied.

    A screen that already repainted sends no further frame, so running into the
    timeout is normal and the newest frame is used either way.
    """
    await session.ring.wait_for(lambda frame: frame.seq > seq_after, timeout_s)


def _remaining_steps(steps: list[dict], start: int) -> list[dict]:
    """Summarize the steps from `start` on, which the program did not run.

    They keep `when` and `expect`, so sending them again does not drop a guard.
    """
    return [
        {
            "index": index,
            "op": step["op"],
            "label": step["label"],
            "args": dict(step["args"]),
            **{key: step[key] for key in ("when", "expect") if key in step},
        }
        for index, step in enumerate(steps[start:], start=start)
    ]


def _delivered_steering(lane: str, result: Any) -> list[str]:
    """Return the user corrections a step already took from the queue into its result."""
    if lane not in STEERING_LANES or not isinstance(result, dict):
        return []
    found = result.get("steering")
    steering = list(found) if isinstance(found, list) else []
    for key in NESTED_RESULT_KEYS:
        steering.extend(_delivered_steering(lane, result.get(key)))
    return steering


def _attach_steering(out: dict, session: "Session", delivered: list[str]) -> dict:
    """Add every correction the user gave during the program as `steering`."""
    steering = list(delivered)
    if getattr(session, "_pending_steer", None):
        steering.extend(session.consume_steering())
    if steering:
        out["steering"] = steering
    return out


def _step_record(
    index: int,
    op: str,
    label: str,
    result: Any,
    *,
    error: str | None,
    attempt: int,
    ms: float,
    skipped: bool = False,
    retried_lines: list[str] | None = None,
) -> dict:
    record: dict = {
        "index": index,
        "op": op,
        "label": label,
        "ok": error is None,
    }
    if error is not None:
        record["error"] = error
    if attempt > 1:
        record["attempts"] = attempt
    if retried_lines is not None:
        record["retried_lines"] = retried_lines
    if skipped:
        record["skipped_on_fail"] = True
    record["result"] = result
    record["ms"] = round(float(ms), 1)
    return record


def _not_run_record(index: int, step: dict) -> dict:
    """Record a step whose `when` did not apply, so it sent nothing."""
    return {
        "index": index,
        "op": step["op"],
        "label": step["label"],
        "ok": True,
        "skipped": True,
        "result": None,
        "ms": 0.0,
    }


async def run_program(
    session: "Session",
    steps,
    *,
    return_final: str = "text",
    max_steps: int = DEFAULT_MAX_STEPS,
    yield_on_steer: bool = False,
) -> dict:
    """Run allowlisted cross-lane steps sequentially in one cloud round-trip.

    Validates every step up front, retries/skips/stops according to each step's
    `on_fail`, and returns a full diagnostic snapshot on stop so the caller does
    not need a follow-up `observe` round-trip.

    A step's `expect` is checked once it ran without an error:
    `active_window_contains` and `ui_contains` (title or value of a UIA element)
    ignore case, `result_contains` searches the JSON of the step result. An unmet
    `expect` fails the step like any other error, so `on_fail` applies. A retry still
    never repeats an `act` or a `launch` that already ran.

    A step with `when="on_prev_fail"` runs only if the step that ran last failed and
    was passed over with `on_fail="skip"`; otherwise it is recorded as `skipped`. That
    allows a local recovery without another round-trip. `"on_prev_ok"` (default) and
    `"always"` run whenever the program got this far.

    A user stop or a voice preemption always ends the program, whatever `on_fail`
    says: no further step or retry may send input after it.

    Live corrections the user gave during the program are returned as `steering`.
    With `yield_on_steer` such a correction also ends the program before its next
    step, with `stopped_reason="user_steer"` and the `remaining_steps`, so the
    caller can replan them. Nothing failed then, so `ok` stays True.
    """
    started = time.perf_counter()
    final_mode = _normalize_return_final(return_final)
    normalized = validate_program_steps(steps, max_steps=max_steps)
    # Resolve every call before running any, so a malformed step cannot fail halfway.
    calls = [resolve_step_call(step["op"], step["args"]) for step in normalized]
    stop_generation = session._stop_generation
    results: list[dict] = []
    steps_ms = 0.0
    completed = 0
    previous_failed = False  # outcome of the last step that ran, not of one left out
    # Newest frame when the last step that changes the screen replied; the final image
    # waits for a newer one. Only an `act` with `return_frame` clears it, because that
    # step already returned a frame from after its last command.
    stale_frame_seq: int | None = None
    # Corrections that finished steps already took from the session's queue.
    delivered: list[str] = []

    for index, step in enumerate(normalized):
        # A user stop is no correction: the interrupted step below reports it.
        if (
            yield_on_steer
            and (delivered or getattr(session, "_pending_steer", None))
            and session._stop_generation == stop_generation
        ):
            yielded = {
                "ok": True,
                "stopped_reason": USER_STEER_REASON,
                "completed_steps": completed,
                "total_steps": len(normalized),
                "remaining_steps": _remaining_steps(normalized, index),
                "results": results,
                "state": await collect_state_snapshot(
                    session, max_elements=FAILURE_SNAPSHOT_ELEMENTS
                ),
                "timings": {
                    "total_ms": _elapsed_ms(started),
                    "steps_ms": steps_ms,
                },
            }
            return _attach_steering(yielded, session, delivered)
        if (
            step.get("when") == "on_prev_fail"
            and not previous_failed
            and session._stop_generation == stop_generation
        ):
            results.append(_not_run_record(index, step))
            continue
        op = step["op"]
        lane, call_args = calls[index]
        label = step["label"]
        on_fail = step["on_fail"]
        attempt = 0
        retried_lines: list[str] | None = None
        while True:
            attempt += 1
            attempt_started = time.perf_counter()
            raw_result = None
            error: str | None = None
            expect_failed = False
            halted = session._stop_generation != stop_generation
            if halted:
                error = INTERRUPTED_ERROR
            else:
                try:
                    raw_result = await session.call(lane, **call_args)
                except Exception as exc:
                    error = _exception_message(exc)
                    halted = _is_user_halt(exc)
                delivered.extend(_delivered_steering(lane, raw_result))
                # A failed step counts too: it may have changed the screen halfway.
                if _repaints_after_reply(lane, call_args):
                    stale_frame_seq = _newest_frame_seq(session)
                elif lane == "act":
                    stale_frame_seq = None
            if error is None:
                error = _step_failure(
                    lane, raw_result, subop=str(call_args.get("subop") or "")
                )
            if error is None and "expect" in step:
                error = await _expect_error(session, step["expect"], raw_result)
                expect_failed = error is not None
                if expect_failed and session._stop_generation != stop_generation:
                    error, halted = INTERRUPTED_ERROR, True
            attempt_ms = _elapsed_ms(attempt_started)
            steps_ms = round(steps_ms + attempt_ms, 1)
            if error is None:
                previous_failed = False
                results.append(
                    _step_record(
                        index,
                        op,
                        label,
                        raw_result,
                        error=None,
                        attempt=attempt,
                        ms=attempt_ms,
                        retried_lines=retried_lines,
                    )
                )
                completed += 1
                break
            if on_fail == "retry" and attempt == 1 and not halted:
                retry_args = _retry_call_args(
                    lane, call_args, raw_result, error, expect_failed=expect_failed
                )
                if retry_args is not None:
                    call_args = retry_args
                    retried_lines = call_args["lines"] if lane == "act" else None
                    await asyncio.sleep(RETRY_DELAY_S)
                    continue
            if on_fail == "skip" and not halted:
                previous_failed = True
                results.append(
                    _step_record(
                        index,
                        op,
                        label,
                        raw_result,
                        error=error,
                        attempt=attempt,
                        ms=attempt_ms,
                        skipped=True,
                    )
                )
                break
            results.append(
                _step_record(
                    index,
                    op,
                    label,
                    raw_result,
                    error=error,
                    attempt=attempt,
                    ms=attempt_ms,
                    retried_lines=retried_lines,
                )
            )
            try:
                state = await collect_state_snapshot(
                    session, max_elements=FAILURE_SNAPSHOT_ELEMENTS
                )
            except Exception:
                state = {"active_window": "", "elements": []}
            failure = {
                "ok": False,
                "completed_steps": completed,
                "failed_step_index": index,
                "failed_step": {
                    "index": index,
                    "op": op,
                    "label": label,
                    "error": error,
                },
                "remaining_steps": _remaining_steps(normalized, index + 1),
                "results": results,
                "state": state,
                "timings": {
                    "total_ms": _elapsed_ms(started),
                    "steps_ms": steps_ms,
                },
            }
            return _attach_steering(failure, session, delivered)

    final_state = None
    if final_mode == "text":
        final_state = await collect_state_snapshot(
            session, max_elements=FAILURE_SNAPSHOT_ELEMENTS
        )
    elif final_mode == "image":
        try:
            if stale_frame_seq is not None:
                await _wait_post_mutation_frame(session, stale_frame_seq)
            final_state = await session.call("observe", mode="image", detail="normal")
            delivered.extend(_delivered_steering("observe", final_state))
        except Exception as exc:
            final_state = {"error": _exception_message(exc)}

    out = {
        "ok": True,
        "completed_steps": completed,
        "total_steps": len(normalized),
        "results": results,
        "timings": {
            "total_ms": _elapsed_ms(started),
            "steps_ms": steps_ms,
        },
    }
    if final_state is not None:
        out["final_state"] = final_state
    return _attach_steering(out, session, delivered)
