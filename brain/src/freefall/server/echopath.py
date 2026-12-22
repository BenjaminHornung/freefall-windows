"""EchoPath Compiled Workflow Replay (arXiv:2609.16635) + Terminator selector matching.

Provides deterministic, zero-LLM-call replay of compiled UI workflow macros
with strict precondition / UIA selector gating, immutable fixed control steps,
bounded single-attempt local repair per failed step, and lifecycle governance
(candidate -> verified after 2 clean passes; auto-quarantined after 2
consecutive failures).

A macro is either an ``act`` macro (command lines inside one process) or a
``program`` macro (a cross-app ``freefall_run`` step list).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from freefall.commands import _SMART, VERB_ALIASES, Command, Rejected, _clean, parse_line
from freefall.server.program import resolve_step_call, run_program, validate_program_steps
from freefall.server.trace_export import redact_secrets

if TYPE_CHECKING:
    from freefall.server.session import Session

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

LifecycleState = Literal["candidate", "verified", "quarantined"]
MacroKind = Literal["act", "program"]

_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_PROGRAM_PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
# Fields that decide what a program step does; a parameter may only change its data.
# `params` holds the office `subop`, `ops` holds office_batch items (dict items keep
# their own data keys such as `rows`), and `script` is JavaScript source.
_PROGRAM_CONTROL_KEYS: frozenset[str] = frozenset(
    {"op", "subop", "action", "method", "params", "ops", "script"}
)
# (lane, subop) -> arguments holding text that is typed, pasted or written verbatim.
_PROGRAM_LITERAL_INPUTS: dict[tuple[str, str], tuple[str, ...]] = {
    ("clipboard", "write"): ("text",),
    ("browser", "fill"): ("text",),
    ("ui", "act"): ("value",),
    ("ui", "office"): ("rows", "values", "data", "text", "paragraphs", "find", "replace"),
}
_RAW_COORD_VERBS: frozenset[str] = frozenset(
    {"click", "double", "move", "drag", "stroke", "scroll"}
)
_RAW_COORD_ACTION_RE = re.compile(
    r"^(?:click|left_click|right_click|double_click|middle_click|move|hover|drag|stroke|scroll)"
    r"\s+\d+(?:\s+\d+)+\b",
    re.IGNORECASE,
)
_EXTRA_SECRET_RE = re.compile(
    r"(?i)(?:\bBearer\s+|\bsk-[A-Za-z0-9_\-]{6,}|\bpassword\s*=)"
)
_LITERAL_INPUT_VERBS: frozenset[str] = frozenset({"type", "clipboard", "write"})
_GOAL_STOPWORDS: frozenset[str] = frozenset(
    {"a", "an", "and", "for", "in", "of", "on", "or", "please", "the", "then", "to", "with"}
)

# Words a program goal may add or drop. Prepositions stay: they carry the direction.
_PROGRAM_GOAL_FILLERS: frozenset[str] = frozenset({"a", "an", "the", "please"})

PROMOTE_AFTER_SUCCESSES = 2
QUARANTINE_AFTER_CONSECUTIVE_FAILURES = 2
MAX_MACROS = 200
# Windows refuses to open or replace the store while another session holds it open.
STORE_LOCK_RETRIES = 4
STORE_LOCK_RETRY_DELAY_S = 0.02


@dataclass
class WorkflowMacro:
    """Compiled, parametrized UI workflow macro."""

    macro_id: str
    name: str
    process_name: str
    preconditions: dict[str, Any] = field(default_factory=dict)
    steps: list[dict[str, Any]] = field(default_factory=list)
    flexible_params: list[str] = field(default_factory=list)
    lifecycle: LifecycleState = "candidate"
    success_count: int = 0
    failure_count: int = 0
    consecutive_failures: int = 0
    # ``steps`` holds act command lines, or ``freefall_run`` steps for "program".
    kind: MacroKind = "act"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorkflowMacro:
        lifecycle = str(data.get("lifecycle", "candidate"))
        if lifecycle not in ("candidate", "verified", "quarantined"):
            lifecycle = "candidate"
        return cls(
            macro_id=str(data["macro_id"]),
            name=str(data.get("name", data["macro_id"])),
            process_name=str(data.get("process_name", "")),
            preconditions=copy.deepcopy(dict(data.get("preconditions") or {})),
            steps=copy.deepcopy(list(data.get("steps") or [])),
            flexible_params=[str(p) for p in (data.get("flexible_params") or [])],
            lifecycle=lifecycle,  # type: ignore[arg-type]
            success_count=int(data.get("success_count", 0)),
            failure_count=int(data.get("failure_count", 0)),
            consecutive_failures=int(data.get("consecutive_failures", 0)),
            kind="program" if data.get("kind") == "program" else "act",
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _element_name(element: Mapping[str, Any]) -> str:
    return str(
        element.get("title") or element.get("name") or element.get("label") or ""
    ).strip()


def _element_automation_id(element: Mapping[str, Any]) -> str:
    """Resolve the AutomationId across live Rust AxElement and legacy shapes.

    Live Rust `AxElement` carries `description` (the real UIA AutomationId) and
    has no `automation_id` field, while older fixtures may use either.
    """
    return str(
        element.get("automation_id")
        or element.get("description")
        or element.get("id")
        or ""
    ).strip()


def _selector_matches(required: Mapping[str, Any], element: Mapping[str, Any]) -> bool:
    """Check Terminator-style UIA selector compatibility (role + name + automation_id)."""
    req_role = str(required.get("role") or "").strip()
    req_name = str(required.get("name") or "").strip()
    req_aid = str(required.get("automation_id") or "").strip()

    if req_role and str(element.get("role") or "").strip().lower() != req_role.lower():
        return False
    if req_name and _element_name(element) != req_name:
        return False
    if req_aid and _element_automation_id(element).casefold() != req_aid.casefold():
        return False
    return bool(req_role or req_name or req_aid)


def _title_preconditions_match(
    preconditions: Mapping[str, Any],
    window_title: str,
) -> bool:
    title = str(window_title or "")

    substr = preconditions.get("window_title_substring")
    if substr:
        if str(substr).lower() not in title.lower():
            return False

    regex = preconditions.get("window_title_regex")
    if regex:
        try:
            if re.search(str(regex), title) is None:
                return False
        except re.error:
            return False

    return True


def _preconditions_match(
    preconditions: Mapping[str, Any],
    window_title: str,
    ui_elements: Sequence[Mapping[str, Any]],
) -> bool:
    if not _title_preconditions_match(preconditions, window_title):
        return False

    required_selectors = preconditions.get("required_selectors") or []
    for req in required_selectors:
        if not isinstance(req, Mapping):
            return False
        if not any(_selector_matches(req, elem) for elem in ui_elements):
            return False

    return True


def _selector_sets_compatible(
    preconditions: Mapping[str, Any],
    available_ui_ids: set[str] | None,
    available_labels: set[str] | None,
    available_elements: Sequence[Mapping[str, Any]] | None = None,
) -> bool:
    """Fail-closed selector validation against live UIA elements/ids/labels when supplied."""
    required = preconditions.get("required_selectors") or []
    if not required:
        return True

    if available_elements is not None:
        elements = [el for el in available_elements if isinstance(el, Mapping)]
        for req in required:
            if not isinstance(req, Mapping):
                return False
            if not any(_selector_matches(req, el) for el in elements):
                return False
        return True

    if available_ui_ids is None and available_labels is None:
        return True

    ids = (
        {str(value).strip() for value in available_ui_ids if str(value).strip()}
        if available_ui_ids is not None
        else None
    )
    labels = (
        {str(value).strip() for value in available_labels if str(value).strip()}
        if available_labels is not None
        else None
    )

    for req in required:
        if not isinstance(req, Mapping):
            return False
        aid = str(req.get("automation_id") or "").strip()
        name = str(req.get("name") or "").strip()
        if not (aid or name):
            # Role-only selectors cannot be verified through ids/labels alone.
            return False
        if aid:
            if ids is None or aid not in ids:
                return False
        if name:
            if labels is None or name not in labels:
                return False
    return True


def _normalize_goal_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _goal_tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", str(text or "").lower())
        if token not in _GOAL_STOPWORDS
    }


def _goal_matches(macro: "WorkflowMacro", goal: str) -> bool:
    query = str(goal or "").strip().lower()
    if not query:
        return True
    macro_goal = _normalize_goal_text(macro.name)
    query_norm = _normalize_goal_text(query)
    if query_norm and query_norm == macro_goal:
        return True
    macro_tokens = _goal_tokens(macro.name)
    query_tokens = _goal_tokens(query)
    if not macro_tokens or not query_tokens:
        return False
    # The macro's goal tokens must all be covered by the query. A short query
    # (for example "Delete") must never match a broader macro ("Delete all rows").
    return macro_tokens.issubset(query_tokens)


def _goal_similarity(macro: "WorkflowMacro", goal: str) -> float:
    query = str(goal or "").strip().lower()
    if not query:
        return 1.0
    query_norm = _normalize_goal_text(query)
    macro_goal = _normalize_goal_text(macro.name)
    if query_norm and query_norm == macro_goal:
        return 2.0
    macro_tokens = _goal_tokens(macro.name)
    query_tokens = _goal_tokens(query)
    if not macro_tokens or not query_tokens:
        return 0.0
    return len(macro_tokens & query_tokens) / max(1, len(query_tokens))


def _substitute_value(
    value: Any,
    params: Mapping[str, Any],
    allowed: set[str],
) -> Any:
    if isinstance(value, str):
        matches = _PLACEHOLDER_RE.findall(value)
        for key in matches:
            if key not in allowed:
                raise ValueError(f"Placeholder {{{key}}} is not in flexible_params allowlist")
            if key not in params:
                raise ValueError(f"Missing required flexible parameter {key!r}")
        if len(matches) == 1 and value == f"{{{matches[0]}}}":
            return params[matches[0]]
        return _PLACEHOLDER_RE.sub(lambda m: str(params[m.group(1)]), value)

    if isinstance(value, list):
        return [_substitute_value(item, params, allowed) for item in value]

    if isinstance(value, dict):
        return {k: _substitute_value(v, params, allowed) for k, v in value.items()}

    return copy.deepcopy(value)


def _iter_scalars(value: Any, key: str = "") -> Iterator[tuple[str, str]]:
    """Yield ``(nearest dict key, text)`` for every scalar in a JSON-like value."""
    if isinstance(value, Mapping):
        for child_key, child in value.items():
            yield from _iter_scalars(child, str(child_key))
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _iter_scalars(child, key)
    elif value is not None:
        yield key, str(value)


def _program_placeholders(steps: Sequence[Mapping[str, Any]]) -> set[str]:
    return {
        name
        for step in steps
        for section in (step.get("args"), step.get("expect"))
        for _key, text in _iter_scalars(section)
        for name in _PROGRAM_PLACEHOLDER_RE.findall(text)
    }


def _program_focuses_own_window(steps: Sequence[Mapping[str, Any]]) -> bool:
    """True when no step relies on whichever window is in front at replay start.

    ``window focus`` is the only step that proves the foreground, so it must come
    before the first step that sends input to, or reads, the foreground window.
    """
    for step in steps:
        lane, call_args = resolve_step_call(step["op"], step["args"])
        subop = call_args.get("subop")
        if lane == "window" and subop == "focus" and step.get("when") != "on_prev_fail":
            return True
        if lane in ("act", "point") or (lane == "ui" and subop != "office"):
            return False
    return True


def _program_goal_words(text: str) -> list[str]:
    words = re.findall(r"\w+", str(text or "").casefold())
    return [word for word in words if word not in _PROGRAM_GOAL_FILLERS]


def _program_goal_matches(macro: "WorkflowMacro", goal: str) -> bool:
    """Require the same goal words in the same order.

    No process or selector gate narrows a program, and "from Excel to Word" must
    never replay "from Word to Excel".
    """
    words = _program_goal_words(goal)
    return bool(words) and words == _program_goal_words(macro.name)


def _program_control_fields(step: Mapping[str, Any]) -> list[tuple[str, str]]:
    return [(key, text) for key, text in _iter_scalars(step) if key in _PROGRAM_CONTROL_KEYS]


def _literal_input_rejection(
    lane: str, subop: str, inputs: Mapping[str, Any]
) -> str | None:
    """Return why literal input fields (including inside ``ops[]``) cannot be stored."""
    for literal_arg in _PROGRAM_LITERAL_INPUTS.get((lane, subop), ()):
        literal = inputs.get(literal_arg)
        if literal and not _PROGRAM_PLACEHOLDER_RE.search(str(literal)):
            return f"{lane} {subop} {literal_arg} must come from a {{{{placeholder}}}}"
    nested_ops = inputs.get("ops")
    if isinstance(nested_ops, (list, tuple)):
        for item_index, item in enumerate(nested_ops):
            if isinstance(item, Mapping):
                reason = _literal_input_rejection(lane, subop, item)
                if reason is not None:
                    return f"ops[{item_index}]: {reason}"
    return None


def _open_quote(prefix: str) -> str:
    """Return the quote character that is still open at the end of ``prefix``, or ''."""
    quote = ""
    escaped = False
    previous = " "
    for char in prefix:
        if escaped:
            escaped = False
        elif quote:
            if char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
        elif char == '"' or (char == "'" and (previous.isspace() or previous in ":#(")):
            # An apostrophe inside a word, as in "don't", opens nothing.
            quote = char
        previous = char
    return quote


def _bind_program_value(
    value: Any,
    params: Mapping[str, Any],
    *,
    key: str = "",
    command_text: bool = False,
) -> Any:
    if isinstance(value, dict):
        return {
            child_key: _bind_program_value(
                child, params, key=str(child_key), command_text=command_text
            )
            for child_key, child in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _bind_program_value(child, params, key=key, command_text=command_text)
            for child in value
        ]
    if not isinstance(value, str):
        return copy.deepcopy(value)

    names = _PROGRAM_PLACEHOLDER_RE.findall(value)
    if not names:
        return value
    if key in _PROGRAM_CONTROL_KEYS:
        raise ValueError(f"Control field {key!r} cannot contain placeholders")
    for name in names:
        if name not in params:
            raise ValueError(f"Missing required flexible parameter {name!r}")
    if not command_text and _PROGRAM_PLACEHOLDER_RE.fullmatch(value):
        # A lone placeholder keeps the parameter's type, e.g. a list of Excel rows.
        return copy.deepcopy(params[names[0]])

    def render(match: re.Match[str]) -> str:
        text = str(params[match.group(1)])
        # The command parser straightens smart quotes, so they open and close quotes too.
        quote = _open_quote(value[: match.start()].translate(_SMART)) if command_text else ""
        if not quote:
            return text
        # The command parser unescapes quoted text: keep C:\new from typing a newline.
        return (
            text.translate(_SMART)
            .replace("\\", "\\\\")
            .replace(quote, f"\\{quote}")
            .replace("\r\n", "\\n")
            .replace("\n", "\\n")
            .replace("\r", "\\n")
            .replace("\t", "\\t")
        )

    return _PROGRAM_PLACEHOLDER_RE.sub(render, value)


def bind_program_steps(
    steps: Sequence[Mapping[str, Any]],
    params: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return a copy of program ``steps`` with every ``{{param}}`` in their args bound.

    Raises ``ValueError`` for a missing parameter, for a placeholder in a control
    field and for a parameter value that would add or change a control field.
    The given steps are never mutated.
    """
    supplied = dict(params or {})
    bound_steps: list[dict[str, Any]] = []
    for step in steps:
        bound = copy.deepcopy(dict(step))
        bound["args"] = {
            key: _bind_program_value(
                value,
                supplied,
                key=key,
                command_text=step.get("op") == "act" and key == "lines",
            )
            for key, value in (step.get("args") or {}).items()
        }
        if isinstance(step.get("expect"), Mapping):
            bound["expect"] = _bind_program_value(
                dict(step["expect"]),
                supplied,
                key="expect",
                command_text=False,
            )
        if _program_control_fields(bound) != _program_control_fields(step):
            raise ValueError("Parameters cannot change the control fields of a program step")
        bound_steps.append(bound)
    return bound_steps


def bind_params(
    macro: WorkflowMacro,
    params: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Bind ``params`` into ``macro.steps`` while enforcing ``flexible_params`` immutability.

    - Only keys present in ``macro.flexible_params`` (or step-level
      ``flexible_params``) may be supplied in ``params``.
    - Fixed control steps (``step.get("fixed") is True``) cannot be mutated
      and cannot accept parameter placeholders.
    - Returns a deep-copied list of bound steps without mutating ``macro``.

    Program macros use ``{{param}}`` placeholders; see ``bind_program_steps``.
    """
    supplied = dict(params or {})
    macro_allowed = set(macro.flexible_params)

    # Reject any supplied parameter that is not in the macro's flexible_params allowlist.
    disallowed = set(supplied) - macro_allowed
    if disallowed:
        raise ValueError(
            f"Parameters {sorted(disallowed)} are not in flexible_params allowlist"
        )
    if macro.kind == "program":
        return bind_program_steps(macro.steps, supplied)

    bound_steps: list[dict[str, Any]] = []
    for idx, raw_step in enumerate(macro.steps):
        step = copy.deepcopy(raw_step)
        is_fixed = bool(step.get("fixed", False))
        step_allowed = set(step.get("flexible_params") or [])
        if step_allowed and not step_allowed.issubset(macro_allowed):
            raise ValueError(
                f"Step {idx} flexible_params {sorted(step_allowed - macro_allowed)} "
                "must be a subset of macro.flexible_params"
            )
        effective_allowed = step_allowed if step_allowed else macro_allowed

        if is_fixed:
            # Verify no placeholders exist in fixed control steps.
            serialized = json.dumps(step, sort_keys=True)
            found = _PLACEHOLDER_RE.findall(serialized)
            if found:
                raise ValueError(
                    f"Fixed control step {idx} cannot contain mutable placeholders {found}"
                )
            bound_steps.append(step)
            continue

        bound_step: dict[str, Any] = {}
        for key, val in step.items():
            if key in ("action", "fixed", "flexible_params"):
                # Control verb and metadata are never parameter-substituted.
                bound_step[key] = copy.deepcopy(val)
            else:
                bound_step[key] = _substitute_value(val, supplied, effective_allowed)
        bound_steps.append(bound_step)

    return bound_steps


def _step_succeeded(result: Any) -> bool:
    if isinstance(result, Mapping):
        return bool(result.get("ok", False))
    return bool(result)


def _normalized_lines(lines: Sequence[str]) -> list[str]:
    """Return command lines in the form that decides whether two batches are the same."""
    return [re.sub(r"\s+", " ", line).strip().lower() for line in lines]


def _is_same_quarantined_macro(stored: WorkflowMacro | None, macro: WorkflowMacro) -> bool:
    """True when ``stored`` is the same macro as ``macro``, but already quarantined."""
    return (
        stored is not None
        and stored.lifecycle == "quarantined"
        and stored.kind == macro.kind
        and stored.steps == macro.steps
        and stored.preconditions == macro.preconditions
    )


def _retry_while_locked(file_operation: Callable[[], _T]) -> _T:
    """Run a file operation, waiting briefly while another session holds the file."""
    for _attempt in range(STORE_LOCK_RETRIES):
        try:
            return file_operation()
        except PermissionError:
            time.sleep(STORE_LOCK_RETRY_DELAY_S)
    return file_operation()


class EchoPathStore:
    """JSON-backed macro store that several sessions may share.

    Every change starts from the file's current content and replaces it atomically,
    so a session never writes its old copy over another session's newer macros.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._macros: dict[str, WorkflowMacro] = {}
        # Macros this session changed while the file could not be read or written.
        self._unsaved: set[str] = set()
        self._is_file_readable = True
        self._sync_from_disk()

    def _sync_from_disk(self) -> None:
        """Take over what other sessions saved, keeping this session's unsaved changes.

        A file that cannot be read right now (locked, no permission, I/O error) stays
        untouched. Only a file with invalid content is set aside as ``.corrupt``.
        """
        self._is_file_readable = True
        try:
            raw = _retry_while_locked(self.path.read_bytes)
        except FileNotFoundError:
            return
        except OSError as exc:
            self._is_file_readable = False
            logger.warning("EchoPath store %s cannot be read right now: %s", self.path, exc)
            return
        try:
            stored = self._parse_store(raw)
        except (TypeError, ValueError) as exc:  # ValueError covers invalid JSON and UTF-8.
            self._set_aside_corrupt_file(exc)
            return
        for macro_id in self._unsaved:
            unsaved = self._macros.get(macro_id)
            if unsaved is not None and not _is_same_quarantined_macro(
                stored.get(macro_id), unsaved
            ):
                stored[macro_id] = unsaved
        self._macros = stored

    def _parse_store(self, raw: bytes) -> dict[str, WorkflowMacro]:
        """Return every usable macro; a damaged entry never disables the others."""
        text = raw.decode("utf-8")
        data = json.loads(text) if text.strip() else []
        items = data.get("macros", []) if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise ValueError("the macro list is missing")
        macros: dict[str, WorkflowMacro] = {}
        for index, item in enumerate(items):
            try:
                macro = self._loaded_macro(item)
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning(
                    "Skipped EchoPath macro %d in %s: %s: %s",
                    index,
                    self.path,
                    type(exc).__name__,
                    exc,
                )
                continue
            macros[macro.macro_id] = macro
        return macros

    def _loaded_macro(self, item: Any) -> WorkflowMacro:
        """Parse one stored macro and hold programs to the same rules as a save."""
        if not isinstance(item, Mapping):
            raise TypeError("a macro must be an object")
        macro = WorkflowMacro.from_dict(item)
        if macro.kind == "program":
            macro.steps = self._checked_program(macro.steps)
        elif not all(isinstance(step, Mapping) for step in macro.steps):
            raise TypeError("macro steps must be objects")
        return macro

    def _set_aside_corrupt_file(self, reason: Exception) -> None:
        """Keep the unreadable file as ``.corrupt`` so the next save cannot overwrite it."""
        backup = self.path.with_name(f"{self.path.name}.corrupt")
        try:
            os.replace(self.path, backup)
        except OSError as exc:
            logger.warning(
                "EchoPath store %s is unreadable (%s) and could not be renamed: %s",
                self.path,
                reason,
                exc,
            )
            return
        logger.warning("EchoPath store %s is unreadable (%s); moved to %s", self.path, reason, backup)

    def _save(self, changed_macro_id: str) -> None:
        """Write the macros after a change that started with ``_sync_from_disk``."""
        self._unsaved.add(changed_macro_id)
        if not self._is_file_readable:
            # Writing now could undo another session's quarantine. The next save catches up.
            logger.warning("EchoPath macro %s is not saved yet: %s", changed_macro_id, self.path)
            return
        self._write_store()
        self._unsaved.clear()

    def _write_store(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "macros": [m.to_dict() for m in self._macros.values()],
        }
        encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent),
            prefix=f".{self.path.stem}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(encoded)
            _retry_while_locked(lambda: os.replace(tmp_name, self.path))
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def upsert(self, macro: WorkflowMacro) -> WorkflowMacro:
        """Save ``macro`` and return the stored one.

        The caller's copy may predate a quarantine by this or another session, so saving
        an unchanged macro again never clears one; changed steps or preconditions do.
        """
        self._sync_from_disk()
        stored = self._macros.get(macro.macro_id)
        if stored is not None and _is_same_quarantined_macro(stored, macro):
            return copy.deepcopy(stored)
        return self._put(macro)

    def _put(self, macro: WorkflowMacro) -> WorkflowMacro:
        self._macros[macro.macro_id] = copy.deepcopy(macro)
        self._save(macro.macro_id)
        return copy.deepcopy(macro)

    def get(self, macro_id: str) -> WorkflowMacro | None:
        macro = self._macros.get(macro_id)
        return copy.deepcopy(macro) if macro is not None else None

    def list_macros(self) -> list[WorkflowMacro]:
        return [copy.deepcopy(m) for m in self._macros.values()]

    def match(
        self,
        process_name: str,
        window_title: str,
        ui_elements: Sequence[Mapping[str, Any]] = (),
    ) -> list[WorkflowMacro]:
        """Return non-quarantined macros passing process, title, and UIA selector gates."""
        proc = str(process_name or "").strip().lower()
        matches: list[WorkflowMacro] = []
        for macro in self._macros.values():
            if macro.lifecycle == "quarantined":
                continue
            if macro.process_name and macro.process_name.strip().lower() != proc:
                continue
            if not _preconditions_match(macro.preconditions, window_title, ui_elements):
                continue
            matches.append(copy.deepcopy(macro))

        lifecycle_rank = {"verified": 0, "candidate": 1, "quarantined": 2}
        matches.sort(
            key=lambda m: (lifecycle_rank.get(m.lifecycle, 9), -m.success_count, m.macro_id)
        )
        return matches

    def find_verified_match(
        self,
        *,
        process_name: str,
        window_title: str = "",
        goal: str = "",
        available_ui_ids: set[str] | None = None,
        available_labels: set[str] | None = None,
        available_elements: Sequence[Mapping[str, Any]] | None = None,
    ) -> WorkflowMacro | None:
        """Return the best verified macro matching process, title, goal and live UIA.

        Only macros with lifecycle ``verified`` are eligible. Candidate and
        quarantined macros never match. Empty process names fail closed on both
        the macro and the caller. When live UI elements/ids/labels are supplied,
        required selectors must be present (fail closed otherwise).

        A program macro that focuses its own window matches from any foreground
        process, but only for the same goal words. Act macros win ties.
        """
        proc = str(process_name or "").strip().lower()
        if not proc:
            return None
        matches: list[tuple[float, WorkflowMacro]] = []
        for macro in self._macros.values():
            if macro.lifecycle != "verified":
                continue
            is_program = macro.kind == "program"
            macro_proc = str(macro.process_name or "").strip().lower()
            if (not macro_proc or macro_proc != proc) and not (
                is_program and _program_focuses_own_window(macro.steps)
            ):
                continue
            if not _title_preconditions_match(macro.preconditions, window_title):
                continue
            if not _selector_sets_compatible(
                macro.preconditions,
                available_ui_ids,
                available_labels,
                available_elements,
            ):
                continue
            goal_matches = _program_goal_matches if is_program else _goal_matches
            if not goal_matches(macro, goal):
                continue
            matches.append((_goal_similarity(macro, goal), copy.deepcopy(macro)))

        if not matches:
            return None
        matches.sort(
            key=lambda item: (
                -item[0],
                item[1].kind == "program",
                -item[1].success_count,
                item[1].macro_id,
            )
        )
        # Two matching cross-app programs differ too little to choose between by id.
        if matches[0][1].kind == "program" and sum(
            1 for _, m in matches if m.kind == "program"
        ) > 1:
            return None
        return matches[0][1]

    def find_verified_program_match(
        self,
        goal: str,
        *,
        process_name: str | None = None,
    ) -> WorkflowMacro | None:
        """Return the one verified cross-app program for ``goal``, or None when in doubt.

        The goal needs the program's words in the same order; only filler words may
        differ. Two matching programs differ too little to choose between, so unlike
        ``find_verified_match`` neither success counts nor ids break the tie.

        A program that relies on the window in front at replay start matches only with
        that window's ``process_name``. A program with preconditions never matches here:
        checking them takes the live window, which ``find_verified_match`` receives.
        """
        # Another session may have quarantined a program since the last read.
        self._sync_from_disk()
        proc = str(process_name or "").strip().lower()
        matches: list[WorkflowMacro] = []
        for macro in self._macros.values():
            if macro.kind != "program" or macro.lifecycle != "verified":
                continue
            if not _program_goal_matches(macro, goal):
                continue
            runs_in_process = bool(proc) and macro.process_name.strip().lower() == proc
            if not runs_in_process and not _program_focuses_own_window(macro.steps):
                continue
            matches.append(macro)
        if len(matches) != 1 or matches[0].preconditions:
            return None
        return copy.deepcopy(matches[0])

    def bind_params(
        self,
        macro: WorkflowMacro,
        params: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return bind_params(macro, params)

    def record_outcome(self, macro_id: str, ok: bool) -> WorkflowMacro:
        """Update counts and apply lifecycle promotion / quarantine governance."""
        executed = self._macros.get(macro_id)
        self._sync_from_disk()
        # Another session may have evicted the macro while this one replayed it.
        macro = self._macros.get(macro_id) or executed
        if macro is None:
            raise KeyError(f"Unknown macro_id {macro_id!r}")
        if executed is not None and macro.steps != executed.steps:
            # Another session replaced the steps, so this outcome says nothing about them.
            return copy.deepcopy(macro)
        self._macros[macro_id] = macro
        if ok:
            macro.success_count += 1
            macro.consecutive_failures = 0
            if (
                macro.lifecycle == "candidate"
                and macro.success_count >= PROMOTE_AFTER_SUCCESSES
            ):
                macro.lifecycle = "verified"
        else:
            macro.failure_count += 1
            macro.consecutive_failures += 1
            if (
                macro.consecutive_failures >= QUARANTINE_AFTER_CONSECUTIVE_FAILURES
                and macro.lifecycle != "quarantined"
            ):
                macro.lifecycle = "quarantined"
        self._save(macro_id)
        return copy.deepcopy(macro)

    def _evict_if_full(self) -> None:
        """Keep the store bounded to ``MAX_MACROS`` entries."""
        while len(self._macros) >= MAX_MACROS:
            victim_id = min(
                self._macros,
                key=lambda mid: (
                    0
                    if self._macros[mid].lifecycle == "quarantined"
                    else (1 if self._macros[mid].lifecycle == "candidate" else 2),
                    self._macros[mid].success_count,
                ),
            )
            del self._macros[victim_id]

    @staticmethod
    def _contains_secret(line: str) -> bool:
        return redact_secrets(line) != line or bool(_EXTRA_SECRET_RE.search(line))

    @staticmethod
    def _is_raw_coord_step(line: str) -> bool:
        parsed = parse_line(line)
        if isinstance(parsed, Command):
            has_coords = not parsed.args.keys().isdisjoint(("x", "x1", "points"))
            return parsed.verb in _RAW_COORD_VERBS and has_coords
        return bool(_RAW_COORD_ACTION_RE.match(_clean(line)))

    @staticmethod
    def _is_literal_input_step(line: str) -> bool:
        raw = str(line or "").strip()
        if not raw:
            return False
        try:
            parsed = parse_line(raw)
        except Exception:
            parsed = None
        if isinstance(parsed, Command):
            return str(parsed.verb or "").strip().lower() in _LITERAL_INPUT_VERBS
        if isinstance(parsed, Rejected):
            tokens = str(parsed.raw or "").strip().split(None, 1)
            if tokens:
                verb = tokens[0].lower()
                return VERB_ALIASES.get(verb, verb) in _LITERAL_INPUT_VERBS
            return False
        # Fallback for malformed lines the parser ignores: inspect the cleaned
        # leading verb so a prefixed or aliased literal input cannot slip past.
        cleaned = _clean(raw)
        match = re.match(r"([A-Za-z_]+)\b", cleaned)
        if match:
            verb = match.group(1).lower()
            return VERB_ALIASES.get(verb, verb) in _LITERAL_INPUT_VERBS
        return False

    @staticmethod
    def _parse_selector_tag(raw: str | Mapping[str, Any]) -> dict[str, str] | None:
        if isinstance(raw, Mapping):
            out: dict[str, str] = {}
            for key in ("role", "name", "automation_id"):
                value = str(raw.get(key) or "").strip()
                if value:
                    out[key] = value
            return out or None
        sel = str(raw or "").strip()
        if not sel:
            return None
        if sel.startswith("ui#"):
            return {"automation_id": sel[3:].strip()}
        return {"name": sel}

    def record_verified_batch(
        self,
        *,
        process_name: str,
        window_title: str,
        lines: list[str],
        goal_tag: str = "",
        uia_selectors: list[str | Mapping[str, Any]] | None = None,
        allow_raw_coords: bool = False,
    ) -> WorkflowMacro | None:
        """Auto-record a clean multi-step batch and promote after 2 clean passes.

        A goal has one act macro, and only a pass of the same lines confirms it. Other
        lines for the goal (the next step of a local loop, or a new way to reach it)
        restart a candidate and leave a verified or quarantined macro as it is.
        """
        cleaned = [str(ln or "").strip() for ln in (lines or []) if str(ln or "").strip()]
        if len(cleaned) < 2:
            return None

        for line in cleaned:
            if self._is_literal_input_step(line):
                # Never persist literal typed/clipboard payloads (passwords, PII).
                return None
            if self._contains_secret(line):
                return None
            if not allow_raw_coords and self._is_raw_coord_step(line):
                return None

        proc = str(process_name or "").strip()
        if not proc:
            return None
        proc_norm = proc.lower()
        proc_slug = re.sub(r"[^a-z0-9]+", "_", proc_norm).strip("_") or "app"
        tag = redact_secrets(str(goal_tag or "").strip())
        if tag:
            key_source = tag.lower()
            slug = re.sub(r"[^a-z0-9]+", "_", key_source).strip("_")[:40] or "goal"
        else:
            key_source = "\n".join(_normalized_lines(cleaned))
            slug = "batch"

        digest = hashlib.sha256(f"{proc_norm}|{key_source}".encode("utf-8")).hexdigest()[:10]
        macro_id = f"auto_{proc_slug}_{slug}_{digest}"

        self._sync_from_disk()
        existing = self._macros.get(macro_id)
        if existing is None:
            self._evict_if_full()
        else:
            known_lines = [str(step.get("line") or "") for step in existing.steps]
            if _normalized_lines(known_lines) == _normalized_lines(cleaned):
                return self.record_outcome(macro_id, True)
            if existing.lifecycle != "candidate":
                return None

        preconditions: dict[str, Any] = {}
        title = redact_secrets(str(window_title or "").strip())
        if title:
            preconditions["window_title_substring"] = title
        parsed_selectors = [
            s for s in (self._parse_selector_tag(raw) for raw in (uia_selectors or [])) if s
        ]
        if parsed_selectors:
            preconditions["required_selectors"] = parsed_selectors

        steps = [
            {"action": line.split(None, 1)[0].lower(), "line": line}
            for line in cleaned
        ]
        macro = WorkflowMacro(
            macro_id=macro_id,
            name=tag or f"{proc or 'Desktop'} ({len(cleaned)} steps)",
            process_name=proc,
            preconditions=preconditions,
            steps=steps,
            lifecycle="candidate",
        )
        self._put(macro)
        return self.record_outcome(macro.macro_id, True)

    def _program_line_rejection(self, line: str) -> str | None:
        cleaned = _clean(line)
        if _PROGRAM_PLACEHOLDER_RE.match(cleaned):
            return "the command verb cannot be a {{placeholder}}"
        parsed = parse_line(cleaned)
        if self._is_raw_coord_step(cleaned):
            return "raw screen coordinates need a semantic target or a {{placeholder}}"
        if self._is_literal_input_step(line):
            text = str(parsed.args["text"]) if isinstance(parsed, Command) else cleaned
            if not _PROGRAM_PLACEHOLDER_RE.search(text):
                return "typed or clipboard text must come from a {{placeholder}}"
        return None

    def _program_step_rejection(self, step: Mapping[str, Any]) -> str | None:
        """Return why a program step must not be persisted, without echoing its data."""
        for key, text in _iter_scalars(step):
            if key in _PROGRAM_CONTROL_KEYS and _PROGRAM_PLACEHOLDER_RE.search(text):
                return f"control field {key!r} cannot use a {{{{placeholder}}}}"
            if _PROGRAM_PLACEHOLDER_RE.fullmatch(text.strip()):
                continue
            if self._contains_secret(text) or self._contains_secret(f"{key}={text}"):
                return "it contains a secret; pass it as a {{placeholder}}"

        lane, call_args = resolve_step_call(step["op"], step["args"])
        subop = str(call_args.get("subop") or "")
        if lane == "ui" and subop in ("macro", "plan"):
            return "a program macro cannot nest macro or plan steps"
        if lane == "window" and subop in ("focus", "launch") and (
            step["on_fail"] == "skip" or step.get("when") == "on_prev_fail"
        ):
            return "window focus/launch must not use on_fail='skip' or when='on_prev_fail'"
        if lane == "browser" and subop == "eval":
            return "a program macro cannot store browser eval scripts"
        if lane == "act":
            lines = call_args.get("lines")
            if (
                not isinstance(lines, list)
                or not lines
                or not all(isinstance(line, str) for line in lines)
            ):
                return "act lines must be a non-empty list of command strings"
            for line in lines:
                reason = self._program_line_rejection(line)
                if reason is not None:
                    return reason
        inputs = (call_args.get("params") or {}) if subop == "office" else call_args
        if not isinstance(inputs, Mapping):
            return "office params must be an object"
        if lane == "ui" and subop == "office" and "ops" in inputs:
            nested_ops = inputs.get("ops")
            if not isinstance(nested_ops, (list, tuple)):
                return "office_batch ops must be a list of operation objects"
            for item_index, item in enumerate(nested_ops):
                if not isinstance(item, Mapping):
                    return f"ops[{item_index}]: each batch op must be an object"
        return _literal_input_rejection(lane, subop, inputs)

    def _checked_program(self, steps: Any) -> list[dict[str, Any]]:
        """Return the normalized program steps, or raise ``ValueError`` if any is unsafe."""
        program = validate_program_steps(copy.deepcopy(steps))
        if not program:
            raise ValueError("a program macro needs at least one step")
        for index, step in enumerate(program):
            reason = self._program_step_rejection(step)
            if reason is not None:
                raise ValueError(f"step {index} is not allowed: {reason}")
        return program

    def save_program(
        self,
        *,
        name: str,
        steps: Any,
        macro_id: str = "",
        process_name: str = "",
        preconditions: Mapping[str, Any] | None = None,
        flexible_params: Sequence[str] | None = None,
    ) -> WorkflowMacro:
        """Persist a cross-app ``freefall_run`` program as a candidate macro.

        Raises ``ValueError`` rather than storing secrets, literal typed text,
        raw click coordinates or nested macros. Saving an identical program again
        keeps its lifecycle, so a re-save cannot clear a quarantine.
        """
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("a program macro needs a name or goal")
        program = self._checked_program(steps)

        placeholders = _program_placeholders(program)
        allowed = (
            sorted(placeholders)
            if flexible_params is None
            else [str(param) for param in flexible_params]
        )
        undeclared = placeholders - set(allowed)
        if undeclared:
            raise ValueError(f"placeholders {sorted(undeclared)} are not in flexible_params")

        slug = re.sub(r"[^a-z0-9]+", "_", clean_name.lower()).strip("_")[:40] or "program"
        digest = hashlib.sha256(clean_name.lower().encode("utf-8")).hexdigest()[:10]
        macro = WorkflowMacro(
            macro_id=str(macro_id or "").strip() or f"prog_{slug}_{digest}",
            name=clean_name,
            process_name=str(process_name or "").strip(),
            preconditions=copy.deepcopy(dict(preconditions or {})),
            steps=program,
            flexible_params=allowed,
            kind="program",
        )
        metadata = [macro.macro_id, macro.name, macro.process_name, macro.preconditions]
        if any(self._contains_secret(text) for _key, text in _iter_scalars(metadata)):
            raise ValueError("the macro name or preconditions contain a secret")

        self._sync_from_disk()
        existing = self._macros.get(macro.macro_id)
        if existing is None:
            self._evict_if_full()
        elif (
            existing.kind == "program"
            and existing.steps == macro.steps
            and existing.preconditions == macro.preconditions
        ):
            macro.lifecycle = existing.lifecycle
            macro.success_count = existing.success_count
            macro.failure_count = existing.failure_count
            macro.consecutive_failures = existing.consecutive_failures
        return self._put(macro)


async def replay_program_macro(
    macro: WorkflowMacro,
    session: "Session",
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Bind ``params`` and replay a program macro through ``run_program``.

    Returns the ``run_program`` result plus ``macro_id``. The caller records the
    outcome, because only it knows the visual verifier's verdict.
    """
    if macro.kind != "program":
        raise ValueError(f"Macro {macro.macro_id!r} is not a program macro")
    if macro.lifecycle == "quarantined":
        return {
            "ok": False,
            "macro_id": macro.macro_id,
            "code": "macro_quarantined",
            "error": f"Macro {macro.macro_id!r} is quarantined",
            "completed_steps": 0,
            "results": [],
            "llm_calls": 0,
        }
    steps = bind_params(macro, params)
    for step in steps:
        if step["op"] == "act":
            # Bound values must not be re-learned as a literal act macro.
            step["args"]["_skip_echopath_record"] = True
    outcome = await run_program(session, steps)
    return {**outcome, "macro_id": macro.macro_id, "llm_calls": 0}


def replay_macro(
    macro: WorkflowMacro,
    params: Mapping[str, Any] | None,
    executor_fn: Callable[[dict[str, Any]], Any],
    repair_fn: Callable[[dict[str, Any], Any, int], Any] | None = None,
    store: EchoPathStore | None = None,
) -> dict[str, Any]:
    """Deterministically replay a compiled ``WorkflowMacro`` with 0 LLM calls.

    If a step fails and ``repair_fn`` is provided, invokes ``repair_fn`` at most
    once for that step and retries execution once. Aborts on failure and records
    the outcome in ``store`` (if provided) or updates ``macro`` counts.
    """
    if macro.lifecycle == "quarantined":
        return {
            "ok": False,
            "macro_id": macro.macro_id,
            "code": "macro_quarantined",
            "error": f"Macro {macro.macro_id!r} is quarantined",
            "steps_executed": 0,
            "repairs_used": 0,
            "llm_calls": 0,
        }

    bound_steps = bind_params(macro, params)
    repairs_used = 0

    for idx, step in enumerate(bound_steps):
        result = executor_fn(step)
        if _step_succeeded(result):
            continue

        repaired = False
        if repair_fn is not None:
            repairs_used += 1
            repair_out = repair_fn(step, result, idx)
            if isinstance(repair_out, Mapping):
                repaired_step = dict(repair_out)
                result = executor_fn(repaired_step)
                repaired = _step_succeeded(result)
            elif repair_out:
                result = executor_fn(step)
                repaired = _step_succeeded(result)

        if not repaired:
            if store is not None:
                updated = store.record_outcome(macro.macro_id, False)
                macro.lifecycle = updated.lifecycle
                macro.success_count = updated.success_count
                macro.failure_count = updated.failure_count
                macro.consecutive_failures = updated.consecutive_failures
            else:
                macro.failure_count += 1
                macro.consecutive_failures += 1
                if macro.consecutive_failures >= QUARANTINE_AFTER_CONSECUTIVE_FAILURES:
                    macro.lifecycle = "quarantined"
            return {
                "ok": False,
                "macro_id": macro.macro_id,
                "code": "step_failed",
                "failed_step": idx,
                "steps_executed": idx + 1,
                "repairs_used": repairs_used,
                "llm_calls": 0,
                "last_result": result,
            }

    if store is not None:
        updated = store.record_outcome(macro.macro_id, True)
        macro.lifecycle = updated.lifecycle
        macro.success_count = updated.success_count
        macro.failure_count = updated.failure_count
        macro.consecutive_failures = updated.consecutive_failures
    else:
        macro.success_count += 1
        macro.consecutive_failures = 0
        if macro.lifecycle == "candidate" and macro.success_count >= PROMOTE_AFTER_SUCCESSES:
            macro.lifecycle = "verified"

    return {
        "ok": True,
        "macro_id": macro.macro_id,
        "steps_executed": len(bound_steps),
        "repairs_used": repairs_used,
        "llm_calls": 0,
    }
