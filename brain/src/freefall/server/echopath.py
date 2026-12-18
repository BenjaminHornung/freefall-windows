"""EchoPath Compiled Workflow Replay (arXiv:2609.16635) + Terminator selector matching.

Provides deterministic, zero-LLM-call replay of compiled UI workflow macros
with strict precondition / UIA selector gating, immutable fixed control steps,
bounded single-attempt local repair per failed step, and lifecycle governance
(candidate -> verified after 2 clean passes; auto-quarantined after 2
consecutive failures).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from freefall.commands import VERB_ALIASES, Command, Rejected, _clean, parse_line
from freefall.server.trace_export import redact_secrets

LifecycleState = Literal["candidate", "verified", "quarantined"]

_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_RAW_COORD_ACTION_RE = re.compile(
    r"^(?:click|left_click|right_click|double_click|middle_click|move|hover|drag)\s+\d+(?:\s+\d+)+\b",
    re.IGNORECASE,
)
_EXTRA_SECRET_RE = re.compile(
    r"(?i)(?:\bBearer\s+|\bsk-[A-Za-z0-9_\-]{6,}|\bpassword\s*=)"
)
_LITERAL_INPUT_VERBS: frozenset[str] = frozenset({"type", "clipboard", "write"})
_GOAL_STOPWORDS: frozenset[str] = frozenset(
    {"a", "an", "and", "for", "in", "of", "on", "or", "please", "the", "then", "to", "with"}
)

PROMOTE_AFTER_SUCCESSES = 2
QUARANTINE_AFTER_CONSECUTIVE_FAILURES = 2
MAX_MACROS = 200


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
    """
    supplied = dict(params or {})
    macro_allowed = set(macro.flexible_params)

    # Reject any supplied parameter that is not in the macro's flexible_params allowlist.
    disallowed = set(supplied) - macro_allowed
    if disallowed:
        raise ValueError(
            f"Parameters {sorted(disallowed)} are not in flexible_params allowlist"
        )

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


class EchoPathStore:
    """Atomic JSON-backed store for EchoPath compiled workflow macros."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._macros: dict[str, WorkflowMacro] = {}
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        raw = self.path.read_text(encoding="utf-8")
        if not raw.strip():
            self._macros = {}
            return
        data = json.loads(raw)
        items = data.get("macros", []) if isinstance(data, dict) else data
        self._macros = {}
        for item in items:
            macro = WorkflowMacro.from_dict(item)
            self._macros[macro.macro_id] = macro

    def _save(self) -> None:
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
            os.replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def upsert(self, macro: WorkflowMacro) -> WorkflowMacro:
        self._macros[macro.macro_id] = copy.deepcopy(macro)
        self._save()
        return self.get(macro.macro_id)  # type: ignore[return-value]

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
        """
        proc = str(process_name or "").strip().lower()
        if not proc:
            return None
        matches: list[tuple[float, WorkflowMacro]] = []
        for macro in self._macros.values():
            if macro.lifecycle != "verified":
                continue
            macro_proc = str(macro.process_name or "").strip().lower()
            if not macro_proc or macro_proc != proc:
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
            if not _goal_matches(macro, goal):
                continue
            matches.append((_goal_similarity(macro, goal), copy.deepcopy(macro)))

        if not matches:
            return None
        matches.sort(key=lambda item: (-item[0], -item[1].success_count, item[1].macro_id))
        return matches[0][1]

    def bind_params(
        self,
        macro: WorkflowMacro,
        params: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return bind_params(macro, params)

    def record_outcome(self, macro_id: str, ok: bool) -> WorkflowMacro:
        """Update counts and apply lifecycle promotion / quarantine governance."""
        if macro_id not in self._macros:
            raise KeyError(f"Unknown macro_id {macro_id!r}")
        macro = self._macros[macro_id]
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
        self._save()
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
        return bool(_RAW_COORD_ACTION_RE.match(line))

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
        """Auto-record a clean multi-step batch and promote after 2 clean passes."""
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
            key_source = "\n".join(re.sub(r"\s+", " ", ln).lower() for ln in cleaned)
            slug = "batch"

        digest = hashlib.sha256(f"{proc_norm}|{key_source}".encode("utf-8")).hexdigest()[:10]
        macro_id = f"auto_{proc_slug}_{slug}_{digest}"

        if macro_id in self._macros:
            return self.record_outcome(macro_id, True)

        self._evict_if_full()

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
        self.upsert(macro)
        return self.record_outcome(macro.macro_id, True)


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
