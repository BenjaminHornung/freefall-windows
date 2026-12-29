"""Local text-only Micro-Planner client backed by llama.cpp (`batch_grammar.gbnf`).

Converts `[Active Window]`, `[ui_epoch]`, `[Compressed A11y Tree]`, and
`[Task Goal]` into a strictly grounded Freefall DSL batch, a `done` proposal
(the caller still has to verify it) or a fail-closed `escalate_cloud`
decision. Plain HTTP is accepted only for loopback endpoints; remote
endpoints must use `https://`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from ..platforms import resolve_platform
from ..point.dexter import is_loopback

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 10.0
DEFAULT_MIN_CONFIDENCE = 0.75
DEFAULT_MAX_TOKENS = 160
MAX_BATCH_LINES = 32

SYSTEM_PROMPT = (
    "You are Freefall Micro-Planner, a universal, language-agnostic Windows desktop action planner. "
    "Given a Compressed A11y Tree, Active Window, ui_epoch, and Task Goal in any language, "
    "respond ONLY with valid JSON: either "
    '{"action": "batch", "lines": ["<freefall-dsl-line>", ...], "confidence": 0.0..1.0} '
    "using ONLY grounded UI-IDs/labels present in the input (or ocr:/pt:/key/type/scroll/wait/focus/clipboard/expect), "
    'or {"action": "escalate_cloud", "reason": "..."} when the target is missing, '
    "the task requires visual-only reasoning, ui_epoch/modal state conflicts, or destructive confirmation is needed."
)


def system_prompt_for_platform(platform_hint: str | None = None) -> str:
    """Return the micro-planner system prompt tailored to the target OS.

    Defaults to the exact Windows wording when ``platform_hint`` is ``None`` so
    existing model prompts and tests stay byte-identical.
    """
    if platform_hint is None:
        return SYSTEM_PROMPT
    info = resolve_platform(platform_hint)
    if info.os_name == "windows":
        return SYSTEM_PROMPT
    label = "macOS" if info.os_name == "macos" else "Linux"
    return SYSTEM_PROMPT.replace("Windows desktop", f"{label} desktop", 1)

VALID_DSL_VERBS: frozenset[str] = frozenset({
    "click",
    "double_click",
    "double",
    "right_click",
    "type",
    "press",
    "key",
    "hold",
    "release",
    "scroll",
    "wait",
    "wait_settle",
    "focus",
    "clipboard",
    "expect",
    "move",
    "drag",
    "point",
})

_QUOTED_LABEL_RE = re.compile(r"""'[^']*'|"[^"]*""" + '"')
_QUOTED_TITLE_RE = re.compile(r"'(?P<sq>[^']*)'|\"(?P<dq>[^\"]*)\"")
_A11Y_ID_RE = re.compile(r"#([a-zA-Z0-9_-]+)")
_DSL_UI_REF_RE = re.compile(r"\bui#([a-zA-Z0-9_-]+)")
_RISKY_GOAL_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:delete|remove|erase|wipe|format|destroy|uninstall|drop\s+table|rm\s+-rf|"
    r"loeschen|löschen|entfernen|formatieren|deinstallieren|"
    r"email|e-mail|mail|send|senden|publish|veroeffentlichen|veröffentlichen|"
    r"submit|abschicken|absenden|"
    r"invoice|invoices|rechnung|rechnungen|pay|payment|bezahlen|ueberweisen|überweisen|"
    r"purchase|kaufen|checkout|bestellen|"
    r"password|passwort|credential|credentials|secret|token|sudo|regedit)\b"
    r")"
)
MAX_PROMPT_TREE_CHARS = 3200
MAX_PROMPT_TITLE_CHARS = 60


def check_risky_goal_for_microplanner(task_goal: str) -> str | None:
    """Return a non-empty matched token when a goal must escalate to cloud before local planning.

    Small local micro-planners (1.7B) can be overconfident on destructive,
    financial, credential, or external-communication intents. Escalating
    deterministically before HTTP inference keeps local fast-loops fail-closed.
    """
    text = str(task_goal or "").strip()
    if not text:
        return None
    match = _RISKY_GOAL_RE.search(text)
    if match is None:
        return None
    return match.group(0).lower()


@dataclass(frozen=True)
class MicroPlanResult:
    """Validated result from the local micro-planner (or fail-closed escalation)."""

    action: str
    lines: list[str] = field(default_factory=list)
    confidence: float = 0.0
    reason: str = ""
    available: bool = True
    ms: float = 0.0


def check_microplanner_url(url: str) -> str:
    """Validate micro-planner endpoint URL (cleartext HTTP restricted to loopback)."""
    raw = str(url or "").strip().rstrip("/")
    if not raw:
        raise ValueError("empty microplanner url")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise ValueError(
            f"microplanner url must not contain whitespace or control characters: {url!r}"
        )
    try:
        parsed = urlparse(raw)
    except ValueError:
        raise ValueError("invalid microplanner url") from None
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("microplanner url must not carry a user or password")
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"invalid microplanner url scheme {parsed.scheme or 'none'!r}")
    if scheme == "http" and not is_loopback(parsed.hostname.lower()):
        raise ValueError("non-loopback microplanner url must use https://")
    return raw


def format_microplanner_prompt(
    active_window: str,
    ui_epoch: int,
    a11y_tree: str,
    task_goal: str,
    *,
    platform_hint: str | None = None,
) -> str:
    """Format the exact prompt layout trained by Colab Notebook #2."""
    prefix = ""
    if platform_hint is not None:
        info = resolve_platform(platform_hint)
        if info.os_name != "windows":
            prefix = f"[Platform]: {info.os_name}\n"
    return (
        f"{prefix}"
        f"[Active Window]: {active_window}\n"
        f"[ui_epoch]: {ui_epoch}\n"
        f"[Compressed A11y Tree]\n{(a11y_tree or '').strip()}\n"
        f"[Task Goal]\n{(task_goal or '').strip()}"
    )


def _trim_long_quoted_titles(line: str, *, max_title_chars: int = MAX_PROMPT_TITLE_CHARS) -> str:
    """Truncate quoted labels > ``max_title_chars`` while leaving `<role>#<id>` tokens intact."""

    def _replace(match: re.Match[str]) -> str:
        single = match.group("sq")
        quote = "'" if single is not None else '"'
        content = single if single is not None else (match.group("dq") or "")
        if len(content) <= max_title_chars:
            return match.group(0)
        if max_title_chars <= 3:
            return f"{quote}{content[:max_title_chars]}{quote}"
        trimmed = content[: max_title_chars - 3].rstrip() + "..."
        return f"{quote}{trimmed}{quote}"

    return _QUOTED_TITLE_RE.sub(_replace, line)


def compact_a11y_for_planner(a11y_tree: str, *, max_chars: int = MAX_PROMPT_TREE_CHARS) -> str:
    """Bound a compressed A11y tree for fast Intel Arc prefill / KV-cache reuse.

    Keeps `<role>#<id>` tokens intact, trims quoted titles longer than 60 chars,
    drops duplicate blank lines, and stops adding whole lines once ``max_chars``
    is reached so token boundaries are never cut mid-line.
    """
    try:
        limit = int(max_chars)
    except (TypeError, ValueError):
        limit = MAX_PROMPT_TREE_CHARS
    if limit <= 0:
        return ""
    raw = str(a11y_tree or "")
    if not raw.strip():
        return ""

    normalized: list[str] = []
    prev_blank = False
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            if not normalized or prev_blank:
                continue
            normalized.append("")
            prev_blank = True
            continue
        prev_blank = False
        normalized.append(_trim_long_quoted_titles(line))
    while normalized and normalized[-1] == "":
        normalized.pop()

    kept: list[str] = []
    used = 0
    for line in normalized:
        added = len(line) + (1 if kept else 0)
        if used + added > limit:
            break
        kept.append(line)
        used += added
    return "\n".join(kept)


def extract_allowed_ui_ids(a11y_tree: str) -> set[str]:
    """Extract `#<id>` tokens from compressed A11y tree lines (e.g. `button#e12`, `ui#e12`)."""
    if not a11y_tree:
        return set()
    stripped = _QUOTED_LABEL_RE.sub(" ", a11y_tree)
    return set(_A11Y_ID_RE.findall(stripped))


def _escalate(reason: str, *, confidence: float = 0.0) -> MicroPlanResult:
    return MicroPlanResult(
        action="escalate_cloud",
        lines=[],
        confidence=confidence,
        reason=reason,
    )


def _finite_confidence(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        conf = float(value)
    except OverflowError:
        return None
    return conf if math.isfinite(conf) else None


def _validate_done_output(
    data: dict[str, Any], *, min_confidence: float, confidence_required: bool
) -> MicroPlanResult:
    """Validate a `done` proposal; an optional `confidence` stays 0.0 when not reported."""
    if data.get("lines") not in (None, []):
        # Claiming completion while still proposing actions is contradictory.
        return _escalate("parse_error")
    conf = 0.0
    if "confidence" in data:
        reported = _finite_confidence(data["confidence"])
        if reported is None or reported < 0.0 or reported > 1.0:
            return _escalate("parse_error")
        if reported < min_confidence:
            return _escalate("low_confidence", confidence=reported)
        conf = reported
    elif confidence_required:
        return _escalate("low_confidence")
    return MicroPlanResult(
        action="done",
        lines=[],
        confidence=conf,
        reason=str(data.get("reason") or "").strip(),
    )


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"non-standard JSON constant: {value}")


def validate_microplanner_output(
    raw_text: str,
    *,
    a11y_tree: str,
    min_confidence: float | None = None,
    default_min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> MicroPlanResult:
    """Strictly validate micro-planner JSON output and UI-ID grounding; fail closed on any anomaly.

    `min_confidence` is the threshold the caller asked for: a `done` proposal
    must then report a confidence that meets it. Without one,
    `default_min_confidence` applies and `done` may omit its confidence.
    """
    min_conf_num = _finite_confidence(
        default_min_confidence if min_confidence is None else min_confidence
    )
    if min_conf_num is None or min_conf_num < 0.0 or min_conf_num > 1.0:
        return _escalate("parse_error")
    text = str(raw_text or "").strip()
    if not text:
        return _escalate("parse_error")
    try:
        data = json.loads(text, parse_constant=_reject_json_constant)
    except Exception:
        return _escalate("parse_error")

    if not isinstance(data, dict):
        return _escalate("parse_error")

    action = data.get("action")
    if action == "escalate_cloud":
        reason = str(data.get("reason") or "escalate_cloud").strip() or "escalate_cloud"
        return _escalate(reason)

    if action == "done":
        return _validate_done_output(
            data,
            min_confidence=min_conf_num,
            confidence_required=min_confidence is not None,
        )

    if action != "batch":
        return _escalate("parse_error")

    raw_lines = data.get("lines")
    if (
        not isinstance(raw_lines, list)
        or not raw_lines
        or len(raw_lines) > MAX_BATCH_LINES
    ):
        return _escalate("parse_error")

    cleaned_lines: list[str] = []
    for item in raw_lines:
        if not isinstance(item, str):
            return _escalate("parse_error")
        line = item.strip()
        if not line:
            return _escalate("parse_error")
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in line):
            return _escalate("parse_error")
        parts = line.split(None, 1)
        verb = parts[0]
        if verb not in VALID_DSL_VERBS or (verb != "wait_settle" and len(parts) < 2):
            return _escalate(f"invalid_dsl_verb:{verb}")
        cleaned_lines.append(line)

    allowed_ids = extract_allowed_ui_ids(a11y_tree)
    for line in cleaned_lines:
        for ui_id in _DSL_UI_REF_RE.findall(line):
            if ui_id not in allowed_ids:
                return _escalate(f"hallucinated_ui_id:{ui_id}")

    raw_conf = data.get("confidence")
    conf = _finite_confidence(raw_conf)
    if conf is None or conf < 0.0 or conf > 1.0:
        return _escalate("parse_error")

    if conf < min_conf_num:
        return _escalate("low_confidence", confidence=conf)

    return MicroPlanResult(
        action="batch",
        lines=cleaned_lines,
        confidence=conf,
        reason="",
    )


def _extract_response_text(body: Any) -> str:
    if not isinstance(body, dict):
        return ""
    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            msg = first.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                return msg["content"]
            if isinstance(first.get("text"), str):
                return first["text"]
    if isinstance(body.get("content"), str):
        return body["content"]
    return ""


class MicroPlannerClient:
    """Async client for a local `llama-server` micro-planner using GBNF constrained decoding."""

    def __init__(
        self,
        url: str,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        grammar_path: Path | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.url = check_microplanner_url(url)
        self.timeout_s = float(timeout_s)
        self.min_confidence = float(min_confidence)
        self.max_tokens = int(max_tokens)
        self._client = client
        self._owns_client = client is None
        self._loop: asyncio.AbstractEventLoop | None = None

        resolved_grammar = grammar_path or Path(__file__).with_name("batch_grammar.gbnf")
        self._grammar_text = resolved_grammar.read_text(encoding="utf-8")

    def _http(self) -> httpx.AsyncClient:
        if not self._owns_client:
            assert self._client is not None
            return self._client
        loop = asyncio.get_running_loop()
        if self._client is None or self._loop is not loop:
            # httpx pools connections per event loop; never reuse a client across loops.
            self._client = httpx.AsyncClient(timeout=self.timeout_s, trust_env=False)
            self._loop = loop
        return self._client

    async def close(self) -> None:
        if self._owns_client and self._client is not None:
            client = self._client
            self._client = None
            self._loop = None
            try:
                await client.aclose()
            except Exception:
                pass

    async def health(self) -> bool:
        try:
            resp = await self._http().get(
                f"{self.url}/health",
                timeout=min(1.5, self.timeout_s),
            )
            return resp.status_code == 200
        except Exception as exc:
            log.debug("microplanner health request failed: %s", type(exc).__name__)
            return False

    async def plan(
        self,
        *,
        active_window: str,
        ui_epoch: int,
        a11y_tree: str,
        task_goal: str,
        min_confidence: float | None = None,
    ) -> MicroPlanResult:
        """Request a grounded DSL batch, `done` proposal or cloud escalation.

        `min_confidence` overrides the client default for this call only.
        """
        started = time.perf_counter()

        def _elapsed_ms() -> float:
            return round((time.perf_counter() - started) * 1000.0, 1)

        risky_token = check_risky_goal_for_microplanner(task_goal)
        if risky_token is not None:
            return MicroPlanResult(
                action="escalate_cloud",
                lines=[],
                confidence=0.0,
                reason=f"risky_goal:{risky_token}",
                available=True,
                ms=_elapsed_ms(),
            )

        compacted_tree = compact_a11y_for_planner(a11y_tree)
        user_prompt = format_microplanner_prompt(active_window, ui_epoch, compacted_tree, task_goal)
        chat_payload = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "grammar": self._grammar_text,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }

        try:
            resp = await self._http().post(
                f"{self.url}/v1/chat/completions",
                json=chat_payload,
                timeout=self.timeout_s,
            )
            if resp.status_code in (404, 501):
                completion_payload = {
                    "prompt": f"{SYSTEM_PROMPT}\n\n{user_prompt}\n",
                    "grammar": self._grammar_text,
                    "temperature": 0.0,
                    "n_predict": self.max_tokens,
                }
                resp = await self._http().post(
                    f"{self.url}/completion",
                    json=completion_payload,
                    timeout=self.timeout_s,
                )

            elapsed_ms = _elapsed_ms()
            if resp.status_code != 200:
                log.debug("microplanner answered HTTP %s", resp.status_code)
                return MicroPlanResult(
                    action="escalate_cloud",
                    lines=[],
                    confidence=0.0,
                    reason=f"http_{resp.status_code}",
                    available=False,
                    ms=elapsed_ms,
                )

            try:
                body = resp.json()
            except Exception:
                return MicroPlanResult(
                    action="escalate_cloud",
                    lines=[],
                    confidence=0.0,
                    reason="parse_error",
                    available=True,
                    ms=elapsed_ms,
                )

            raw_text = _extract_response_text(body)
            result = validate_microplanner_output(
                raw_text,
                a11y_tree=compacted_tree,
                min_confidence=min_confidence,
                default_min_confidence=self.min_confidence,
            )
            return replace(result, available=True, ms=elapsed_ms)

        except httpx.TimeoutException:
            return MicroPlanResult(
                action="escalate_cloud",
                lines=[],
                confidence=0.0,
                reason="timeout",
                available=False,
                ms=_elapsed_ms(),
            )
        except Exception as exc:
            log.debug("microplanner request failed: %s", type(exc).__name__)
            return MicroPlanResult(
                action="escalate_cloud",
                lines=[],
                confidence=0.0,
                reason="offline",
                available=False,
                ms=_elapsed_ms(),
            )


def microplanner_from_env(url: str | None = None) -> MicroPlannerClient | None:
    """Create a `MicroPlannerClient` from `FREEFALL_MICROPLANNER_URL` if configured and safe."""
    resolved = str(url or os.environ.get("FREEFALL_MICROPLANNER_URL") or "").strip()
    if not resolved:
        return None

    min_conf = DEFAULT_MIN_CONFIDENCE
    raw_conf = str(os.environ.get("FREEFALL_MICROPLANNER_MIN_CONFIDENCE") or "").strip()
    if raw_conf:
        try:
            parsed_conf = float(raw_conf)
            if math.isfinite(parsed_conf) and 0.0 <= parsed_conf <= 1.0:
                min_conf = parsed_conf
            else:
                log.warning("ignoring out-of-range FREEFALL_MICROPLANNER_MIN_CONFIDENCE: %r", raw_conf)
        except ValueError:
            log.warning("ignoring invalid FREEFALL_MICROPLANNER_MIN_CONFIDENCE: %r", raw_conf)

    try:
        return MicroPlannerClient(resolved, min_confidence=min_conf)
    except ValueError as exc:
        log.warning("ignoring invalid FREEFALL_MICROPLANNER_URL: %s", exc)
        return None
