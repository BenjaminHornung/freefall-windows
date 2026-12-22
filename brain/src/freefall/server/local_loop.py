"""Local Micro-Planner Fast-Loop (Intel Arc Micro-Planner v4 + Holo v2 + d1-2B + CANDID + LocalLSTC).

Runs multi-step Windows desktop sub-tasks completely locally at ~1-2 s/step with zero
cloud LLM roundtrips until a local visual completion assertion passes, `max_steps`
completes, or a fail-closed guard (`escalate_cloud`, CANDID stagnation, safety deny,
or user pause/interrupt) hands control back to the cloud orchestrator.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import math
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from .candid_control import ActionStateTracker, LocalLstcState, UnanimousDoneGate
from .local_fast_router import click_goal_label, try_fast_route

MIN_LOOP_STEPS = 1
MAX_LOOP_STEPS = 10

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoopUiSnapshot:
    """Compact live UI snapshot consumed by one local micro-planner iteration."""

    ui_epoch: int
    active_window: str
    a11y_tree: str
    a11y_digest: str
    process_name: str = ""

    def state_tuple(self) -> tuple[str, str, str]:
        """Return `(window_title, a11y_digest, ui_epoch)` for CANDID `ActionStateTracker`."""
        return (self.active_window, self.a11y_digest, str(self.ui_epoch))


def _digest_a11y_tree(a11y_tree: str) -> str:
    return hashlib.sha256(str(a11y_tree or "").encode("utf-8")).hexdigest()[:16]


def _batch_signature(lines: list[str]) -> str:
    return " ; ".join(" ".join(str(line or "").strip().split()) for line in lines if str(line or "").strip())


_LEDGER_TYPE_VALUE_RE = re.compile(
    r'(?i)(\btype\s+(?:ui(?:#[\w.-]+|:"[^"]*")\s+)?)"[^"]*"'
)
_LEDGER_SECRET_RE = re.compile(
    r"(?i)(\b(?:password|passwort|secret|token)\s*[:=]\s*)\S+"
)


def _ledger_safe_text(value: Any, max_len: int) -> str:
    """Collapse and bound ledger text while masking typed/secret values."""
    text = str(value or "")
    if not text:
        return ""
    text = _LEDGER_TYPE_VALUE_RE.sub(r'\1"***"', text)
    text = _LEDGER_SECRET_RE.sub(r"\1***", text)
    text = " ".join(text.split())
    if len(text) <= max_len:
        return text
    return text[: max(0, max_len - 3)] + "..."


def _coerce_snapshot(raw: Any) -> LoopUiSnapshot:
    if isinstance(raw, LoopUiSnapshot):
        return raw
    if isinstance(raw, dict):
        ui_epoch = int(raw.get("ui_epoch", 0) or 0)
        active_window = str(raw.get("active_window") or "").strip()
        a11y_tree = str(raw.get("a11y_tree") or "")
        digest = str(raw.get("a11y_digest") or "").strip() or _digest_a11y_tree(a11y_tree)
        process_name = str(raw.get("process_name") or raw.get("exe") or "").strip()
        return LoopUiSnapshot(
            ui_epoch=ui_epoch,
            active_window=active_window,
            a11y_tree=a11y_tree,
            a11y_digest=digest,
            process_name=process_name,
        )
    raise TypeError(f"unsupported micro-planner snapshot type: {type(raw).__name__}")


def _validate_max_steps(max_steps: int) -> int:
    if isinstance(max_steps, bool) or not isinstance(max_steps, int):
        raise ValueError("max_steps must be an integer between 1 and 10")
    return max(MIN_LOOP_STEPS, min(MAX_LOOP_STEPS, max_steps))


def _validate_stagnation_limit(stagnation_limit: int) -> int:
    if isinstance(stagnation_limit, bool) or not isinstance(stagnation_limit, int) or stagnation_limit < 1:
        raise ValueError("stagnation_limit must be an integer >= 1")
    return stagnation_limit


def _validate_min_confidence(min_confidence: float | None) -> float | None:
    if min_confidence is None:
        return None
    if isinstance(min_confidence, bool) or not isinstance(min_confidence, (int, float)):
        raise ValueError("min_confidence must be a number between 0.0 and 1.0")
    parsed = float(min_confidence)
    if not math.isfinite(parsed) or parsed < 0.0 or parsed > 1.0:
        raise ValueError("min_confidence must be between 0.0 and 1.0")
    return parsed


def _build_step_goal(
    goal: str,
    *,
    step: int,
    max_steps: int,
    lstc: LocalLstcState,
    step_ledger: list[dict[str, Any]] | None = None,
) -> str:
    """Build a step-aware task goal with a cache-stable `LocalLstcState` tail block."""
    ledger = list(step_ledger or [])
    if (
        step <= 1
        and not ledger
        and not lstc.verified_facts
        and not lstc.failed_paths
        and lstc.last_transition is None
    ):
        return goal

    notes: list[str] = [f"Step {step}/{max_steps}."]
    if lstc.verified_facts:
        recent_done = "; ".join(lstc.verified_facts[-4:])
        notes.append(
            f"Completed: {recent_done}. Do not repeat completed actions; execute the NEXT step. "
            'If the goal is already reached, answer action "done" with empty lines.'
        )
    if lstc.failed_paths:
        recent_failed = "; ".join(lstc.failed_paths[-2:])
        notes.append(f"Avoid failed paths: {recent_failed}.")
    if ledger:
        recent_evidence: list[str] = []
        for entry in ledger[-3:]:
            if not isinstance(entry, dict):
                continue
            evidence_id = str(entry.get("evidence_id") or "").strip()
            facts = entry.get("facts")
            fact_text = ""
            if isinstance(facts, list) and facts:
                fact_text = "; ".join(
                    str(fact) for fact in facts[:2] if str(fact).strip()
                )
            if not fact_text:
                fact_text = str(entry.get("action") or "").strip()
            if fact_text:
                recent_evidence.append(
                    f"{evidence_id}: {fact_text}" if evidence_id else fact_text
                )
        if recent_evidence:
            notes.append("Ledger: " + " | ".join(recent_evidence) + ".")
    return f"{goal}\n{' '.join(notes)}\n{lstc.to_prompt_block()}"


def _is_session_paused(session: Any, is_paused_fn: Callable[[], bool] | None) -> bool:
    if is_paused_fn is not None:
        return bool(is_paused_fn())
    if session is None:
        return False
    status = str(getattr(session, "status", "") or "").strip().lower()
    if status == "paused":
        return True
    state = getattr(session, "state", None)
    if isinstance(state, dict) and str(state.get("label") or "").strip().lower() == "paused":
        return True
    return False


def _extract_result_lines(act_res: Any) -> list[str]:
    if isinstance(act_res, list):
        return [str(item) for item in act_res]
    if isinstance(act_res, dict) and isinstance(act_res.get("results"), list):
        return [str(item) for item in act_res["results"]]
    return []


def _line_is_denied(line: str) -> bool:
    low = str(line or "").strip().lower()
    return (
        low.startswith("denied")
        or "(denied" in low
        or "denied:" in low
        or "safety_denied" in low
    )


def _line_is_interrupted(line: str) -> bool:
    low = str(line or "").strip().lower()
    return (
        "(interrupted" in low
        or "interrupted:" in low
        or low == "interrupted"
        or "(paused" in low
        or "paused:" in low
        or low == "paused"
    )


_QUOTED_TEXT_RE = re.compile(r'"(?:\\.|[^"\\])*"')
# `<command> (<status>)`, optionally followed by ` [strategy=..., readback=...]`.
_OK_STATUS_RE = re.compile(
    r"\((?:ok|pointer (?:done|pressed))\b[^()]*\)(?: \[(?:strategy|attempts|readback)=.*\])?$"
)
_FAILED_STATUS_RE = re.compile(
    r"\((?:failed|error|pointer (?:error|timeout|stopped|unavailable|not_found|impossible))\b"
)


def _line_has_step_error(line: str) -> bool:
    low = str(line or "").strip().lower()
    # Drop quoted command text first, so that typed words never read as a status.
    if _OK_STATUS_RE.search(_QUOTED_TEXT_RE.sub('""', low)):
        return False
    return (
        _FAILED_STATUS_RE.search(low) is not None
        or "error:" in low
        or "occluded" in low
        or "not_found" in low
        or "stale_target" in low
        or "ambiguous" in low
        or "timed out" in low
    )


def _inspect_act_result(act_res: Any, *, session_paused: bool) -> dict[str, Any]:
    """Classify an `act` response for pause/interrupt, safety deny, epoch abort, and CANDID block."""
    lines = _extract_result_lines(act_res)
    steering: list[Any] = []
    if isinstance(act_res, dict) and isinstance(act_res.get("steering"), list):
        steering = list(act_res["steering"])

    if session_paused:
        return {"halt_status": "aborted", "reason": "paused", "results": lines, "steering": steering}

    if isinstance(act_res, dict):
        label_low = str(act_res.get("label") or "").strip().lower()
        status_low = str(act_res.get("status") or "").strip().lower()
        aborted_raw = str(act_res.get("aborted") or "").strip()
        aborted_low = aborted_raw.lower()
        if (
            act_res.get("interrupted") is True
            or act_res.get("paused") is True
            or label_low == "paused"
            or status_low in ("paused", "interrupted")
            or aborted_low in ("paused", "interrupted")
        ):
            reason = "paused" if (label_low == "paused" or act_res.get("paused") is True or status_low == "paused" or aborted_low == "paused") else "interrupted"
            return {"halt_status": "aborted", "reason": reason, "results": lines, "steering": steering}

        if aborted_raw:
            return {
                "halt_status": "escalated",
                "reason": f"act_aborted:{aborted_raw}",
                "results": lines,
                "steering": steering,
            }

        verdict_low = str(act_res.get("verdict") or "").strip().lower()
        error_text = str(act_res.get("error") or "").strip()
        if act_res.get("denied") is True or verdict_low == "deny" or _line_is_denied(error_text):
            reason = f"safety_denied:{error_text}" if error_text else "safety_denied"
            return {"halt_status": "escalated", "reason": reason, "results": lines, "steering": steering}

    for line in lines:
        if _line_is_interrupted(line):
            reason = "paused" if "paused" in line.lower() else "interrupted"
            return {"halt_status": "aborted", "reason": reason, "results": lines, "steering": steering}
        if _line_is_denied(line):
            return {
                "halt_status": "escalated",
                "reason": f"safety_denied:{line[:160]}",
                "results": lines,
                "steering": steering,
            }

    candid_blocked = None
    visual_veto = False
    if isinstance(act_res, dict) and isinstance(act_res.get("verify"), dict):
        verify_info = act_res["verify"]
        cb = verify_info.get("candid_blocked")
        if isinstance(cb, dict) and cb.get("blocked"):
            candid_blocked = dict(cb)
        vt = verify_info.get("visual_transition")
        if isinstance(vt, dict) and str(vt.get("verdict") or "").strip().upper() == "VETO":
            visual_veto = True

    step_error = False
    if isinstance(act_res, dict) and act_res.get("ok") is False:
        step_error = True
    if any(_line_has_step_error(line) for line in lines):
        step_error = True

    return {
        "halt_status": None,
        "reason": "",
        "results": lines,
        "steering": steering,
        "candid_blocked": candid_blocked,
        "visual_veto": visual_veto,
        "step_error": step_error,
    }


def _visual_check_passed(res: Any) -> bool:
    if isinstance(res, bool):
        return res
    if isinstance(res, dict):
        if bool(res.get("ok")):
            return True
        if str(res.get("verdict") or "").strip().upper() == "PASS":
            return True
    return False


async def _default_read_state(session: Any, *, fresh: bool, max_elements: int) -> LoopUiSnapshot:
    if hasattr(session, "_read_microplanner_state"):
        raw = await session._read_microplanner_state(fresh=fresh, max_elements=max_elements)
        return _coerce_snapshot(raw)

    from .a11y_compressor import compress_a11y_tree
    from .session import _format_microplanner_a11y_tree

    epoch_tracker = getattr(session, "_epoch_tracker", None)
    ui_epoch = int(getattr(epoch_tracker, "epoch", 0) or 0)
    try:
        tree_res = await session.call("ui", subop="tree", fresh=fresh)
    except Exception:
        tree_res = {"elements": [], "windows": []}
    raw_elements = (
        tree_res.get("elements")
        if isinstance(tree_res, dict) and isinstance(tree_res.get("elements"), list)
        else []
    )
    tree_windows = (
        tree_res.get("windows")
        if isinstance(tree_res, dict) and isinstance(tree_res.get("windows"), list)
        else []
    )
    active_window = str(getattr(epoch_tracker, "foreground_title", "") or "").strip()
    if not active_window and tree_windows:
        focused = next(
            (w for w in tree_windows if isinstance(w, dict) and w.get("focused") and str(w.get("title") or "").strip()),
            None,
        )
        first = next(
            (w for w in tree_windows if isinstance(w, dict) and str(w.get("title") or "").strip()),
            None,
        )
        picked = focused or first
        if picked is not None:
            active_window = str(picked.get("title") or "").strip()
    if not active_window:
        state = getattr(session, "state", None) or {}
        active_window = str(
            state.get("active_window")
            or state.get("window")
            or getattr(session, "target_app", None)
            or ""
        ).strip()

    compressed = compress_a11y_tree(
        raw_elements,
        frame_w=None,
        frame_h=None,
        windows=tree_windows or None,
        max_elements=max_elements,
    )
    a11y_text = _format_microplanner_a11y_tree(compressed)
    process_name = str(getattr(epoch_tracker, "foreground_exe", "") or "").strip()
    return LoopUiSnapshot(
        ui_epoch=ui_epoch,
        active_window=active_window,
        a11y_tree=a11y_text,
        a11y_digest=_digest_a11y_tree(a11y_text),
        process_name=process_name,
    )


async def _call_planner(
    planner_fn: Callable[..., Awaitable[Any]],
    *,
    active_window: str,
    ui_epoch: int,
    a11y_tree: str,
    task_goal: str,
    min_confidence: float | None,
) -> Any:
    plan_kwargs: dict[str, Any] = {
        "active_window": active_window,
        "ui_epoch": ui_epoch,
        "a11y_tree": a11y_tree,
        "task_goal": task_goal,
    }
    if min_confidence is not None:
        try:
            sig = inspect.signature(planner_fn)
            if "min_confidence" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                plan_kwargs["min_confidence"] = min_confidence
        except (TypeError, ValueError):
            pass
    return await planner_fn(**plan_kwargs)


async def _invoke_auto_replay(
    auto_replay_fn: Callable[..., Awaitable[Any]] | None,
    *,
    session: Any,
    goal: str,
    active_window: str,
    a11y_tree: str,
    ui_epoch: int,
    process_name: str = "",
    window_title: str = "",
    verify_inline: bool = True,
) -> Any:
    """Run the EchoPath fast-path callback or fall back to `session.call("macro", ...)`."""
    if auto_replay_fn is None:
        if session is None or not callable(getattr(session, "call", None)):
            return None
        return await session.call(
            "macro",
            subop="auto_replay",
            goal=goal,
            process_name=process_name,
            window_title=window_title,
            ui_epoch=ui_epoch,
            verify_inline=verify_inline,
        )

    kwargs: dict[str, Any] = {
        "goal": goal,
        "active_window": active_window,
        "a11y_tree": a11y_tree,
        "ui_epoch": ui_epoch,
        "process_name": process_name,
        "window_title": window_title,
        "verify_inline": verify_inline,
    }
    try:
        sig = inspect.signature(auto_replay_fn)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            call_kwargs = kwargs
        else:
            call_kwargs = {key: value for key, value in kwargs.items() if key in params}
            if not call_kwargs:
                return await auto_replay_fn(goal)
    except (TypeError, ValueError):
        call_kwargs = {"goal": goal}
    return await auto_replay_fn(**call_kwargs)


async def _default_verify_visual(session: Any, assertion: str) -> dict[str, Any]:
    if hasattr(session, "verify_visual_assertion"):
        res = await session.verify_visual_assertion(assertion)
        return res if isinstance(res, dict) else {"ok": bool(res)}
    verifier = session.verifier() if hasattr(session, "verifier") else None
    if verifier is None:
        return {"ok": False, "available": False, "reason": "verifier_not_configured"}
    ring = getattr(session, "ring", None)
    frame = ring.newest() if ring is not None and hasattr(ring, "newest") else None
    if frame is None or not getattr(frame, "jpeg", None):
        return {"ok": False, "available": False, "reason": "no_frame"}
    return await verifier.verify_assertion(frame.jpeg, assertion)


async def _fast_route_elements(session: Any) -> list[dict] | None:
    """Collect explicit UIA elements for a click route without disturbing state snapshots."""
    if session is None:
        return None
    cached_fn = getattr(session, "_cached_ax_elements", None)
    if callable(cached_fn):
        try:
            cached = cached_fn()
            if inspect.isawaitable(cached):
                cached = await cached
        except Exception:
            cached = None
        if isinstance(cached, list) and cached:
            elements = [el for el in cached if isinstance(el, dict)]
            if elements:
                return elements
    ax_query = getattr(session, "ax_query", None)
    if callable(ax_query):
        try:
            queried = await ax_query()
        except Exception:
            queried = None
        if isinstance(queried, list) and queried:
            elements = [el for el in queried if isinstance(el, dict)]
            if elements:
                return elements
    return None


async def run_local_microplanner_loop(
    session: Any,
    goal: str,
    *,
    max_steps: int = 5,
    done_visual: str | None = None,
    min_confidence: float | None = None,
    verify_inline: bool = True,
    stagnation_limit: int = 2,
    fresh_tree: bool = True,
    max_elements: int = 80,
    read_state: Callable[..., Awaitable[Any]] | None = None,
    plan_fn: Callable[..., Awaitable[Any]] | None = None,
    act_fn: Callable[..., Awaitable[Any]] | None = None,
    verify_visual_fn: Callable[[str], Awaitable[Any]] | None = None,
    is_paused_fn: Callable[[], bool] | None = None,
    auto_replay_fn: Callable[..., Awaitable[Any]] | None = None,
    use_echopath: bool = True,
    use_fast_router: bool = True,
    # Opt-in so existing callers/tests that assert verify_inline=True keep it.
    smart_verify: bool = False,
) -> dict[str, Any]:
    """Execute a multi-step local micro-planner loop with CANDID and LocalLSTC guards."""
    t_start = time.perf_counter()

    def _total_ms() -> float:
        return round((time.perf_counter() - t_start) * 1000.0, 1)

    cleaned_goal = str(goal or "").strip()
    clamped_max_steps = _validate_max_steps(max_steps)
    validated_stagnation = _validate_stagnation_limit(stagnation_limit)
    req_min_conf = _validate_min_confidence(min_confidence)
    cleaned_done_visual = str(done_visual or "").strip() or None

    lstc = LocalLstcState(active_subgoal=cleaned_goal)
    plan_ms_total = 0.0
    act_ms_total = 0.0
    verify_ms_total = 0.0
    prompt_chars_total = 0
    plan_calls = 0
    verify_skipped_uia_progressed = 0
    stagnant_prev = False
    echopath_error: str | None = None
    step_ledger: list[dict[str, Any]] = []
    done_gate = UnanimousDoneGate()
    last_done_gate: dict[str, Any] | None = None

    def _record_step_ledger(
        step_num: int,
        *,
        via: str,
        action_text: Any,
        state_text: Any,
        facts: list[Any],
        after_epoch: int,
        ok: bool,
    ) -> None:
        safe_facts = [
            fact
            for fact in (
                _ledger_safe_text(item, 160) for item in (facts or [])
            )
            if fact
        ][:4]
        entry = {
            "step": int(step_num),
            "via": str(via or "microplanner"),
            "action": _ledger_safe_text(action_text, 120),
            "state": _ledger_safe_text(state_text, 80),
            "facts": safe_facts,
            "evidence_id": f"obs_e{int(after_epoch or 0)}_s{int(step_num)}",
            "ok": bool(ok),
        }
        step_ledger.append(entry)
        if len(step_ledger) > 10:
            del step_ledger[: len(step_ledger) - 10]

    def _finish(
        *,
        ok: bool,
        status: str,
        action: str,
        reason: str,
        steps: list[dict[str, Any]],
        steps_executed: int,
        done_verified: bool,
        ui_epoch: int,
        active_window: str,
        available: bool | None = None,
        steering: list[Any] | None = None,
        candid_blocked: dict[str, Any] | None = None,
        via: str = "microplanner",
        macro_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": ok,
            "loop": True,
            "status": status,
            "action": action,
            "reason": reason,
            "via": via,
            "executed": steps_executed > 0,
            "steps_executed": steps_executed,
            "max_steps": clamped_max_steps,
            "done_verified": done_verified,
            "ui_epoch": ui_epoch,
            "active_window": active_window,
            "total_ms": _total_ms(),
            "llm_calls": plan_calls,
            "plan_ms_total": round(plan_ms_total, 1),
            "act_ms_total": round(act_ms_total, 1),
            "verify_ms_total": round(verify_ms_total, 1),
            "verify_skipped_uia_progressed": verify_skipped_uia_progressed,
            "prompt_chars_avg": (
                round(prompt_chars_total / plan_calls, 1) if plan_calls else 0.0
            ),
            "lstc_summary": lstc.to_dict(),
            "steps": steps,
            "step_ledger": [dict(entry) for entry in step_ledger],
            "done_gate": dict(last_done_gate) if isinstance(last_done_gate, dict) else last_done_gate,
        }
        if available is not None:
            payload["available"] = available
        if steering:
            payload["steering"] = steering
        if candid_blocked is not None:
            payload["candid_blocked"] = candid_blocked
        if macro_id:
            payload["macro_id"] = macro_id
        if echopath_error:
            payload["echopath_error"] = echopath_error
        return payload

    if not cleaned_goal:
        return _finish(
            ok=False,
            status="escalated",
            action="escalate_cloud",
            reason="missing goal",
            steps=[],
            steps_executed=0,
            done_verified=False,
            ui_epoch=0,
            active_window="",
        )

    async def _get_snapshot() -> LoopUiSnapshot:
        if read_state is not None:
            return _coerce_snapshot(await read_state(fresh=fresh_tree))
        return await _default_read_state(session, fresh=fresh_tree, max_elements=max_elements)

    async def _run_act(
        lines: list[str],
        ui_epoch: int,
        *,
        verify_inline_override: bool | None = None,
    ) -> Any:
        use_verify_inline = (
            verify_inline
            if verify_inline_override is None
            else bool(verify_inline_override)
        )
        if act_fn is not None:
            return await act_fn(
                lines=lines,
                base_epoch=ui_epoch,
                verify_inline=use_verify_inline,
                return_frame=False,
            )
        return await session.call(
            "act",
            lines=lines,
            base_epoch=ui_epoch,
            verify_inline=use_verify_inline,
            return_frame=False,
            goal_tag=cleaned_goal,
        )

    async def _check_done_visual(assertion: str) -> dict[str, Any]:
        if verify_visual_fn is not None:
            raw = await verify_visual_fn(assertion)
            return raw if isinstance(raw, dict) else {"ok": bool(raw)}
        return await _default_verify_visual(session, assertion)

    tracker = ActionStateTracker(stagnation_limit=validated_stagnation)
    steps: list[dict[str, Any]] = []
    steps_executed = 0
    all_steering: list[Any] = []
    last_ui_epoch = int(getattr(getattr(session, "_epoch_tracker", None), "epoch", 0) or 0)
    last_active_window = str(getattr(getattr(session, "_epoch_tracker", None), "foreground_title", "") or "").strip()
    cached_snap: LoopUiSnapshot | None = None

    if _is_session_paused(session, is_paused_fn):
        return _finish(
            ok=True,
            status="aborted",
            action="escalate_cloud",
            reason="paused",
            steps=steps,
            steps_executed=0,
            done_verified=False,
            ui_epoch=last_ui_epoch,
            active_window=last_active_window,
        )

    # EchoPath 0-LLM fast-path: a verified macro matching (active_window, goal, live UIA)
    # can replay deterministically without ever waking the 1.7B Micro-Planner.
    has_echo_callback = auto_replay_fn is not None or (
        session is not None and callable(getattr(session, "call", None))
    )
    if use_echopath and has_echo_callback:
        try:
            replay_snap = await _get_snapshot()
        except Exception as exc:
            logger.warning("echopath fast-path snapshot failed", exc_info=True)
            echopath_error = f"snapshot:{type(exc).__name__}"
            replay_snap = None
        if replay_snap is not None:
            last_ui_epoch = replay_snap.ui_epoch
            last_active_window = replay_snap.active_window
            replay_process = str(getattr(replay_snap, "process_name", "") or "").strip()
            if not replay_process:
                replay_process = str(
                    getattr(getattr(session, "_epoch_tracker", None), "foreground_exe", "")
                    or ""
                ).strip()
            try:
                replay_res = await _invoke_auto_replay(
                    auto_replay_fn,
                    session=session,
                    goal=cleaned_goal,
                    active_window=replay_snap.active_window,
                    a11y_tree=replay_snap.a11y_tree,
                    ui_epoch=replay_snap.ui_epoch,
                    process_name=replay_process,
                    window_title=replay_snap.active_window,
                    verify_inline=verify_inline,
                )
            except Exception as exc:
                logger.warning("echopath fast-path auto_replay failed", exc_info=True)
                echopath_error = (
                    f"auto_replay:{type(exc).__name__}:{str(exc)[:160]}"
                )
                replay_res = None
            if (
                isinstance(replay_res, dict)
                and replay_res.get("matched") is True
                and replay_res.get("passed") is True
                and replay_res.get("dry_run") is not True
            ):
                raw_steps = replay_res.get("steps_executed", replay_res.get("steps", 0))
                try:
                    replay_steps = max(0, int(raw_steps or 0))
                except (TypeError, ValueError):
                    replay_steps = 0
                macro_id = str(replay_res.get("macro_id") or "") or None
                replay_entry: dict[str, Any] = {
                    "step": 1,
                    "ui_epoch": replay_snap.ui_epoch,
                    "active_window": replay_snap.active_window,
                    "action": "macro",
                    "via": "echopath",
                    "executed": replay_steps > 0,
                    "steps": replay_steps,
                    "macro_id": macro_id,
                    "results": [],
                }
                if replay_steps > 0:
                    _record_step_ledger(
                        1,
                        via="echopath",
                        action_text=f"macro:{macro_id}" if macro_id else cleaned_goal,
                        state_text=replay_snap.active_window,
                        facts=[f"macro replay steps={replay_steps}"],
                        after_epoch=replay_snap.ui_epoch,
                        ok=True,
                    )
                if cleaned_done_visual is not None:
                    t_verify = time.perf_counter()
                    vis_res = await _check_done_visual(cleaned_done_visual)
                    verify_ms = round((time.perf_counter() - t_verify) * 1000.0, 1)
                    verify_ms_total += verify_ms
                    replay_entry["verify_ms"] = verify_ms
                    replay_entry["done_check"] = vis_res
                    visual_passed = _visual_check_passed(vis_res)
                    last_done_gate = done_gate.evaluate(
                        visual_verdict="PASS" if visual_passed else "FAIL",
                        verified_facts=lstc.verified_facts,
                        extra_checks={"visual_done": visual_passed},
                    )
                    if not visual_passed:
                        return _finish(
                            ok=True,
                            status="escalated",
                            action="escalate_cloud",
                            reason="done_visual_unverified",
                            steps=[replay_entry],
                            steps_executed=replay_steps,
                            done_verified=False,
                            ui_epoch=replay_snap.ui_epoch,
                            active_window=replay_snap.active_window,
                            available=True,
                            via="echopath",
                            macro_id=macro_id,
                        )
                else:
                    last_done_gate = done_gate.evaluate(
                        verified_facts=lstc.verified_facts,
                        extra_checks={"executed_step": replay_steps > 0},
                    )
                return _finish(
                    ok=True,
                    status="done",
                    action="done",
                    reason="",
                    steps=[replay_entry],
                    steps_executed=replay_steps,
                    done_verified=True,
                    ui_epoch=replay_snap.ui_epoch,
                    active_window=replay_snap.active_window,
                    available=True,
                    via="echopath",
                    macro_id=macro_id,
                )
            if isinstance(replay_res, dict) and replay_res.get("replayed") is True:
                cached_snap = None
            else:
                cached_snap = replay_snap

    # Tier 1: 0-LLM deterministic fast-command router (scroll, safe shortcuts,
    # exact unambiguous UIA click) ahead of the 1.7B micro-planner.
    if use_fast_router:
        fast_match = try_fast_route(cleaned_goal, None)
        if fast_match is None and click_goal_label(cleaned_goal) is not None:
            fast_elements = await _fast_route_elements(session)
            fast_match = try_fast_route(cleaned_goal, fast_elements)
        if fast_match is not None:
            if cached_snap is not None:
                fast_snap = cached_snap
                cached_snap = None
            else:
                fast_snap = await _get_snapshot()
            last_ui_epoch = fast_snap.ui_epoch
            last_active_window = fast_snap.active_window
            t_act = time.perf_counter()
            try:
                act_res = await _run_act(fast_match.lines, fast_snap.ui_epoch)
            except Exception as exc:
                act_ms = round((time.perf_counter() - t_act) * 1000.0, 1)
                act_ms_total += act_ms
                msg = str(exc or "").strip()
                msg_low = msg.lower()
                if (
                    _is_session_paused(session, is_paused_fn)
                    or "paused" in msg_low
                    or "interrupted" in msg_low
                ):
                    halt_status = "aborted"
                    halt_reason = (
                        "paused"
                        if ("paused" in msg_low or _is_session_paused(session, is_paused_fn))
                        else "interrupted"
                    )
                elif _line_is_denied(msg):
                    halt_status = "escalated"
                    halt_reason = f"safety_denied:{msg[:160]}"
                else:
                    halt_status = "escalated"
                    halt_reason = (
                        f"act_error:{type(exc).__name__}:{msg[:120]}"
                        if msg
                        else f"act_error:{type(exc).__name__}"
                    )
                fast_fail_entry = {
                    "step": 1,
                    "ui_epoch": fast_snap.ui_epoch,
                    "active_window": fast_snap.active_window,
                    "action": "fast_route",
                    "lines": list(fast_match.lines),
                    "via": "fast_router",
                    "reason": halt_reason,
                    "confidence": fast_match.confidence,
                    "plan_ms": 0.0,
                    "act_ms": act_ms,
                    "prompt_chars": 0,
                    "executed": False,
                }
                lstc.add_failed_path(f"step 1 {halt_reason}: {' '.join(fast_match.lines)}")
                return _finish(
                    ok=True,
                    status=halt_status,
                    action="escalate_cloud",
                    reason=halt_reason,
                    steps=[fast_fail_entry],
                    steps_executed=0,
                    done_verified=False,
                    ui_epoch=fast_snap.ui_epoch,
                    active_window=fast_snap.active_window,
                    available=True,
                    steering=all_steering or None,
                    via="fast_router",
                )
            act_ms = round((time.perf_counter() - t_act) * 1000.0, 1)
            act_ms_total += act_ms
            outcome = _inspect_act_result(
                act_res, session_paused=_is_session_paused(session, is_paused_fn)
            )
            if outcome["steering"]:
                all_steering.extend(outcome["steering"])
            fast_entry: dict[str, Any] = {
                "step": 1,
                "ui_epoch": fast_snap.ui_epoch,
                "active_window": fast_snap.active_window,
                "action": "fast_route",
                "lines": list(fast_match.lines),
                "via": "fast_router",
                "reason": fast_match.reason,
                "confidence": fast_match.confidence,
                "plan_ms": 0.0,
                "act_ms": act_ms,
                "prompt_chars": 0,
                "executed": True,
                "results": outcome["results"][:6],
            }
            if outcome["halt_status"] is not None:
                halt_status = outcome["halt_status"]
                halt_reason = outcome["reason"]
                fast_entry["executed"] = False
                fast_entry["reason"] = halt_reason
                lstc.add_failed_path(f"step 1 {halt_reason}: {' '.join(fast_match.lines)}")
                return _finish(
                    ok=True,
                    status=halt_status,
                    action="escalate_cloud",
                    reason=halt_reason,
                    steps=[fast_entry],
                    steps_executed=0,
                    done_verified=False,
                    ui_epoch=fast_snap.ui_epoch,
                    active_window=fast_snap.active_window,
                    available=True,
                    steering=all_steering or None,
                    via="fast_router",
                )
            if outcome.get("visual_veto") or outcome.get("step_error"):
                fail_reason = (
                    "visual_veto" if outcome.get("visual_veto") else "fast_route_error"
                )
                fast_entry["reason"] = fail_reason
                lstc.add_failed_path(f"step 1 {fail_reason}: {' '.join(fast_match.lines)}")
                return _finish(
                    ok=True,
                    status="escalated",
                    action="escalate_cloud",
                    reason=fail_reason,
                    steps=[fast_entry],
                    steps_executed=1,
                    done_verified=False,
                    ui_epoch=fast_snap.ui_epoch,
                    active_window=fast_snap.active_window,
                    available=True,
                    steering=all_steering or None,
                    via="fast_router",
                )
            lstc.add_verified_fact(f"step 1: {' '.join(fast_match.lines)}")
            lstc.set_last_transition(
                {
                    "step": 1,
                    "action": " ".join(fast_match.lines)[:80],
                    "verdict": "OK",
                }
            )
            _record_step_ledger(
                1,
                via="fast_router",
                action_text=_batch_signature(fast_match.lines),
                state_text=fast_snap.active_window,
                facts=[f"step 1: {' '.join(fast_match.lines)}"],
                after_epoch=fast_snap.ui_epoch,
                ok=True,
            )
            if cleaned_done_visual is not None:
                t_verify = time.perf_counter()
                vis_res = await _check_done_visual(cleaned_done_visual)
                verify_ms = round((time.perf_counter() - t_verify) * 1000.0, 1)
                verify_ms_total += verify_ms
                fast_entry["verify_ms"] = verify_ms
                fast_entry["done_check"] = vis_res
                visual_passed = _visual_check_passed(vis_res)
                last_done_gate = done_gate.evaluate(
                    visual_verdict="PASS" if visual_passed else "FAIL",
                    verified_facts=lstc.verified_facts,
                    extra_checks={"visual_done": visual_passed},
                )
                if not visual_passed:
                    return _finish(
                        ok=True,
                        status="escalated",
                        action="escalate_cloud",
                        reason="done_visual_unverified",
                        steps=[fast_entry],
                        steps_executed=1,
                        done_verified=False,
                        ui_epoch=fast_snap.ui_epoch,
                        active_window=fast_snap.active_window,
                        available=True,
                        steering=all_steering or None,
                        via="fast_router",
                    )
            else:
                after_snap = await _get_snapshot()
                state_changed = after_snap.state_tuple() != fast_snap.state_tuple()
                fast_entry["state_changed"] = state_changed
                last_done_gate = done_gate.evaluate(
                    verified_facts=lstc.verified_facts,
                    extra_checks={"executed_step": True, "state_changed": state_changed},
                )
                if not last_done_gate["approved"]:
                    return _finish(
                        ok=True,
                        status="escalated",
                        action="escalate_cloud",
                        reason="done_unverified_no_evidence",
                        steps=[fast_entry],
                        steps_executed=1,
                        done_verified=False,
                        ui_epoch=after_snap.ui_epoch,
                        active_window=after_snap.active_window,
                        available=True,
                        steering=all_steering or None,
                        via="fast_router",
                    )
            return _finish(
                ok=True,
                status="done",
                action="done",
                reason="",
                steps=[fast_entry],
                steps_executed=1,
                done_verified=True,
                ui_epoch=fast_snap.ui_epoch,
                active_window=fast_snap.active_window,
                available=True,
                steering=all_steering or None,
                via="fast_router",
            )

    if plan_fn is None:
        mp = session.microplanner() if session is not None and hasattr(session, "microplanner") else None
        if mp is None:
            return _finish(
                ok=False,
                status="escalated",
                action="escalate_cloud",
                reason="microplanner not configured (set FREEFALL_MICROPLANNER_URL or microplanner_url)",
                steps=[],
                steps_executed=0,
                done_verified=False,
                ui_epoch=int(getattr(getattr(session, "_epoch_tracker", None), "epoch", 0) or 0),
                active_window=str(getattr(getattr(session, "_epoch_tracker", None), "foreground_title", "") or "").strip(),
                available=False,
            )
        planner_callable: Callable[..., Awaitable[Any]] = mp.plan
    else:
        planner_callable = plan_fn

    for step in range(1, clamped_max_steps + 1):
        if _is_session_paused(session, is_paused_fn):
            return _finish(
                ok=True,
                status="aborted",
                action="escalate_cloud",
                reason="paused",
                steps=steps,
                steps_executed=steps_executed,
                done_verified=False,
                ui_epoch=last_ui_epoch,
                active_window=last_active_window,
                steering=all_steering or None,
            )

        live_epoch_tracker = getattr(session, "_epoch_tracker", None)
        live_epoch_now = int(getattr(live_epoch_tracker, "epoch", cached_snap.ui_epoch if cached_snap else 0) or 0)
        if cached_snap is not None and (live_epoch_tracker is None or live_epoch_now == cached_snap.ui_epoch):
            snap = cached_snap
        else:
            snap = await _get_snapshot()
        cached_snap = None
        last_ui_epoch = snap.ui_epoch
        last_active_window = snap.active_window

        step_goal = _build_step_goal(
            cleaned_goal,
            step=step,
            max_steps=clamped_max_steps,
            lstc=lstc,
            step_ledger=step_ledger,
        )

        try:
            from .microplanner import compact_a11y_for_planner, format_microplanner_prompt

            prompt_chars = len(
                format_microplanner_prompt(
                    snap.active_window,
                    snap.ui_epoch,
                    compact_a11y_for_planner(snap.a11y_tree),
                    step_goal,
                )
            )
        except Exception:
            prompt_chars = len(snap.a11y_tree) + len(step_goal) + len(snap.active_window)
        prompt_chars_total += prompt_chars
        plan_calls += 1

        t_plan = time.perf_counter()
        try:
            plan_res = await _call_planner(
                planner_callable,
                active_window=snap.active_window,
                ui_epoch=snap.ui_epoch,
                a11y_tree=snap.a11y_tree,
                task_goal=step_goal,
                min_confidence=req_min_conf,
            )
        except Exception as exc:
            plan_ms = round((time.perf_counter() - t_plan) * 1000.0, 1)
            plan_ms_total += plan_ms
            reason = f"planner_error:{type(exc).__name__}"
            steps.append({
                "step": step,
                "ui_epoch": snap.ui_epoch,
                "active_window": snap.active_window,
                "action": "escalate_cloud",
                "reason": reason,
                "plan_ms": plan_ms,
                "prompt_chars": prompt_chars,
                "executed": False,
            })
            return _finish(
                ok=True,
                status="escalated",
                action="escalate_cloud",
                reason=reason,
                steps=steps,
                steps_executed=steps_executed,
                done_verified=False,
                ui_epoch=snap.ui_epoch,
                active_window=snap.active_window,
                available=False,
                steering=all_steering or None,
            )

        plan_ms = float(getattr(plan_res, "ms", 0.0) or 0.0) or round((time.perf_counter() - t_plan) * 1000.0, 1)
        plan_ms_total += plan_ms
        action = str(getattr(plan_res, "action", "") or "")
        plan_lines = [str(x).strip() for x in (getattr(plan_res, "lines", None) or []) if str(x).strip()]
        confidence = float(getattr(plan_res, "confidence", 0.0) or 0.0)
        reason = str(getattr(plan_res, "reason", "") or "")
        available = bool(getattr(plan_res, "available", True))

        if (
            action in ("batch", "done")
            and req_min_conf is not None
            and confidence < req_min_conf
        ):
            action = "escalate_cloud"
            plan_lines = []
            reason = "low_confidence"

        if action == "done":
            done_entry: dict[str, Any] = {
                "step": step,
                "ui_epoch": snap.ui_epoch,
                "active_window": snap.active_window,
                "action": "done",
                "confidence": confidence,
                "reason": reason,
                "plan_ms": plan_ms,
                "prompt_chars": prompt_chars,
                "executed": False,
            }
            visual_passed: bool | None = None
            if cleaned_done_visual is not None:
                t_verify = time.perf_counter()
                vis_res = await _check_done_visual(cleaned_done_visual)
                verify_ms = round((time.perf_counter() - t_verify) * 1000.0, 1)
                verify_ms_total += verify_ms
                visual_passed = _visual_check_passed(vis_res)
                done_entry["verify_ms"] = verify_ms
                done_entry["done_check"] = vis_res
                gate_res = done_gate.evaluate(
                    visual_verdict="PASS" if visual_passed else "FAIL",
                    verified_facts=lstc.verified_facts,
                    extra_checks={"visual_done": visual_passed},
                )
            else:
                gate_res = done_gate.evaluate(
                    verified_facts=lstc.verified_facts,
                    extra_checks={
                        "executed_step": steps_executed > 0,
                        # A failed or vetoed last step contradicts the planner's claim.
                        "last_step_ok": (lstc.last_transition or {}).get("verdict") == "OK",
                        # Steps without any visible effect prove nothing.
                        "state_changed": any(s.get("state_changed") is True for s in steps),
                    },
                )
            last_done_gate = gate_res
            done_entry["done_gate"] = gate_res
            if not gate_res.get("approved"):
                if cleaned_done_visual is not None and visual_passed is False:
                    fail_reason = "done_visual_unverified"
                else:
                    fail_reason = "done_unverified_no_evidence"
                done_entry["reason"] = fail_reason
                steps.append(done_entry)
                return _finish(
                    ok=True,
                    status="escalated",
                    action="escalate_cloud",
                    reason=fail_reason,
                    steps=steps,
                    steps_executed=steps_executed,
                    done_verified=False,
                    ui_epoch=snap.ui_epoch,
                    active_window=snap.active_window,
                    available=available,
                    steering=all_steering or None,
                )
            steps.append(done_entry)
            return _finish(
                ok=True,
                status="done",
                action="done",
                reason="",
                steps=steps,
                steps_executed=steps_executed,
                done_verified=True,
                ui_epoch=snap.ui_epoch,
                active_window=snap.active_window,
                available=available,
                steering=all_steering or None,
            )

        if action != "batch" or not plan_lines:
            esc_reason = reason or "escalate_cloud"
            steps.append({
                "step": step,
                "ui_epoch": snap.ui_epoch,
                "active_window": snap.active_window,
                "action": "escalate_cloud",
                "confidence": confidence,
                "reason": esc_reason,
                "plan_ms": plan_ms,
                "prompt_chars": prompt_chars,
                "executed": False,
            })
            return _finish(
                ok=True,
                status="escalated",
                action="escalate_cloud",
                reason=esc_reason,
                steps=steps,
                steps_executed=steps_executed,
                done_verified=False,
                ui_epoch=snap.ui_epoch,
                active_window=snap.active_window,
                available=available,
                steering=all_steering or None,
            )

        batch_sig = _batch_signature(plan_lines)
        pre_candid = tracker.check_action(
            batch_sig,
            window_title=snap.active_window,
            a11y_hash=snap.a11y_digest,
            frame_hash=str(snap.ui_epoch),
        )
        if pre_candid.get("blocked"):
            lstc.add_failed_path(f"step {step} stagnated: {batch_sig}")
            lstc.set_last_transition({"step": step, "action": batch_sig[:80], "verdict": "STAGNATED", "blocked": True})
            steps.append({
                "step": step,
                "ui_epoch": snap.ui_epoch,
                "active_window": snap.active_window,
                "action": "escalate_cloud",
                "lines": plan_lines,
                "confidence": confidence,
                "plan_ms": plan_ms,
                "prompt_chars": prompt_chars,
                "executed": False,
                "reason": "candid_stagnation",
                "candid_blocked": pre_candid,
            })
            return _finish(
                ok=True,
                status="stagnated",
                action="escalate_cloud",
                reason="candid_stagnation",
                steps=steps,
                steps_executed=steps_executed,
                done_verified=False,
                ui_epoch=snap.ui_epoch,
                active_window=snap.active_window,
                available=available,
                steering=all_steering or None,
                candid_blocked=pre_candid,
            )

        t_act = time.perf_counter()
        use_smart_skip = bool(smart_verify and verify_inline and not stagnant_prev)
        try:
            if use_smart_skip:
                # Skip the ~400 ms d1-2B inline verify and check UIA progression instead.
                act_res = await _run_act(
                    plan_lines, snap.ui_epoch, verify_inline_override=False
                )
            else:
                act_res = await _run_act(plan_lines, snap.ui_epoch)
        except Exception as exc:
            act_ms = round((time.perf_counter() - t_act) * 1000.0, 1)
            act_ms_total += act_ms
            msg = str(exc or "").strip()
            msg_low = msg.lower()
            if _is_session_paused(session, is_paused_fn) or "paused" in msg_low or "interrupted" in msg_low:
                halt_status = "aborted"
                halt_reason = "paused" if ("paused" in msg_low or _is_session_paused(session, is_paused_fn)) else "interrupted"
            elif _line_is_denied(msg):
                halt_status = "escalated"
                halt_reason = f"safety_denied:{msg[:160]}"
            else:
                halt_status = "escalated"
                halt_reason = f"act_error:{type(exc).__name__}:{msg[:120]}" if msg else f"act_error:{type(exc).__name__}"
            lstc.add_failed_path(f"step {step} {halt_reason}: {batch_sig}")
            lstc.set_last_transition({"step": step, "action": batch_sig[:80], "verdict": halt_status.upper()})
            steps.append({
                "step": step,
                "ui_epoch": snap.ui_epoch,
                "active_window": snap.active_window,
                "action": "batch",
                "lines": plan_lines,
                "confidence": confidence,
                "plan_ms": plan_ms,
                "act_ms": act_ms,
                "prompt_chars": prompt_chars,
                "executed": False,
                "reason": halt_reason,
            })
            return _finish(
                ok=True,
                status=halt_status,
                action="escalate_cloud",
                reason=halt_reason,
                steps=steps,
                steps_executed=steps_executed,
                done_verified=False,
                ui_epoch=snap.ui_epoch,
                active_window=snap.active_window,
                available=available,
                steering=all_steering or None,
            )

        act_ms = round((time.perf_counter() - t_act) * 1000.0, 1)
        act_ms_total += act_ms
        outcome = _inspect_act_result(act_res, session_paused=_is_session_paused(session, is_paused_fn))
        if outcome["steering"]:
            all_steering.extend(outcome["steering"])

        if outcome["halt_status"] is not None:
            halt_status = outcome["halt_status"]
            halt_reason = outcome["reason"]
            lstc.add_failed_path(f"step {step} {halt_reason}: {batch_sig}")
            lstc.set_last_transition({"step": step, "action": batch_sig[:80], "verdict": halt_status.upper()})
            steps.append({
                "step": step,
                "ui_epoch": snap.ui_epoch,
                "active_window": snap.active_window,
                "action": "batch",
                "lines": plan_lines,
                "confidence": confidence,
                "plan_ms": plan_ms,
                "act_ms": act_ms,
                "prompt_chars": prompt_chars,
                "executed": False,
                "reason": halt_reason,
                "results": outcome["results"][:6],
            })
            return _finish(
                ok=True,
                status=halt_status,
                action="escalate_cloud",
                reason=halt_reason,
                steps=steps,
                steps_executed=steps_executed,
                done_verified=False,
                ui_epoch=snap.ui_epoch,
                active_window=snap.active_window,
                available=available,
                steering=all_steering or None,
            )

        steps_executed += 1
        step_entry: dict[str, Any] = {
            "step": step,
            "ui_epoch": snap.ui_epoch,
            "active_window": snap.active_window,
            "action": "batch",
            "lines": plan_lines,
            "confidence": confidence,
            "plan_ms": plan_ms,
            "act_ms": act_ms,
            "prompt_chars": prompt_chars,
            "executed": True,
            "results": outcome["results"][:6],
        }

        step_failed = bool(outcome.get("visual_veto") or outcome.get("step_error"))
        ledger_facts = (
            [f"step {step} failed: {batch_sig}"]
            if step_failed
            else [f"step {step}: {batch_sig}"]
        )
        if outcome.get("visual_veto"):
            lstc.add_failed_path(f"step {step} veto: {batch_sig}")
            lstc.set_last_transition({"step": step, "action": batch_sig[:80], "verdict": "VETO"})
        elif outcome.get("step_error"):
            lstc.add_failed_path(f"step {step} error: {batch_sig}")
            lstc.set_last_transition({"step": step, "action": batch_sig[:80], "verdict": "ERROR"})
        else:
            lstc.add_verified_fact(f"step {step}: {batch_sig}")
            lstc.set_last_transition({"step": step, "action": batch_sig[:80], "verdict": "OK"})

        smart_after_snap: LoopUiSnapshot | None = None
        if use_smart_skip:
            smart_after_snap = await _get_snapshot()
            uia_progressed = (
                smart_after_snap.ui_epoch > snap.ui_epoch
                or smart_after_snap.a11y_tree != snap.a11y_tree
                or smart_after_snap.a11y_digest != snap.a11y_digest
                or smart_after_snap.active_window != snap.active_window
            )
            step_entry["smart_verify_skipped"] = True
            step_entry["uia_progressed"] = bool(uia_progressed)
            if uia_progressed:
                verify_skipped_uia_progressed += 1
                stagnant_prev = False
            else:
                # UIA saw no progress (e.g. canvas/occluded): force inline verify next.
                stagnant_prev = True
                step_entry["smart_verify_re_enabled"] = True

        if cleaned_done_visual is not None and not step_failed:
            t_verify = time.perf_counter()
            vis_res = await _check_done_visual(cleaned_done_visual)
            verify_ms = round((time.perf_counter() - t_verify) * 1000.0, 1)
            verify_ms_total += verify_ms
            step_entry["verify_ms"] = verify_ms
            step_entry["done_check"] = vis_res
            if _visual_check_passed(vis_res):
                last_done_gate = done_gate.evaluate(
                    visual_verdict="PASS",
                    verified_facts=lstc.verified_facts,
                    extra_checks={"visual_done": True},
                )
                ledger_snap = smart_after_snap or snap
                _record_step_ledger(
                    step,
                    via="microplanner",
                    action_text=batch_sig,
                    state_text=ledger_snap.active_window,
                    facts=ledger_facts,
                    after_epoch=ledger_snap.ui_epoch,
                    ok=True,
                )
                steps.append(step_entry)
                return _finish(
                    ok=True,
                    status="done",
                    action="done",
                    reason="",
                    steps=steps,
                    steps_executed=steps_executed,
                    done_verified=True,
                    ui_epoch=snap.ui_epoch,
                    active_window=snap.active_window,
                    available=available,
                    steering=all_steering or None,
                )

        if outcome.get("candid_blocked") is not None:
            cb = outcome["candid_blocked"]
            step_entry["candid_blocked"] = cb
            lstc.add_failed_path(f"step {step} stagnated: {batch_sig}")
            lstc.set_last_transition({"step": step, "action": batch_sig[:80], "verdict": "STAGNATED", "blocked": True})
            _record_step_ledger(
                step,
                via="microplanner",
                action_text=batch_sig,
                state_text=snap.active_window,
                facts=ledger_facts,
                after_epoch=snap.ui_epoch,
                ok=not step_failed,
            )
            steps.append(step_entry)
            return _finish(
                ok=True,
                status="stagnated",
                action="escalate_cloud",
                reason="candid_stagnation",
                steps=steps,
                steps_executed=steps_executed,
                done_verified=False,
                ui_epoch=snap.ui_epoch,
                active_window=snap.active_window,
                available=available,
                steering=all_steering or None,
                candid_blocked=cb,
            )

        after_snap = (
            smart_after_snap
            if smart_after_snap is not None
            else await _get_snapshot()
        )
        last_ui_epoch = after_snap.ui_epoch
        last_active_window = after_snap.active_window
        _record_step_ledger(
            step,
            via="microplanner",
            action_text=batch_sig,
            state_text=after_snap.active_window,
            facts=ledger_facts,
            after_epoch=after_snap.ui_epoch,
            ok=not step_failed,
        )
        candid_res = tracker.record_transition(
            batch_sig,
            before_state=snap.state_tuple(),
            after_state=after_snap.state_tuple(),
        )
        step_entry["state_changed"] = bool(candid_res.get("state_changed", False))
        if not use_smart_skip and verify_inline:
            stagnant_prev = bool(step_failed) or not step_entry["state_changed"]
        if candid_res.get("blocked"):
            step_entry["candid_blocked"] = candid_res
            lstc.add_failed_path(f"step {step} stagnated: {batch_sig}")
            lstc.set_last_transition({"step": step, "action": batch_sig[:80], "verdict": "STAGNATED", "blocked": True})
            steps.append(step_entry)
            return _finish(
                ok=True,
                status="stagnated",
                action="escalate_cloud",
                reason="candid_stagnation",
                steps=steps,
                steps_executed=steps_executed,
                done_verified=False,
                ui_epoch=after_snap.ui_epoch,
                active_window=after_snap.active_window,
                available=available,
                steering=all_steering or None,
                candid_blocked=candid_res,
            )

        steps.append(step_entry)
        cached_snap = after_snap

    if cleaned_done_visual is None:
        return _finish(
            ok=True,
            status="completed_steps",
            action="batch",
            reason="",
            steps=steps,
            steps_executed=steps_executed,
            done_verified=False,
            ui_epoch=last_ui_epoch,
            active_window=last_active_window,
            available=True,
            steering=all_steering or None,
        )

    return _finish(
        ok=True,
        status="max_steps",
        action="escalate_cloud",
        reason="max_steps_reached",
        steps=steps,
        steps_executed=steps_executed,
        done_verified=False,
        ui_epoch=last_ui_epoch,
        active_window=last_active_window,
        available=True,
        steering=all_steering or None,
    )
