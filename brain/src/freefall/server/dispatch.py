"""Per-run bridge from the streaming planner to an acknowledging client."""

import asyncio
import sys
import uuid
from io import BytesIO

from PIL import Image
from ..act.quartz import DryRunBackend
from ..act.executor import Executor, ExecResult
from ..brain.loop import Brain
from ..clock import ActionTiming
from ..commands import MUTATING, POINTER, Command, Target, parse_line
from ..safety.gate import SafetyGate
from ..trace import current_trace


def target(cmd, frame):
    if cmd.verb not in POINTER:
        return None
    a = cmd.args
    if "x" not in a and "x1" not in a:
        return None
    return dict(
        x=a.get("x", a.get("x1")),
        y=a.get("y", a.get("y1")),
        display=frame.meta.get("display", 0),
    )


def _center(el: dict) -> tuple[int, int] | None:
    try:
        x, y = float(el.get("x", 0)), float(el.get("y", 0))
        w, h = float(el.get("w", 0)), float(el.get("h", 0))
    except (TypeError, ValueError):
        return None
    return round(x + w / 2), round(y + h / 2)


def _match_ui(elements: list[dict], needle: str, *, target_id: str | None = None) -> dict | None:
    needle = needle.strip().lower()
    if target_id is not None:
        wanted = target_id.strip().lower().removeprefix("#")
        for el in elements:
            if str(el.get("id", "")).strip().lower().removeprefix("#") == wanted:
                return el
        return None
    if not needle:
        return None
    for field in ("title", "value", "description", "id"):
        for el in elements:
            if str(el.get(field) or "").strip().lower() == needle:
                return el
    for el in elements:
        for field in ("title", "value", "description", "id"):
            if needle in str(el.get(field) or "").lower():
                return el
    return None


async def _locate_via_grounder(session, label: str) -> tuple[int, int] | None:
    """Ask the local 1-shot grounder (Deixis-0.8B / Holo) for (x, y) without dispatching."""
    pointer = session.pointer()
    if pointer is None:
        return None
    ground = getattr(pointer, "ground", pointer)
    if not callable(getattr(ground, "point", None)):
        return None
    found: list[tuple[int, int]] = []

    async def _capture(line: str) -> bool:
        parts = line.split()
        if len(parts) >= 3 and parts[0] in ("click", "double"):
            try:
                found.append((int(parts[1]), int(parts[2])))
                return True
            except ValueError:
                return False
        return False

    try:
        res = await ground.point(
            f'Click "{label}"',
            frames=session.ring,
            dispatch=_capture,
        )
    except Exception:
        return None
    if getattr(res, "status", None) == "done" and found:
        return found[0]
    return None


async def _ocr_center(session, needle: str) -> tuple[int, int] | None:
    res = await session.ocr_query(query=needle)
    low = needle.strip().lower()
    el = next(
        (
            line
            for line in ((res or {}).get("lines") or [])
            if isinstance(line, dict) and low in str(line.get("text", "")).lower()
        ),
        None,
    )
    return _center(el) if isinstance(el, dict) else None


async def _resolve_semantic(session, target_value) -> tuple[int, int] | None:
    """Self-healing semantic resolver: UIA -> OCR -> local Deixis-0.8B grounder."""
    if not isinstance(target_value, Target):
        return None
    if target_value.kind == "ui_id":
        elements = await session.ax_query() or []
        el = _match_ui(elements, "", target_id=target_value.value)
        return _center(el) if isinstance(el, dict) else None
    if target_value.kind == "ui":
        elements = await session.ax_query() or []
        el = _match_ui(elements, target_value.value)
        if isinstance(el, dict):
            pt = _center(el)
            if pt is not None:
                return pt
        # Fallback 1: offline Windows OCR (zero GPU, ~25 ms).
        pt = await _ocr_center(session, target_value.value)
        if pt is not None:
            return pt
        # Fallback 2: local 1-shot grounder (Deixis-0.8B ~150 ms, zero cloud tokens).
        return await _locate_via_grounder(session, target_value.value)
    if target_value.kind == "text":
        pt = await _ocr_center(session, target_value.value)
        if pt is not None:
            return pt
        # Fallback 1: UIA element title/value.
        elements = await session.ax_query() or []
        el = _match_ui(elements, target_value.value)
        if isinstance(el, dict):
            pt = _center(el)
            if pt is not None:
                return pt
        # Fallback 2: local 1-shot grounder (Deixis-0.8B).
        return await _locate_via_grounder(session, target_value.value)
    return None


async def _expect_matches(session, target_value, *, ocr: bool = True) -> bool:
    if not isinstance(target_value, Target):
        return False
    needle = target_value.value.strip().lower()
    if not needle:
        return False
    if target_value.kind in ("ui", "ui_id"):
        elements = await session.ax_query() or []
        if target_value.kind == "ui_id":
            return _match_ui(elements, "", target_id=target_value.value) is not None
        return _match_ui(elements, needle) is not None
    if target_value.kind == "text":
        if not ocr:
            return False  # an unchanged frame cannot read differently
        res = await session.ocr_query(query=target_value.value)
        return any(
            needle in str(line.get("text", "")).lower()
            for line in ((res or {}).get("lines") or [])
            if isinstance(line, dict)
        )
    if target_value.kind == "window":
        for event in reversed(session.recent_events):
            if needle in str(event.get("title") or "").lower():
                return True
        windows = await session.window_list()
        return any(needle in str(w.get("title") or "").lower() for w in windows if isinstance(w, dict))
    return False


async def _wait_expect(session, cmd: Command) -> bool:
    target_value = cmd.args.get("target")
    timeout_ms = int(cmd.args.get("timeout_ms") or 0) or 2000
    deadline = session.clock.now() + timeout_ms / 1000.0
    seen = None
    while True:
        frame = session.ring.newest()
        seq = frame.seq if frame is not None else None
        # The UIA and window probes always run; the OCR probe only for a
        # frame this loop has not read, since an unchanged screen reads the
        # same. The deadline is unchanged, so nothing fails earlier.
        if await _expect_matches(session, target_value, ocr=seq is None or seq != seen):
            return True
        seen = seq
        if session.clock.now() >= deadline:
            return False
        await asyncio.sleep(0.06)


def stale(cmd, frame, latest, now):
    point = target(cmd, frame)
    if not point or latest is frame or now - frame.t <= 1.5:
        return False
    if (frame.width, frame.height, frame.meta.get("display")) != (
        latest.width,
        latest.height,
        latest.meta.get("display"),
    ):
        return True
    if frame.jpeg == latest.jpeg:
        return False
    x, y = point["x"], point["y"]
    u, v = cmd.args.get("x2", x), cmd.args.get("y2", y)
    box = (min(x, u) - 8, min(y, v) - 8, max(x, u) + 9, max(y, v) + 9)
    fseq = getattr(frame, "seq", None)
    lseq = getattr(latest, "seq", None)
    if isinstance(fseq, int) and isinstance(lseq, int) and lseq == fseq + 1:
        changed = latest.meta.get("changed_rect")
        if isinstance(changed, (list, tuple)) and len(changed) == 4:
            cx, cy, cw, ch = changed
            if cw >= 0 and ch >= 0 and (
                cx + cw <= box[0] or box[2] <= cx or cy + ch <= box[1] or box[3] <= cy
            ):
                return False

    def pixels(f):
        with Image.open(BytesIO(f.jpeg), formats=["JPEG"]) as im:
            return im.crop(box).tobytes()

    return pixels(frame) != pixels(latest)


class WireGate(SafetyGate):
    def __init__(self, session, decider):
        self.s = session
        cfg = session.cfg
        super().__init__(
            decider,
            live=session.mode != "dry-run",
            confirm=self.ask,
            threshold=cfg.risk_threshold,
            timeout_s=cfg.risk_timeout_s,
            approval_mode=getattr(session, "approval_mode", "per-task"),
        )

        self.held = session.held
        self._task_approved = bool(getattr(session, "_task_approved", False))
        self._task_label = str(getattr(session, "_task_label", "") or "")

    async def ask(self, cmd, verdict):
        s = self.s
        key = uuid.uuid4().hex
        await s.label("Waiting for you")
        base_summary = cmd.raw + (" (held: " + ", ".join(sorted(self.held)) + ")" if self.held else "")
        if self.approval_mode == "per-task":
            task_label = self._task_label or getattr(s, "_task_label", "")
            if task_label:
                summary = f"Approve task once: {task_label} (first step: {base_summary})"
            else:
                summary = f"Approve task once ({base_summary})"
        else:
            summary = base_summary
        approved = await s.request(
            key,
            "confirm.request",
            60,
            confirm_id=key,
            cmd_id=s.cmd_id,
            summary=summary,
            countdown_s=60,
        )
        await s.label("Working")
        return approved is True

    async def finalize(self, cmd, v):
        self.approval_mode = getattr(self.s, "approval_mode", self.approval_mode)
        self._task_approved = bool(getattr(self.s, "_task_approved", self._task_approved))
        self._task_label = str(getattr(self.s, "_task_label", self._task_label) or "")
        v = await self.recheck_skipped(cmd, v)
        v = self.ordered_verdict(cmd, v)
        s = self.s
        await s.emit(
            "computer.safety.finished",
            cmd_id=s.cmd_id,
            outcome="block" if v.action == "deny" else v.action,
            risk=v.risk,
            reason=v.reason,
        )
        res = await super().finalize(cmd, v)
        if self._task_approved:
            self.s._task_approved = True
        return res


class DryRunOnly(ValueError):
    """A scripted (fake:) planner asked to act outside dry-run."""

    MESSAGE = ("The Demo model is scripted and runs in dry-run only. "
               "Switch to Dry-run, or pick a real model for Background or Drive.")

    def __init__(self, message: str = MESSAGE):
        super().__init__(message)


SCRIPTED_VENDORS = {"fake"}


def scripted(spec: str | None) -> bool:
    """True for providers that replay a fixed script instead of looking at the screen."""
    return (spec or "").partition(":")[0].strip().lower() in SCRIPTED_VENDORS


def _local_backend(session):
    if session.mode != "dry-run" and sys.platform == "win32":
        if session.mode == "background" and session.target_app:
            from ..act.windows_bg import WindowsBackgroundBackend

            return WindowsBackgroundBackend(session.target_app), True
        if session.mode == "drive":
            from ..act.windows import WindowsBackend

            return WindowsBackend(), True
    return DryRunBackend(), False


class WireSink(Executor):
    def __init__(self, session, scripted=False):
        backend, live = _local_backend(session) if session.local else (DryRunBackend(), False)
        super().__init__(backend, session.clock, live=live)
        self.s = session
        # Set when a scripted planner drives this sink: its lines never leave dry-run.
        self.scripted = scripted

    async def _semantic_local(self, cmd: Command, frame) -> ExecResult:
        s = self.s
        target_value = cmd.args["target"]
        center = await _resolve_semantic(s, target_value)
        if center is None:
            if s.mode == "dry-run":
                return ExecResult(cmd, posted_t=s.clock.now())
            return ExecResult(cmd, error=f"semantic target not found: {target_value}")
        x, y = center
        sub = Command(
            "click", {"x": x, "y": y, "button": "left", "count": 1}, cmd.raw, cmd.index
        )
        res = await super().execute(sub, frame)
        if res.error is None and cmd.verb == "type":
            typing = Command("type", {"text": cmd.args.get("text", "")}, cmd.raw, cmd.index)
            res = await super().execute(typing, frame)
        res.command = cmd
        return res

    async def _send_remote(self, cmd: Command, frame) -> ExecResult:
        s = self.s
        if stale(cmd, frame, s.ring.newest(), s.clock.now()):
            return ExecResult(cmd, error="stale_target")
        if cmd.verb == "inspect":
            await s.emit(
                "ink.draw", shape="rect", params=cmd.args, color="#4285ff", ttl_ms=1200
            )
        item = dict(
            cmd_id=s.cmd_id,
            line=cmd.raw,
            seq=frame.seq,
            frame_seq=frame.seq,
            mode=s.mode,
        )
        if point := target(cmd, frame):
            item["target"] = point
        await s.label("Working")
        reply = await s.request(s.cmd_id, "computer.commands", 30, cmds=[item])
        if not reply or reply.get("ok") is not True:
            return ExecResult(
                cmd, error=(reply or {}).get("error") or "no acknowledgement"
            )
        if cmd.verb in MUTATING:
            s.acted.append((s.clock.now(), cmd.verb, cmd.raw))
        return ExecResult(cmd, posted_t=s.clock.now())

    async def execute(self, cmd, frame):
        s = self.s
        if self.scripted and not s.scripted_ok(s.mode):
            return ExecResult(cmd, error="dry_run_only")
        if cmd.verb == "say":
            await s.emit("say", text=cmd.args["text"])
        if cmd.verb in ("task", "note"):
            await s.publish_tasks()
        if cmd.verb == "wait_settle" and s.local:
            await s.wait_settle(cmd.args.get("quiet_ms", 120), cmd.args.get("max_ms", 1200))
            return ExecResult(cmd, posted_t=s.clock.now())
        if cmd.verb == "clipboard":
            if s.mode == "dry-run":
                return ExecResult(cmd, posted_t=s.clock.now())
            res = await s._call("clipboard", subop="write", text=cmd.args["text"])
            if isinstance(res, dict) and res.get("ok") is False:
                return ExecResult(cmd, error=str(res.get("error") or "clipboard write failed"))
            s.acted.append((s.clock.now(), cmd.verb, cmd.raw))
            return ExecResult(cmd, posted_t=s.clock.now())
        if cmd.verb == "focus":
            if s.mode == "dry-run":
                return ExecResult(cmd, posted_t=s.clock.now())
            res = await s._call("window", subop="focus", target=cmd.args["text"])
            if isinstance(res, dict) and res.get("ok") is False:
                return ExecResult(
                    cmd, error=str(res.get("error") or f"window not found: {cmd.args['text']}")
                )
            s.acted.append((s.clock.now(), cmd.verb, cmd.raw))
            return ExecResult(cmd, posted_t=s.clock.now())
        if cmd.verb == "expect":
            if await _wait_expect(s, cmd):
                return ExecResult(cmd, posted_t=s.clock.now())
            return ExecResult(cmd, error=f"expect timed out waiting for {cmd.args.get('target')}")
        if s.local:
            if cmd.verb == "wait_change":
                await s.ring.wait_for(
                    lambda f: f.seq > frame.seq, max(0.05, cmd.args["ms"] / 1000.0)
                )
                return ExecResult(cmd, posted_t=s.clock.now())
            if cmd.verb == "wait_ui":
                needle = cmd.args["text"].lower()
                deadline = s.clock.now() + cmd.args["ms"] / 1000.0
                seen = None
                while s.clock.now() < deadline:
                    frame = s.ring.newest()
                    seq = frame.seq if frame is not None else None
                    if seq is None or seq != seen:
                        # OCR is only worth another round trip for a frame this
                        # loop has not read: an unchanged screen reads the same.
                        seen = seq
                        hits = await s.ocr_query(query=needle)
                        if hits and hits.get("lines"):
                            return ExecResult(cmd, posted_t=s.clock.now())
                    # Wake on the next frame instead of polling: the wait is
                    # bounded by the old 80 ms cadence so a static screen keeps
                    # the same deadline behaviour.
                    await s.ring.wait_for(
                        lambda f, prior=seen: prior is None or f.seq > prior, 0.08
                    )
                return ExecResult(cmd, error=f"wait_ui timed out waiting for {cmd.args['text']!r}")
            if cmd.verb in ("click", "type") and "target" in cmd.args:
                return await self._semantic_local(cmd, frame)
            return await super().execute(cmd, frame)
        s.validate_mode(s.mode)
        if cmd.verb in ("click", "type") and "target" in cmd.args:
            target_value = cmd.args["target"]
            center = await _resolve_semantic(s, target_value)
            if center is not None:
                x, y = center
                if cmd.verb == "click":
                    cmd = Command(
                        "click",
                        {"x": x, "y": y, "button": "left", "count": 1},
                        f"click {x} {y}",
                        cmd.index,
                        source=cmd.raw,
                    )
                else:
                    focus = Command(
                        "click",
                        {"x": x, "y": y, "button": "left", "count": 1},
                        f"click {x} {y}",
                        cmd.index,
                        source=cmd.raw,
                    )
                    focus_res = await self._send_remote(focus, frame)
                    if focus_res.error:
                        return ExecResult(cmd, error=focus_res.error)
                    text = str(cmd.args.get("text", "")).replace("\\", "\\\\").replace('"', '\\"')
                    cmd = Command(
                        "type", {"text": cmd.args.get("text", "")}, f'type "{text}"', cmd.index, source=cmd.raw
                    )
            elif s.mode == "dry-run":
                return ExecResult(cmd, posted_t=s.clock.now())
        res = await self._send_remote(cmd, frame)
        if res.error and cmd.verb == "wait_settle":
            # Older clients do not know wait_settle yet: settle on the ring instead.
            await s.wait_settle(cmd.args.get("quiet_ms", 120), cmd.args.get("max_ms", 1200))
            return ExecResult(cmd, posted_t=s.clock.now())
        return res


class SessionBrain(Brain):
    async def _dispatch(self, cmd, timing, frame, assessment=None):
        if cmd.verb == "point":
            # Not sent to the client: the pointer lane returns lines, and each
            # one comes back through this method (cmd id, gate, client ack).
            return await Brain._dispatch(self, cmd, timing, frame, assessment)
        s = self.executor.s
        if self.interrupted.is_set() or self.killswitch.stopped:
            if assessment:
                assessment.cancel()
            return
        if not s.local:
            self.executor.held.keys = list(s.state.get("held", []))
        s.serial += 1
        s.cmd_id = f"c_{s.serial:012d}"
        await s.emit("computer.safety.started", cmd_id=s.cmd_id)
        await super()._dispatch(cmd, timing, frame, assessment)
        timing.extra["cmd_id"] = s.cmd_id
        await self.report(timing)
        error = timing.extra.get("error")
        if error or timing.extra.get("verdict") == "deny":
            self._done_summary = None
            self.interrupt("command rejected")
            if error == "stale_target":
                if not await s.ring.wait_for(lambda f: f.seq > frame.seq, 5):
                    self.killswitch.trigger("no fresh frame")
            else:
                self.killswitch.trigger("command failed or denied")

    async def report(self, timing):
        c = timing.clocks()
        await self.executor.s.emit(
            "clock.report",
            cmd_id=timing.extra["cmd_id"],
            obs=c["observation"],
            net=c["transport"],
            inf=c["inference"],
            line=c["line"],
            disp=c["dispatch"],
            app=c["app_response"],
            fb=c["feedback"],
        )

    async def report_updates(self):
        """Re-send clocks that gained app response or feedback since."""
        for t in self.timings:
            if t.app_response_t is not None and t.extra.get("reported") != (
                t.app_response_t,
                t.feedback_t,
            ):
                await self.report(t)
                t.extra["reported"] = (t.app_response_t, t.feedback_t)

    async def _turn(self, turn):
        result = await super()._turn(turn)
        await self.report_updates()
        return result

    async def run(self, task):
        result = await super().run(task)
        await self.report_updates()
        return result

    async def raw(self, lines):
        frame = self.ring.newest()
        if not frame or not lines:
            raise ValueError("need a frame and at least one command")
        trace = current_trace()
        if trace is not None:
            now = self.clock.now()
            trace.note(frame_seq=frame.seq, frame_t=round(frame.t, 3))
            trace.add_ms("frame_age_ms", max(0.0, (now - frame.t) * 1000.0))
        commands = [
            parse_line(line, width=frame.width, height=frame.height) for line in lines
        ]
        for idx, (c, line) in enumerate(zip(commands, lines), 1):
            if "\n" in line or "\r" in line:
                raise ValueError(f"invalid command batch: line {idx} contains newline ({line!r})")
            if not isinstance(c, Command):
                reason = getattr(c, "reason", "unrecognized command")
                raise ValueError(f"invalid command batch: line {idx} ({line!r}): {reason}")
        self.task = "Direct commands"
        # Assess the whole batch at once so the gate's model calls overlap
        # instead of running one per step; rules still deny per command and
        # finalize (confirm prompts) still runs in command order below. Lines
        # after a hard deny never run, so they are not assessed either.
        context = f"Task: {self.task}\nRecent: {'; '.join(self.confirmed[-4:])}"
        blocked = next(
            (
                index
                for index, cmd in enumerate(commands)
                if (rule := self.gate.rule_check(cmd)) is not None and rule.action == "deny"
            ),
            None,
        )
        assessed = commands if blocked is None else commands[: blocked + 1]
        assessments = [
            asyncio.ensure_future(self.gate.assess(cmd, frame, context)) for cmd in assessed
        ]
        try:
            for i, cmd in enumerate(commands, 1):
                if self.interrupted.is_set():
                    break
                step_frame = frame if i == 1 else (self.ring.newest() or frame)
                t = self.clock.now()
                await self._dispatch(
                    cmd,
                    ActionTiming(1, i, cmd.raw, step_frame.t, t, t, t, t),
                    step_frame,
                    assessments[i - 1] if i <= len(assessments) else None,
                )
                if self.interrupted.is_set() or self.timings[-1].extra["verdict"] == "deny":
                    break
        finally:
            for assessment in assessments:
                assessment.cancel()
        return self.confirmed
