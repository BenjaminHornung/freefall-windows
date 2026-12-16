"""Perf: the safety gate stops paying for risk scores its verdict ignores.

A live auto-approving session (`auto`, or `per-task` once the user approved the
task) allows whatever the risk model would have asked about, so the model call
is skipped. A batch of commands is assessed in one concurrent pass instead of
one model call per step, while confirm prompts still come in command order and
hard deny rules still cut the batch short.
"""
from __future__ import annotations

import asyncio
import json
import time
from io import BytesIO

from PIL import Image

from freefall.commands import parse_line
from freefall.config import Config
from freefall.decide.base import Answer
from freefall.safety.gate import SafetyGate
from freefall.server.session import Session
from freefall.types import Frame


class _CountingDecider:
    """Risk decider double: counts calls, fixed latency, fixed score."""

    name = "counting-decider"

    def __init__(self, *, latency_ms: float = 0.0, score: float = 4.0, stagger: bool = False):
        self.calls: list[str] = []
        self.completed: list[str] = []
        self.latency_ms = latency_ms
        self.score = score
        self.stagger = stagger

    async def decide(self, questions, *, text: str = "", images=()):
        self.calls.append(text)
        delay = self.latency_ms / 1000.0
        if self.stagger and " 10 " in text:
            delay += 0.05  # the first command answers last
        if delay:
            await asyncio.sleep(delay)
        self.completed.append(text.splitlines()[0])
        return [Answer(questions[0].name, questions[0].kind, score=self.score)]


def _jpeg(w: int = 320, h: int = 240) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), (40, 90, 180)).save(buf, "JPEG", quality=80)
    return buf.getvalue()


class _GateWs:
    """Client double: acknowledges commands and approves confirm prompts."""

    def __init__(self, session: Session):
        self.session = session
        self.summaries: list[str] = []
        self.command_lines: list[str] = []

    async def send(self, payload):
        if not isinstance(payload, str):
            return
        event = json.loads(payload)
        kind, data = event["type"], event["data"]
        reply = None
        if kind == "computer.commands":
            self.command_lines.extend(c["line"] for c in data.get("cmds", []))
            reply = {
                "type": "computer.command.results",
                "data": {
                    "results": [
                        {"cmd_id": c["cmd_id"], "at": 1, "ok": True, "error": ""}
                        for c in data.get("cmds", [])
                    ]
                },
            }
        elif kind == "confirm.request":
            self.summaries.append(str(data.get("summary") or ""))
            reply = {
                "type": "confirm.reply",
                "data": {"confirm_id": data["confirm_id"], "approved": True},
            }
        if reply is not None:
            reply.update({"id": "r_" + kind, "session": self.session.id, "ts": 1.0})
            await self.session.receive(json.dumps(reply))


def _session(monkeypatch, decider, *, approval_mode: str = "per-action") -> tuple[Session, _GateWs]:
    import freefall.server.session as session_module

    monkeypatch.setattr(session_module, "get_decider", lambda spec, cfg: decider)
    sess = Session(Config(decider="local"))
    ws = _GateWs(sess)
    sess.ws = ws
    sess.local = False
    sess.mode = "background"
    sess.modes = {"dry-run", "background", "drive"}
    sess.capabilities = set()
    sess.approval_mode = approval_mode
    sess.ring.push(Frame(_jpeg(), 320, 240, 1.0), seq=1)
    return sess, ws


def test_live_auto_and_approved_task_skip_the_risk_decider():
    async def _run():
        decider = _CountingDecider()
        auto = SafetyGate(decider=decider, live=True, approval_mode="auto")
        assert (await auto.check(parse_line("click 10 10"))).action == "allow"
        assert decider.calls == [], "auto mode allows the click anyway"

        # hard deny rules run before any risk question and still win
        denied = await auto.check(parse_line("press win+l"))
        assert denied.action == "deny"
        assert decider.calls == []

        async def approve(cmd, verdict):
            return True

        approved = SafetyGate(
            decider=decider, live=True, approval_mode="per-task", confirm=approve
        )
        approved.reset_task_approval("Paint")
        first = await approved.check(parse_line("click 20 20"))
        assert first.action == "allow"
        assert len(decider.calls) == 1, "an unapproved per-task command is still assessed"
        approved._task_approved = True
        assert (await approved.check(parse_line("click 30 30"))).action == "allow"
        assert len(decider.calls) == 1, "the approved task reuses the gate's allowance"

        asked: list[str] = []

        async def record(cmd, verdict):
            asked.append(cmd.raw)
            return True

        strict = SafetyGate(
            decider=decider, live=True, approval_mode="per-action", confirm=record
        )
        assessment = await strict.assess(parse_line("click 40 40"))
        assert assessment.action == "confirm" and assessment.skipped is False
        assert len(decider.calls) == 2, "per-action still asks the risk model"
        assert (await strict.finalize(parse_line("click 40 40"), assessment)).action == "allow"
        assert asked == ["click 40 40"], "per-action asks the user once per action"

        # a dry run injects nothing, so the risk score cannot change the outcome
        dry = SafetyGate(decider=decider, live=False, approval_mode="auto")
        await dry.check(parse_line("click 50 50"))
        assert len(decider.calls) == 3

    asyncio.run(_run())


def test_withdrawn_approval_still_gets_a_risk_check():
    async def _run():
        decider = _CountingDecider()
        asked: list[str] = []

        async def approve(cmd, verdict):
            asked.append(cmd.raw)
            return True

        gate = SafetyGate(
            decider=decider, live=True, approval_mode="per-task", confirm=approve
        )
        gate._task_approved = True
        skipped = await gate.assess(parse_line("click 10 10"))
        assert skipped.action == "allow" and skipped.skipped is True
        assert decider.calls == []
        # the task ended before the verdict ran: the risk check happens now
        gate.reset_task_approval("Next task")
        final = await gate.finalize(parse_line("click 10 10"), skipped)
        assert len(decider.calls) == 1, "the withdrawn approval pays for the risk call"
        assert final.skipped is False
        assert asked == ["click 10 10"], "and the user is asked again"

    asyncio.run(_run())


def test_batch_assessment_overlaps_and_prompts_stay_in_command_order(monkeypatch):
    async def _run():
        lines = ["click 10 10", "click 40 40", "click 70 70", "click 100 100"]
        decider = _CountingDecider(latency_ms=100.0, stagger=True)
        sess, ws = _session(monkeypatch, decider, approval_mode="per-action")
        try:
            t0 = time.perf_counter()
            results = await sess.call("act", lines=lines, wait_change_ms=0)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            assert len(results) == len(lines)
            assert len(decider.calls) == len(lines)
            # concurrent: well under one 100 ms model call per command
            assert wall_ms < 0.6 * len(lines) * 100.0, wall_ms
            # the model answered out of order, the prompts did not
            assert [c.split()[-1] for c in decider.completed] != [
                line.split()[-1] for line in lines
            ]
            assert ws.summaries == lines, "confirm prompts follow command order"
        finally:
            await sess.close()

    asyncio.run(_run())


def test_batch_hard_deny_short_circuits_the_remaining_assessments(monkeypatch):
    async def _run():
        lines = ["click 10 10", 'type "rm -rf /tmp"', "click 70 70"]
        decider = _CountingDecider(latency_ms=0.0)
        sess, ws = _session(monkeypatch, decider, approval_mode="per-action")
        try:
            results = await sess.call("act", lines=lines, wait_change_ms=0)
            assert len(results) == 2, "nothing after a denied line runs"
            assert "denied" in results[-1].lower()
            assert ws.command_lines == ["click 10 10"], "the third line never runs"
            assert len(decider.calls) == 1, "the denied line never reaches the risk model"
            assert len(ws.summaries) == 1
        finally:
            await sess.close()

    asyncio.run(_run())
