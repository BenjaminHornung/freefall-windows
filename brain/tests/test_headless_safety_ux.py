"""High-value 80/20 tests for headless Drive safety UX (Ticket A2)."""
from __future__ import annotations

import asyncio
import json
from io import BytesIO

from PIL import Image

from freefall.commands import parse_line
from freefall.config import Config
from freefall.safety.gate import SafetyGate
from freefall.server import session as session_module
from freefall.server.session import Session
from freefall.types import Frame

CONFIRM_HINT = (
    "hint: pass --approval-mode auto or FREEFALL_APPROVAL_MODE=auto "
    "for headless Drive drag/hold/paste"
)


def _jpeg() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 240), (40, 90, 180)).save(buf, "JPEG", quality=80)
    return buf.getvalue()


class _HeadlessWs:
    """Fake headless client: acknowledges commands and records confirm prompts."""

    def __init__(self, session: Session):
        self.session = session
        self.confirm_summaries: list[str] = []
        self.commands: list[str] = []

    async def send(self, payload) -> None:
        if not isinstance(payload, str):
            return
        event = json.loads(payload)
        kind, data = event["type"], event["data"]
        reply = None
        if kind == "computer.commands":
            cmds = data.get("cmds", [])
            self.commands.extend(str(c.get("line") or "") for c in cmds)
            reply = {
                "type": "computer.command.results",
                "data": {
                    "results": [
                        {"cmd_id": c["cmd_id"], "at": 1, "ok": True, "error": ""}
                        for c in cmds
                    ]
                },
            }
        elif kind == "confirm.request":
            self.confirm_summaries.append(str(data.get("summary") or ""))
            reply = {
                "type": "confirm.reply",
                "data": {"confirm_id": data["confirm_id"], "approved": False},
            }
        if reply is not None:
            reply.update({"id": "r_" + kind, "session": self.session.id, "ts": 1.0})
            await self.session.receive(json.dumps(reply))


def _headless_session() -> tuple[Session, _HeadlessWs]:
    sess = Session(Config(decider="local"))
    ws = _HeadlessWs(sess)
    sess.ws = ws
    sess.local = False
    sess.mode = "drive"
    sess.modes = {"dry-run", "background", "drive"}
    sess.consent = True
    sess.approval_mode = "per-action"
    sess.capabilities = set()
    sess.ring.push(Frame(_jpeg(), 320, 240, 1.0), seq=1)
    return sess, ws


def test_session_copy_allows_paste_without_prompt_while_unknown_clipboard_asks():
    async def run():
        # Unknown clipboard content still requires confirmation.
        sess, ws = _headless_session()
        try:
            unknown = await sess.call("act", lines=["press ctrl+v"], wait_change_ms=0)
            assert len(ws.confirm_summaries) == 1
            assert "denied" in unknown[0].lower()
            assert "clipboard contents are unknown" in unknown[0]
            assert CONFIRM_HINT in unknown[0]

            # Copy from Excel, then paste in Paint (separate acts in one session).
            ws.confirm_summaries.clear()
            ws.commands.clear()
            copied = await sess.call("act", lines=["press ctrl+c"], wait_change_ms=0)
            assert "ok" in copied[0]
            assert sess._clipboard_known_safe is True
            pasted = await sess.call("act", lines=["press ctrl+v"], wait_change_ms=0)
            assert "ok" in pasted[0]
            assert ws.confirm_summaries == []
            assert ws.commands == ["press ctrl+c", "press ctrl+v"]
        finally:
            await sess.close()

        # Same-batch pre-assessment works for both ctrl+c and cmd+c copies.
        for copy_line in ("press ctrl+c", "press cmd+c"):
            batch_sess, batch_ws = _headless_session()
            try:
                batch = await batch_sess.call(
                    "act", lines=[copy_line, "press ctrl+v"], wait_change_ms=0
                )
                assert all("(ok" in line for line in batch), batch
                assert batch_ws.confirm_summaries == []
                assert batch_ws.commands == [copy_line, "press ctrl+v"]
            finally:
                await batch_sess.close()

    asyncio.run(run())


def test_clipboard_changed_by_someone_else_asks_before_the_paste(monkeypatch):
    clipboard = {"sequence": 100}
    monkeypatch.setattr(
        session_module, "_clipboard_sequence_number", lambda: clipboard["sequence"]
    )
    monkeypatch.setattr(session_module, "CLIPBOARD_COPY_SETTLE_S", 0.02)

    class _ChangingClipboardWs(_HeadlessWs):
        async def send(self, payload) -> None:
            await super().send(payload)
            if isinstance(payload, str) and json.loads(payload)["type"] == "computer.commands":
                if self.commands[-1] == "press escape":
                    change_clipboard()  # The user copies something else meanwhile.
                elif self.commands[-1] == "press ctrl+c":
                    # The app fills the clipboard only after ctrl+c was acknowledged.
                    asyncio.get_running_loop().call_soon(change_clipboard)

    def change_clipboard() -> None:
        clipboard["sequence"] += 1

    async def write_clipboard(_op, text=None):
        change_clipboard()
        return {"ok": True}

    async def run():
        sess, _ = _headless_session()
        ws = sess.ws = _ChangingClipboardWs(sess)
        sess._local_clipboard_op = write_clipboard

        async def prompts_for(*lines: str) -> int:
            ws.confirm_summaries.clear()
            await sess.call("act", lines=list(lines), wait_change_ms=0)
            return len(ws.confirm_summaries)

        try:
            await sess.call("clipboard", subop="write", text="report")
            assert await prompts_for("press ctrl+v") == 0
            assert await prompts_for('clipboard "table"', "press ctrl+v") == 0
            change_clipboard()
            assert await prompts_for("press ctrl+v") == 1

            await sess.call("clipboard", subop="write", text="report")
            assert await prompts_for("press escape", "press ctrl+v") == 1

            assert await prompts_for("press ctrl+c", "press ctrl+v") == 0
            await asyncio.sleep(0.1)
            assert await prompts_for("press ctrl+v") == 0
            change_clipboard()
            assert await prompts_for("press ctrl+v") == 1
        finally:
            await sess.close()

    asyncio.run(run())


def test_dangerous_clipboard_clears_trust_and_hard_denies():
    async def run():
        gate = SafetyGate(None, live=True)
        safe = await gate.check(parse_line('clipboard "ordinary text"'))
        assert safe.action == "allow"
        assert gate.clipboard_known_safe is True

        bad = await gate.check(parse_line('clipboard "rm -rf /"'))
        assert bad.action == "deny"
        assert "dangerous shell text" in bad.reason
        assert "--approval-mode" not in bad.reason
        assert gate.clipboard_known_safe is False

    asyncio.run(run())


def test_unconfirmed_confirm_verdicts_are_denied_with_actionable_hint():
    async def run():
        # No interactive confirm UI replied (headless per-action).
        gate = SafetyGate(None, live=True, approval_mode="per-action")
        for line in ("drag 10 10 50 50", "hold mouse"):
            verdict = await gate.check(parse_line(line))
            assert verdict.action == "deny"
            assert "not confirmed" in verdict.reason
            assert CONFIRM_HINT in verdict.reason

        # Confirm callback returns False (denied or timed out).
        async def deny(cmd, verdict):
            return False

        denied_gate = SafetyGate(
            None, live=True, approval_mode="per-action", confirm=deny
        )
        denied = await denied_gate.check(parse_line("hold mouse"))
        assert denied.action == "deny"
        assert CONFIRM_HINT in denied.reason

        # Hard deny rules stay denied and never suggest loosening approval mode.
        for mode in ("auto", "per-action"):
            hard_gate = SafetyGate(None, live=True, approval_mode=mode)
            for line, expected in (
                ("press win+l", "locks the Windows screen"),
                ('type "rm -rf /"', "dangerous shell text"),
                ('clipboard "sudo rm -rf /"', "dangerous shell text"),
            ):
                verdict = await hard_gate.check(parse_line(line))
                assert verdict.action == "deny"
                assert expected in verdict.reason
                assert "not confirmed" not in verdict.reason
                assert "--approval-mode" not in verdict.reason
                assert "FREEFALL_APPROVAL_MODE" not in verdict.reason

    asyncio.run(run())

