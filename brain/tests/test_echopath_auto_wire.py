"""T07: auto-EchoPath learning and one-call verified auto_replay wiring."""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path

from PIL import Image

from freefall.config import Config
from freefall.server.echopath import EchoPathStore, WorkflowMacro
from freefall.server.session import Session
from freefall.types import Frame


def _jpeg(color: tuple[int, int, int] = (40, 90, 180), w: int = 320, h: int = 240) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "JPEG", quality=80)
    return buf.getvalue()


class _FakeBrain:
    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls: list[list[str]] = []

    async def raw(self, lines: list[str]) -> list[dict]:
        self.calls.append(list(lines))
        if self.responses:
            response = self.responses.pop(0)
            if callable(response):
                return response(lines)
            return response
        return [{"ok": True, "line": line} for line in lines]


class _FakeSession(Session):
    def __init__(
        self,
        store_path: Path,
        *,
        responses=None,
        ui_elements: list[dict] | None = None,
    ):
        super().__init__(Config(decider="local", log_sessions=False))
        self.capabilities = {"ax.query", "ax.act", "window.op"}
        self.ui_elements = list(ui_elements or [])
        self.windows_list = [
            {"id": 1, "title": "Invoices_2026.xlsx - Excel", "exe": "EXCEL.EXE", "rect": [0, 0, 320, 240]}
        ]
        self._fake_brain = _FakeBrain(responses)
        self._echopath = EchoPathStore(store_path)

    def brain(self, *, consume_steer: bool = True):
        return self._fake_brain

    async def fresh(self):
        return None

    async def ax_query(self, *, fresh: bool = False):
        return list(self.ui_elements)

    async def ocr_query(self):
        return {"lines": []}

    async def window_list(self):
        return list(self.windows_list)


def _prepare(sess: _FakeSession, *, exe: str = "EXCEL.EXE", title: str = "Invoices_2026.xlsx - Excel") -> None:
    sess.mode = "drive"
    sess.modes = {"dry-run", "drive"}
    sess.consent = True
    sess._epoch_tracker.foreground_exe = exe
    sess._epoch_tracker.foreground_title = title
    sess.ring.push(Frame(_jpeg(), 320, 240, sess.clock.now()), seq=1)


def _invoice_elements() -> list[dict]:
    return [
        {
            "id": "e1",
            "role": "Edit",
            "title": "Search",
            "automation_id": "SearchBox",
            "x": 10,
            "y": 10,
            "w": 120,
            "h": 24,
        },
        {
            "id": "e2",
            "role": "Button",
            "title": "Apply",
            "automation_id": "ApplyBtn",
            "x": 140,
            "y": 10,
            "w": 80,
            "h": 24,
        },
    ]


def _verified_invoice_macro(lifecycle: str = "verified") -> WorkflowMacro:
    return WorkflowMacro(
        macro_id=f"m_{lifecycle}_invoice_filter",
        name="Filter Invoices",
        process_name="EXCEL.EXE",
        preconditions={
            "window_title_substring": "Invoices",
            "required_selectors": [
                {"role": "Edit", "name": "Search", "automation_id": "SearchBox"},
                {"role": "Button", "name": "Apply", "automation_id": "ApplyBtn"},
            ],
        },
        steps=[
            {"action": "click", "line": 'click ui:"Search"'},
            {"action": "click", "line": "click ui#ApplyBtn"},
        ],
        lifecycle=lifecycle,  # type: ignore[arg-type]
        success_count=2,
    )


def test_auto_learning_promotes_clean_multi_step_act_batches(tmp_path: Path):
    async def _run():
        store_path = tmp_path / "macros.json"
        sess = _FakeSession(store_path)
        _prepare(sess)
        lines = ['click ui:"Search"', 'type ui#SearchBox "ACME"']

        first = await sess.call("act", lines=lines, goal_tag="Filter Invoices")
        assert isinstance(first, list) and len(first) == 2
        macros = sess._echopath.list_macros()
        assert len(macros) == 1
        macro = macros[0]
        assert macro.lifecycle == "candidate"
        assert macro.success_count == 1
        assert [step["line"] for step in macro.steps] == lines

        await sess.call("act", lines=lines, goal_tag="Filter Invoices")
        reloaded = EchoPathStore(store_path)
        promoted = reloaded.get(macro.macro_id)
        assert promoted is not None
        assert promoted.lifecycle == "verified"
        assert promoted.success_count == 2
        assert len(reloaded.list_macros()) == 1

    asyncio.run(_run())


def test_unclean_raw_or_secret_act_batches_are_never_recorded(tmp_path: Path):
    async def _run():
        scenarios = [
            (
                "error",
                ['click ui:"Search"', 'click ui:"Apply"'],
                [[{"ok": True}, {"ok": False, "error": "element_missing"}]],
            ),
            (
                "raw_pixel",
                ["click 100 200", "press enter"],
                None,
            ),
            (
                "secret",
                ['click ui:"Editor"', 'type "sk-proj-secret1234567890"'],
                None,
            ),
        ]
        for name, lines, responses in scenarios:
            store_path = tmp_path / f"{name}.json"
            sess = _FakeSession(store_path, responses=responses)
            _prepare(sess)
            await sess.call("act", lines=lines, goal_tag=f"Task {name}")
            assert sess._echopath.list_macros() == [], name
            assert not store_path.exists(), name

    asyncio.run(_run())


def test_auto_replay_verified_macro_zero_llm_and_selector_gate(tmp_path: Path):
    async def _run():
        store_path = tmp_path / "macros.json"
        sess = _FakeSession(store_path, ui_elements=_invoice_elements())
        _prepare(sess)
        macro = sess._echopath.upsert(_verified_invoice_macro("verified"))
        expected_lines = ['click ui:"Search"', "click ui#ApplyBtn"]

        res = await sess.call("macro", subop="auto_replay", goal="Filter Invoices")
        assert res == {
            "ok": True,
            "matched": True,
            "replayed": True,
            "macro_id": macro.macro_id,
            "passed": True,
            "steps": 2,
        }
        assert sess._fake_brain.calls == [expected_lines]
        updated = sess._echopath.get(macro.macro_id)
        assert updated is not None
        assert updated.lifecycle == "verified"
        assert updated.success_count == 3
        assert len(sess._echopath.list_macros()) == 1

        # Wrong process: no match, zero side effects.
        res_proc = await sess.call(
            "macro", subop="auto_replay", goal="Filter Invoices", process_name="WINWORD.EXE"
        )
        assert res_proc["matched"] is False
        assert res_proc["replayed"] is False
        assert len(sess._fake_brain.calls) == 1

        # Wrong goal: no match, zero side effects.
        res_goal = await sess.call("macro", subop="auto_replay", goal="Close Everything")
        assert res_goal["matched"] is False
        assert res_goal["replayed"] is False
        assert len(sess._fake_brain.calls) == 1

        # Missing required UIA selector on live screen: fail-closed, zero side effects.
        sess.ui_elements = [e for e in _invoice_elements() if e.get("automation_id") == "SearchBox"]
        res_missing = await sess.call("macro", subop="auto_replay", goal="Filter Invoices")
        assert res_missing == {
            "ok": True,
            "matched": False,
            "replayed": False,
            "reason": "no verified macro matched",
        }
        assert len(sess._fake_brain.calls) == 1

    asyncio.run(_run())


def test_auto_replay_refuses_candidate_macro(tmp_path: Path):
    async def _run():
        sess = _FakeSession(tmp_path / "macros.json", ui_elements=_invoice_elements())
        _prepare(sess)
        sess._echopath.upsert(_verified_invoice_macro("candidate"))
        res = await sess.call("macro", subop="auto_replay", goal="Filter Invoices")
        assert res == {
            "ok": True,
            "matched": False,
            "replayed": False,
            "reason": "no verified macro matched",
        }
        assert sess._fake_brain.calls == []

    asyncio.run(_run())


def test_auto_replay_refuses_quarantined_macro(tmp_path: Path):
    async def _run():
        sess = _FakeSession(tmp_path / "macros.json", ui_elements=_invoice_elements())
        _prepare(sess)
        sess._echopath.upsert(_verified_invoice_macro("quarantined"))
        res = await sess.call("macro", subop="auto_replay", goal="Filter Invoices")
        assert res == {
            "ok": True,
            "matched": False,
            "replayed": False,
            "reason": "no verified macro matched",
        }
        assert sess._fake_brain.calls == []

    asyncio.run(_run())


def test_office_dry_run_guard_reads_mutating_ops_constant(tmp_path: Path, monkeypatch):
    from freefall.server import office_com

    async def _run():
        sess = _FakeSession(tmp_path / "macros.json")
        assert sess.mode == "dry-run"
        monkeypatch.setattr(
            office_com,
            "MUTATING_OFFICE_OPS",
            frozenset({"excel_custom_mut"}),
            raising=False,
        )
        res = await sess.call("office", subop="excel_custom_mut")
        assert res["ok"] is False
        assert res["code"] == "dry_run_only"

    asyncio.run(_run())
