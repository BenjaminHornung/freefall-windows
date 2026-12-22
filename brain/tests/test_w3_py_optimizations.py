"""High-value tests for Wave 3 Python optimizations (bare UIA-first point, EchoPath program replay, numpad keys, Grounder decode reuse)."""
from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace

from PIL import Image

from freefall.act.keys import WIN_VK_CODES, normalize_key
from freefall.commands import Command, parse_line
from freefall.point import grounder as grounder_mod
from freefall.point.grounder import GroundPointer
from freefall.server.dispatch import _point_labels, _uia_point_line
from freefall.server.echopath import EchoPathStore, WorkflowMacro
from freefall.server.session import Session
from freefall.config import Config


def _sample_jpeg(width: int = 1200, height: int = 800) -> bytes:
    img = Image.new("RGB", (width, height), color=(240, 240, 240))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def test_bare_label_point_labels_and_uia_first_guards():
    assert _point_labels("Speichern") == ["Speichern"]
    assert _point_labels("Dividieren durch") == ["Dividieren durch"]
    assert _point_labels("Save button") == ["Save button", "Save"]

    # Non-click gestures, spatial relations, colors, and long descriptions stay on visual lanes.
    for blocked in (
        "double-click Save",
        "right-click File",
        "drag slider to 50%",
        "button next to Save",
        "red",
        "red color",
        "close Save dialog",
        "small blue icon in the top right corner",
    ):
        assert _point_labels(blocked) == [], f"must not route bare/blocked phrase {blocked!r}"

    frame = SimpleNamespace(width=1920, height=1200)
    elements = [
        {
            "id": "e1",
            "role": "Button",
            "title": "Dividieren durch",
            "box": [400, 300, 80, 50],
            "enabled": True,
            "patterns": ["invoke"],
        },
        {
            "id": "e2",
            "role": "Button",
            "title": "Löschen",
            "box": [500, 300, 80, 50],
            "enabled": True,
            "patterns": ["invoke"],
        },
    ]
    assert _uia_point_line("Dividieren durch", elements, frame) == 'click ui:"Dividieren durch"'
    assert _uia_point_line("Delete", elements, frame) is None  # destructive requires literal match


def test_numpad_arithmetic_keys_parse_and_map_to_windows_vks():
    expected = {
        "divide": ("numpad_divide", 0x6F),
        "numpad_divide": ("numpad_divide", 0x6F),
        "multiply": ("numpad_multiply", 0x6A),
        "add": ("numpad_add", 0x6B),
        "subtract": ("numpad_subtract", 0x6D),
    }
    for raw, (canonical, vk) in expected.items():
        assert normalize_key(raw) == canonical
        assert WIN_VK_CODES[canonical] == vk
        cmd = parse_line(f"press {raw}")
        assert isinstance(cmd, Command)
        assert cmd.args["keys"] == [canonical]


def test_echopath_auto_replay_falls_back_to_verified_cross_app_program(tmp_path):
    async def run():
        store = EchoPathStore(tmp_path / "macros.json")
        macro = WorkflowMacro(
            macro_id="prog_calc_1",
            name="Rechner oeffnen und berechnen",
            process_name="CalculatorApp.exe",
            preconditions={},
            kind="program",
            lifecycle="verified",
            steps=[
                {"op": "window", "args": {"op": "focus", "target": "calc.exe"}},
                {"op": "act", "args": {"lines": ["wait 10"]}},
            ],
        )
        store._macros[macro.macro_id] = macro
        store._save(macro.macro_id)

        session = Session(Config(provider="fake", decider="fake"))
        session.mode = "dry-run"
        session._echopath = store
        res = await session.call(
            "macro",
            subop="auto_replay",
            goal="Rechner oeffnen und berechnen",
            process_name="notepad.exe",
            window_title="Unbenannt",
        )
        assert res["matched"] is True
        assert res["macro_id"] == "prog_calc_1"

        # Adding a second verified program for the same goal must fail closed.
        macro2 = WorkflowMacro(
            macro_id="prog_calc_2",
            name="Rechner oeffnen und berechnen",
            process_name="CalculatorApp.exe",
            preconditions={},
            kind="program",
            lifecycle="verified",
            steps=[
                {"op": "window", "args": {"op": "focus", "target": "calc.exe"}},
            ],
        )
        store._macros[macro2.macro_id] = macro2
        store._save(macro2.macro_id)
        amb = await session.call(
            "macro",
            subop="auto_replay",
            goal="Rechner oeffnen und berechnen",
            process_name="notepad.exe",
            window_title="Unbenannt",
        )
        assert amb["matched"] is False
        await session.close()

    asyncio.run(run())


def test_grounder_strip_hit_skips_full_frame_b64_and_cascade_decodes_frame_once(monkeypatch):
    full_jpeg = _sample_jpeg(1200, 800)
    frame = SimpleNamespace(jpeg=full_jpeg, width=1200, height=800, seq=1)
    frames = SimpleNamespace(newest=lambda: frame)

    b64_inputs: list[int] = []
    real_b64 = grounder_mod.base64.b64encode

    def spy_b64(data: bytes):
        b64_inputs.append(len(data))
        return real_b64(data)

    monkeypatch.setattr(grounder_mod.base64, "b64encode", spy_b64)

    async def run_strip_hit():
        gp = GroundPointer("http://127.0.0.1:18080")
        gp.cascade_enabled = True

        async def fake_post(payload, trace, *, width=0, height=0):
            return {"found": True, "x": 100, "y": 50, "confidence": 0.95}, None

        gp._post_ground = fake_post
        dispatched: list[str] = []

        async def dispatch(line: str) -> bool:
            dispatched.append(line)
            return True

        res = await gp.point("click the ribbon brush tool", frames=frames, dispatch=dispatch)
        assert res.status == "done"
        assert res.strip_point == (100, 50)
        assert res.stage1_ms is None
        # Full-frame JPEG must NEVER have been base64-encoded on a Strip-First hit.
        assert len(full_jpeg) not in b64_inputs
        assert dispatched == ["click 100 50"]

    asyncio.run(run_strip_hit())

    # Now verify Strip miss -> Stage 1 (width/height passed, no PIL reopen) -> Stage 2 local zoom
    # decodes full_jpeg with PIL.Image.open at most ONCE.
    open_calls_for_full = 0
    real_open = grounder_mod.Image.open

    def spy_open(fp, *args, **kwargs):
        nonlocal open_calls_for_full
        if isinstance(fp, io.BytesIO) and fp.getvalue() == full_jpeg:
            open_calls_for_full += 1
        return real_open(fp, *args, **kwargs)

    monkeypatch.setattr(grounder_mod.Image, "open", spy_open)

    async def run_strip_miss_then_zoom():
        gp = GroundPointer("http://127.0.0.1:18080")
        gp.cascade_enabled = True
        calls = 0

        async def fake_post(payload, trace, *, width=0, height=0):
            nonlocal calls
            calls += 1
            if calls == 1:
                # Strip probe misses -> forces Stage 1 full frame
                return {"found": False}, None
            if calls == 2:
                # Stage 1 must receive explicit frame dims (no base64 decode / PIL reopen)
                assert (width, height) == (1200, 800)
                return {
                    "found": True,
                    "x": 600,
                    "y": 400,
                    "confidence": 0.42,
                    "pace_decision": "zoom",
                }, None
            # Stage 2 zoom crop confirms
            return {"found": True, "x": 200, "y": 150, "confidence": 0.92}, None

        gp._post_ground = fake_post
        res = await gp.point(
            "click the ribbon brush tool",
            frames=frames,
            dispatch=lambda _line: asyncio.sleep(0, result=True),
        )
        assert res.status == "done"
        assert calls == 3
        assert open_calls_for_full == 1

    asyncio.run(run_strip_miss_then_zoom())
