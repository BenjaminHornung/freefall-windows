"""Mocked unit tests for Phase 0 portability and Phase L1 Linux support."""
from __future__ import annotations

import asyncio
import base64
import io
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from freefall.act import ax, interrupt
from freefall.audio import stt_local
from freefall.capture import backends, displays, displays_linux
from freefall.mcp import headless
from freefall.point import ground_cascade
from freefall.safety.killswitch import KillSwitch
from freefall.server import d1_verifier, microplanner
from freefall.server.session import Session


def _jpeg(w: int = 320, h: int = 200) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (10, 20, 30)).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def test_stt_local_linux_xdg_and_so_resolution(monkeypatch, tmp_path):
    monkeypatch.delenv("FREEFALL_TRANSCRIBE_PY", raising=False)
    monkeypatch.delenv("FREEFALL_TRANSCRIBE_LIB", raising=False)
    monkeypatch.delenv("TRANSCRIBE_LIBRARY", raising=False)
    monkeypatch.delenv("FREEFALL_COHERE_GGUF", raising=False)
    monkeypatch.delenv("FREEFALL_MODELS_DIR", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))

    py_dir = tmp_path / "freefall" / "transcribe-cpp-py"
    lib_dir = tmp_path / "freefall" / "transcribe-cpp"
    model_dir = tmp_path / "freefall" / "models" / "cohere-nano"
    py_dir.mkdir(parents=True)
    lib_dir.mkdir(parents=True)
    model_dir.mkdir(parents=True)
    lib_file = lib_dir / "libtranscribe.so"
    lib_file.write_bytes(b"ELF")
    gguf = model_dir / "cohere-transcribe-2.0-nano-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF")

    got_py, got_lib, got_gguf = stt_local.resolve_cohere_cpp_paths()
    assert got_py == py_dir
    assert got_lib == lib_file
    assert got_gguf == gguf

    alt_models = tmp_path / "custom-models"
    (alt_models / "cohere-nano").mkdir(parents=True)
    alt_gguf = alt_models / "cohere-nano" / "cohere-transcribe-2.0-nano-Q8_0.gguf"
    alt_gguf.write_bytes(b"GGUF")
    monkeypatch.setenv("FREEFALL_MODELS_DIR", str(alt_models))
    _, _, got_gguf2 = stt_local.resolve_cohere_cpp_paths()
    assert got_gguf2 == alt_gguf


def test_d1_verifier_frame_to_data_uri_passthrough(monkeypatch):
    jpg = _jpeg(320, 200)

    def fail_open(*_a, **_kw):
        raise AssertionError("PIL Image.open should be skipped for small JPEG passthrough")

    monkeypatch.setattr(Image, "open", fail_open)
    uri = d1_verifier._frame_to_data_uri(jpg, max_edge=640)
    assert uri == "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")


def test_ground_cascade_decodable_size_uses_jpeg_header_fast_path(monkeypatch):
    jpg = _jpeg(640, 480)

    def fail_open(*_a, **_kw):
        raise AssertionError("PIL Image.open should be skipped when JPEG SOF header parses")

    monkeypatch.setattr(Image, "open", fail_open)
    assert ground_cascade._decodable_image_size(jpg) == (640, 480)


def test_displays_linux_xrandr_and_xdotool_parsing():
    sample = (
        "Screen 0: minimum 320 x 200, current 3840 x 1080, maximum 16384 x 16384\n"
        "DP-1 connected 1920x1080+1920+0 (normal left inverted right) 527mm x 296mm\n"
        "eDP-1 connected primary 1920x1080+0+0 (normal left inverted right) 309mm x 174mm\n"
        "HDMI-1 disconnected (normal left inverted right)\n"
    )
    out = displays_linux.parse_xrandr_output(sample, scale_hint=1.0)
    assert len(out) == 2
    assert out[0].is_main is True
    assert (out[0].x, out[0].y, out[0].width_pt, out[0].height_pt) == (0.0, 0.0, 1920.0, 1080.0)
    assert out[1].is_main is False
    assert (out[1].x, out[1].y) == (1920.0, 0.0)

    assert displays_linux.parse_xdotool_location("X=420\nY=315\nSCREEN=0\nWINDOW=12345\n") == (420.0, 315.0)
    assert displays_linux.parse_xdotool_location("bad output") is None


def test_displays_linux_headless_and_mss_fallback(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    assert displays.list_displays() == []
    assert displays.cursor_position() == (0.0, 0.0)

    monkeypatch.setenv("DISPLAY", ":99")
    monkeypatch.setattr(displays_linux, "_list_displays_xrandr", lambda: [])

    class FakeMSS:
        monitors = [
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
        ]

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    fake_mod = SimpleNamespace(mss=FakeMSS, MSS=FakeMSS)
    monkeypatch.setitem(sys.modules, "mss", fake_mod)
    got = displays.list_displays()
    assert len(got) == 1
    assert (got[0].width_pt, got[0].height_pt, got[0].is_main) == (1920.0, 1080.0, True)


def test_ax_and_interrupt_fail_soft_on_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("AT_SPI_BUS_ADDRESS", raising=False)
    assert ax.element_chain(10, 20) == []
    assert ax.press(ax.AXElement()) is False
    assert isinstance(ax.is_trusted(), bool)

    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.delenv("DISPLAY", raising=False)
    mon = interrupt.UserInputMonitor(KillSwitch())
    mon.start()
    assert mon.error is not None
    assert "Quartz" not in mon.error
    assert "Wayland" in mon.error
    mon.stop()

    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    mon2 = interrupt.UserInputMonitor(KillSwitch())
    mon2.start()
    assert mon2.error is not None
    assert "DISPLAY" in mon2.error

    monkeypatch.setenv("DISPLAY", ":0")
    mon3 = interrupt.UserInputMonitor(KillSwitch())
    mon3.start()
    assert mon3.error is not None
    assert "Quartz" not in mon3.error
    assert "X11" in mon3.error


def test_backends_rejects_sck_on_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(backends.CaptureError, match="macOS-only"):
        backends.make_backend("sck")


def test_linux_clipboard_op_wayland_and_xclip(monkeypatch):
    session = Session.__new__(Session)
    monkeypatch.setattr(sys, "platform", "linux")
    calls: list[tuple[list[str], bytes | None]] = []

    def fake_which(name: str):
        mapping = {"wl-paste": "/usr/bin/wl-paste", "wl-copy": "/usr/bin/wl-copy", "xclip": "/usr/bin/xclip"}
        return mapping.get(name)

    def fake_run(cmd, *, input=None, **_kw):
        calls.append((list(cmd), input))
        if "wl-paste" in cmd[0] or "xclip" in cmd[0] and "-o" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"hello linux", stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr("shutil.which", fake_which)
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")

    res_r = asyncio.run(session._local_clipboard_op("read"))
    res_w = asyncio.run(session._local_clipboard_op("write", "copied"))
    assert res_r == {"ok": True, "text": "hello linux"}
    assert res_w == {"ok": True}
    assert calls[0][0] == ["/usr/bin/wl-paste", "--no-newline"]
    assert calls[1] == (["/usr/bin/wl-copy"], b"copied")

    calls.clear()
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    res_x = asyncio.run(session._local_clipboard_op("read"))
    assert res_x == {"ok": True, "text": "hello linux"}
    assert calls[0][0] == ["/usr/bin/xclip", "-selection", "clipboard", "-o"]


def test_linux_window_op_launch_and_wmctrl(monkeypatch):
    session = Session.__new__(Session)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setenv("DISPLAY", ":0")

    popen_seen: dict = {}

    def fake_popen(cmd, **kw):
        popen_seen["cmd"] = cmd
        popen_seen["kw"] = kw
        return SimpleNamespace(pid=9876)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    launched = asyncio.run(session._local_window_op("launch", exe="/usr/bin/true", args=["--ok"]))
    assert launched == {"ok": True, "pid": 9876}
    assert popen_seen["kw"].get("start_new_session") is True

    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}" if name == "wmctrl" else None)
    run_calls: list[list[str]] = []

    def fake_run(cmd, **_kw):
        run_calls.append(list(cmd))
        if "-l" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="0x02a00003  0 1234   10   20  800  600 host Demo Window\n",
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    listed = asyncio.run(session._local_window_op("list"))
    assert listed["ok"] is True
    assert listed["windows"][0]["title"] == "Demo Window"
    assert listed["windows"][0]["rect"] == [10, 20, 800, 600]

    focused = asyncio.run(session._local_window_op("focus", target="demo"))
    assert focused["ok"] is True and focused["focused"] is True
    assert ["/usr/bin/wmctrl", "-i", "-a", "0x2a00003"] in run_calls

    maximized = asyncio.run(session._local_window_op("maximize", target="demo"))
    assert maximized["ok"] is True and maximized["maximized"] is True
    assert [
        "/usr/bin/wmctrl",
        "-i",
        "-r",
        "0x2a00003",
        "-b",
        "add,maximized_vert,maximized_horz",
    ] in run_calls

    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    with pytest.raises(ValueError, match="Wayland"):
        asyncio.run(session._local_window_op("list"))


def test_find_headless_client_binary_prefers_platform_name(monkeypatch, tmp_path):
    monkeypatch.delenv("FREEFALL_CLIENT_BIN", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    fake_file = tmp_path / "brain" / "src" / "freefall" / "mcp" / "headless.py"
    fake_file.parent.mkdir(parents=True)
    fake_file.write_text("", encoding="utf-8")
    rel_dir = tmp_path / "app-win" / "target" / "release"
    rel_dir.mkdir(parents=True)
    posix_bin = rel_dir / "freefall-client"
    win_bin = rel_dir / "freefall-client.exe"
    posix_bin.write_bytes(b"ELF")
    win_bin.write_bytes(b"MZ")
    monkeypatch.setattr(headless, "__file__", str(fake_file))
    assert headless.find_headless_client_binary() == posix_bin

    monkeypatch.setattr(sys, "platform", "win32")
    assert headless.find_headless_client_binary() == win_bin


def test_microplanner_prompt_os_aware_preserves_windows_default():
    assert microplanner.system_prompt_for_platform() == microplanner.SYSTEM_PROMPT
    assert microplanner.system_prompt_for_platform("win32") == microplanner.SYSTEM_PROMPT
    assert "Linux desktop" in microplanner.system_prompt_for_platform("linux")
    assert "macOS desktop" in microplanner.system_prompt_for_platform("darwin")

    win_p = microplanner.format_microplanner_prompt("Notepad", 1, "btn#1 'OK'", "click OK")
    assert "[Platform]" not in win_p
    lin_p = microplanner.format_microplanner_prompt(
        "gedit", 2, "btn#1 'Save'", "save", platform_hint="linux"
    )
    assert lin_p.startswith("[Platform]: linux\n")
