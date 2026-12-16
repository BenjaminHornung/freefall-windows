"""WorkspaceBackend.launch_app must place a freshly launched window at the
requested initial rect instead of silently skipping the move."""

import sys
import types

import pytest

from freefall.workspace import pip as pip_module

WINDOW = 200


class _FakeUser32:
    def __init__(self) -> None:
        self.placements: list[tuple[int, int, int, int]] = []
        self.shown: list[tuple[int, int]] = []
        self.last_flags = 0

    def IsWindow(self, _handle):
        return 1

    def ShowWindow(self, handle, command):
        self.shown.append((int(handle.value or 0), int(command)))
        return 1

    def SetWindowPos(self, handle, _insert_after, x, y, width, height, flags):
        self.placements.append((int(handle.value or 0), int(x), int(y), int(width), int(height)))
        self.last_flags = int(flags)
        return 1


def _backend(monkeypatch):
    user32 = _FakeUser32()
    runtime = types.SimpleNamespace(
        user32=user32,
        kernel32=types.SimpleNamespace(),
        ENUMWINDOWSPROC=lambda callback: callback,
    )

    class _Process:
        pid = 1111

    monkeypatch.setattr(
        pip_module.subprocess, "Popen", lambda command, startupinfo=None: _Process()
    )
    monkeypatch.setattr(
        pip_module.subprocess,
        "STARTUPINFO",
        lambda: types.SimpleNamespace(dwFlags=0, wShowWindow=0),
        raising=False,
    )
    monkeypatch.setattr(pip_module.subprocess, "STARTF_USESHOWWINDOW", 1, raising=False)

    backend = pip_module._WindowsWorkspaceBackend.__new__(pip_module._WindowsWorkspaceBackend)
    backend._runtime = runtime
    monkeypatch.setattr(backend, "_snapshot_visible_hwnds", lambda _runtime: set())
    monkeypatch.setattr(backend, "_find_launched_window", lambda *_args: WINDOW)
    monkeypatch.setattr(backend, "window_title", lambda _hwnd: "Demo")
    monkeypatch.setattr(backend, "window_rect", lambda _hwnd: (10, 20, 640, 400))
    return backend, user32


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 window placement")
def test_launch_app_places_the_new_window_at_the_initial_rect(monkeypatch):
    backend, user32 = _backend(monkeypatch)

    result = backend.launch_app("demo.exe", [], timeout_s=0.5, initial_rect=(40, 50, 900, 650))

    assert result["hwnd"] == WINDOW
    assert user32.placements == [(WINDOW, 40, 50, 900, 650)]
    assert user32.shown == [(WINDOW, pip_module.SW_SHOWNOACTIVATE)]
    assert user32.last_flags & pip_module.SWP_NOACTIVATE


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 window placement")
def test_launch_app_without_initial_rect_leaves_the_window_alone(monkeypatch):
    backend, user32 = _backend(monkeypatch)

    backend.launch_app("demo.exe", [], timeout_s=0.5)

    assert user32.placements == []
    assert user32.shown == []
