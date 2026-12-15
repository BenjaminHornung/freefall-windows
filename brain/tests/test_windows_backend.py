"""Cross-platform unit tests for Windows Win32 SendInput, Background PostMessage, hooks, and helpers."""
from __future__ import annotations

import pytest

from freefall._win32 import OUR_TAG, KeepAwake, WindowInfo, match_target_window
from freefall.act.events import OSEvent
from freefall.act.interrupt_win import (
    MAC_ESC_KEYCODE,
    VK_ESCAPE,
    WM_KEYDOWN,
    WM_LBUTTONDOWN,
    WM_MOUSEMOVE,
    classify_win_keyboard_event,
    classify_win_mouse_event,
)
from freefall.act.keys import WIN_EXTENDED_KEYS, WIN_VK_CODES
from freefall.act.windows import (
    KEYEVENTF_EXTENDEDKEY,
    KEYEVENTF_KEYUP,
    KEYEVENTF_UNICODE,
    MOUSEEVENTF_ABSOLUTE,
    MOUSEEVENTF_HWHEEL,
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MOVE,
    MOUSEEVENTF_RIGHTDOWN,
    MOUSEEVENTF_VIRTUALDESK,
    MOUSEEVENTF_WHEEL,
    KeyInputSpec,
    MouseInputSpec,
    build_input_specs,
    normalize_virtual_coords,
    utf16_units,
)
from freefall.act.windows_bg import (
    MK_LBUTTON,
    WM_CHAR,
    WM_KEYDOWN as BG_WM_KEYDOWN,
    WM_LBUTTONDBLCLK,
    WM_LBUTTONDOWN as BG_WM_LBUTTONDOWN,
    WM_LBUTTONUP,
    WM_MOUSEWHEEL,
    build_window_messages,
    makelparam,
)


def test_normalize_virtual_coords_supports_negative_multimonitor_origins():
    # Left secondary monitor (-1920..0) + primary (0..1920): total 3840x1080
    bounds = (-1920, 0, 3840, 1080)
    assert normalize_virtual_coords(-1920, 0, *bounds) == (0, 0)
    assert normalize_virtual_coords(1919, 1079, *bounds) == (65535, 65535)
    mid_x, mid_y = normalize_virtual_coords(0, 540, *bounds)
    assert 32700 <= mid_x <= 32850
    assert 32700 <= mid_y <= 32850


def test_utf16_units_handles_ascii_and_surrogate_pairs():
    assert utf16_units("Ab") == [ord("A"), ord("b")]
    units = utf16_units("🚀")
    assert len(units) == 2 and all(0xD800 <= u <= 0xDFFF for u in units)


def test_build_input_specs_tags_all_events_with_our_tag():
    bounds = (0, 0, 1920, 1080)
    mv = build_input_specs(OSEvent("mouse_move", 960, 540), virtual_bounds=bounds)
    assert len(mv) == 1 and isinstance(mv[0], MouseInputSpec)
    assert mv[0].flags == (MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK | MOUSEEVENTF_MOVE)
    assert mv[0].extra == OUR_TAG

    down = build_input_specs(OSEvent("mouse_down", 100, 200, button="left"), virtual_bounds=bounds)[0]
    up = build_input_specs(OSEvent("mouse_up", 100, 200, button="right"), virtual_bounds=bounds)[0]
    assert down.flags & MOUSEEVENTF_LEFTDOWN
    assert up.flags & MOUSEEVENTF_RIGHTDOWN == 0
    assert down.extra == OUR_TAG and up.extra == OUR_TAG

    scrolls = build_input_specs(OSEvent("scroll", 10, 10, dx=2, dy=-3), virtual_bounds=bounds)
    assert len(scrolls) == 2
    assert scrolls[0].flags == MOUSEEVENTF_WHEEL and scrolls[0].mouse_data == -360
    assert scrolls[1].flags == MOUSEEVENTF_HWHEEL and scrolls[1].mouse_data == -240

    kdown = build_input_specs(OSEvent("key_down", keycode=123, key="left"), virtual_bounds=bounds)[0]
    kup = build_input_specs(OSEvent("key_up", keycode=123, key="left"), virtual_bounds=bounds)[0]
    assert isinstance(kdown, KeyInputSpec)
    assert kdown.vk == WIN_VK_CODES["left"]
    assert "left" in WIN_EXTENDED_KEYS and (kdown.flags & KEYEVENTF_EXTENDEDKEY)
    assert kup.flags & KEYEVENTF_KEYUP
    assert kdown.extra == OUR_TAG

    uni = build_input_specs(OSEvent("unicode", text="Hi"), virtual_bounds=bounds)
    assert len(uni) == 4
    assert all(u.flags & KEYEVENTF_UNICODE for u in uni)
    assert uni[1].flags & KEYEVENTF_KEYUP


def test_build_input_specs_rejects_unknown_key():
    with pytest.raises(ValueError, match="unsupported Windows key"):
        build_input_specs(OSEvent("key_down", key="unknown_xyz"), virtual_bounds=(0, 0, 100, 100))


def test_build_window_messages_background_postmessage():
    mv = build_window_messages(OSEvent("mouse_move", 50, 60), client_xy=(12, 34))
    assert len(mv) == 1 and mv[0].lparam == makelparam(12, 34)

    dbl = build_window_messages(OSEvent("mouse_down", 50, 60, button="left", click_state=2), client_xy=(10, 20))
    assert dbl[0].msg == WM_LBUTTONDBLCLK and (dbl[0].wparam & MK_LBUTTON)

    down = build_window_messages(OSEvent("mouse_down", 50, 60, button="left", click_state=1), client_xy=(10, 20))
    up = build_window_messages(OSEvent("mouse_up", 50, 60, button="left", click_state=1), client_xy=(10, 20), buttons_down={"left"})
    assert down[0].msg == BG_WM_LBUTTONDOWN and up[0].msg == WM_LBUTTONUP

    wheel = build_window_messages(OSEvent("scroll", 50, 60, dx=0, dy=-1), screen_xy=(500, 300))
    assert wheel[0].msg == WM_MOUSEWHEEL and wheel[0].lparam == makelparam(500, 300)

    uni = build_window_messages(OSEvent("unicode", text="AB"))
    assert [(m.msg, m.wparam) for m in uni] == [(WM_CHAR, ord("A")), (WM_CHAR, ord("B"))]

    kd = build_window_messages(OSEvent("key_down", key="return"))
    assert kd[0].msg == BG_WM_KEYDOWN and kd[1].msg == WM_CHAR and kd[1].wparam == 0x0D


def test_windows_hook_classifiers_distinguish_agent_and_user_events():
    assert classify_win_keyboard_event(WM_KEYDOWN, VK_ESCAPE, OUR_TAG) == ("key_down", MAC_ESC_KEYCODE, True)
    assert classify_win_keyboard_event(WM_KEYDOWN, VK_ESCAPE, 0) == ("key_down", MAC_ESC_KEYCODE, False)
    assert classify_win_keyboard_event(0x0101, VK_ESCAPE, 0) is None  # WM_KEYUP ignored

    assert classify_win_mouse_event(WM_LBUTTONDOWN, OUR_TAG) == ("mouse_down", None, True)
    assert classify_win_mouse_event(WM_MOUSEMOVE, 0) == ("mouse_move", None, False)


def test_match_target_window_and_keep_awake_noop_on_non_windows():
    wins = [
        WindowInfo(1, 10, "chrome.exe", "Dashboard - Google Chrome", 0, 0, 1200, 800),
        WindowInfo(2, 20, "notepad.exe", "notes.txt - Notepad", 10, 10, 800, 600),
    ]
    assert match_target_window(wins, "notepad").hwnd == 2
    assert match_target_window(wins, "notepad.exe").hwnd == 2
    assert match_target_window(wins, "Dashboard").hwnd == 1
    assert match_target_window(wins, "missing") is None

    with KeepAwake(True) as guard:
        assert guard is not None
