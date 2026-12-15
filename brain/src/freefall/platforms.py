"""Platform-specific labels and keyboard shortcuts for model prompts."""
from __future__ import annotations

import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class PlatformInfo:
    """Human-readable OS details and canonical Freefall shortcut names."""

    os_name: str
    device_label: str
    primary_mod: str
    launcher_shortcut: str
    address_bar_shortcut: str
    app_switch_shortcut: str
    select_all_shortcut: str


_WINDOWS = PlatformInfo(
    os_name="windows",
    device_label="Windows PC",
    primary_mod="ctrl",
    launcher_shortcut="win",
    address_bar_shortcut="ctrl+l",
    app_switch_shortcut="alt+tab",
    select_all_shortcut="ctrl+a",
)

_MACOS = PlatformInfo(
    os_name="macos",
    device_label="Mac",
    primary_mod="cmd",
    launcher_shortcut="cmd+space",
    address_bar_shortcut="cmd+l",
    app_switch_shortcut="cmd+tab",
    select_all_shortcut="cmd+a",
)

_LINUX = PlatformInfo(
    os_name="linux",
    device_label="Linux PC",
    primary_mod="ctrl",
    launcher_shortcut="super",
    address_bar_shortcut="ctrl+l",
    app_switch_shortcut="alt+tab",
    select_all_shortcut="ctrl+a",
)


def resolve_platform(platform_hint: str | None = None) -> PlatformInfo:
    """Resolve ``sys.platform`` or an explicit hint into OS prompt metadata."""
    raw = sys.platform if platform_hint is None else platform_hint
    hint = str(raw or "").strip().lower()
    if hint.startswith("win") or hint.startswith("cygwin") or hint.startswith("msys"):
        return _WINDOWS
    if hint.startswith("darwin") or hint in {"mac", "macos", "osx", "macosx"}:
        return _MACOS
    if hint.startswith("linux") or hint == "posix":
        return _LINUX
    return _LINUX
