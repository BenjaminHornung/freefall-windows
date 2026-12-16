"""Pointer lanes: a fast model that does the mouse work for one instruction.

The planner (any provider) writes `point "Click the Search button"`. The brain
hands the instruction to the configured pointer, which watches the target
app's frames and returns ordinary command lines (move, click, double, drag,
scroll). Each line goes through the safety gate and the client like any other.

    pointer = ""                          off (default)
    pointer = "dexter"                    dexter-server at FREEFALL_DEXTER_URL
    pointer = "dexter:ws://host:8765/ws"  dexter-server at that URL
    pointer = "ground"                    grounder at FREEFALL_GROUND_URL
    pointer = "ground:http://127.0.0.1:8771"  grounder at that loopback URL
    pointer = "auto"                      dual lane: ground first, dexter fallback
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Protocol

from ..config import Config, split_spec
from .dexter import DexterPointer, PointerError, PointResult, check_url, cleartext_remote
from .grounder import (
    GroundPointer,
    check_ground_url,
    local_click_region_changed,
    local_click_region_mad,
)
from .router import DualLanePointer

__all__ = [
    "Pointer", "PointResult", "PointerError", "get_pointer", "pointer_url", "pointer_urls",
    "guard_for", "local_click_region_changed", "local_click_region_mad",
]


class Pointer(Protocol):
    name: str

    async def point(self, instruction: str, *, frames, dispatch: Callable[[str], Awaitable[bool]],
                    should_stop: Callable[[], bool] = ..., stop_after_press: bool = ...,
                    lane: str = "auto") -> PointResult: ...


def pointer_url(spec: str, cfg: Config) -> str:
    vendor, rest = split_spec(spec)
    if vendor == "ground":
        url = rest or cfg.ground_url
        if not url:
            raise PointerError("pointer ground needs FREEFALL_GROUND_URL (for example http://127.0.0.1:8771)")
        return check_ground_url(url)
    if vendor != "dexter":
        raise PointerError(
            f"unknown pointer {spec!r} (use auto, ground[:url], dexter or dexter:ws://host:port/ws)"
        )
    url = rest or cfg.dexter_url
    if not url:
        raise PointerError("pointer dexter needs FREEFALL_DEXTER_URL (for example ws://127.0.0.1:8770/ws)")
    check_url(url)
    if cleartext_remote(url) and not cfg.dexter_allow_cleartext:
        raise PointerError(
            f"{url} would send app frames to another host unencrypted. Use wss:// or an SSH tunnel to a "
            "127.0.0.1 port, or set FREEFALL_DEXTER_ALLOW_CLEARTEXT=1 on a network you trust")
    return url


def pointer_urls(spec: str, cfg: Config) -> dict[str, str]:
    """Resolve a pointer spec to {lane: url}. Validates every configured lane."""
    vendor, rest = split_spec(spec)
    if vendor == "auto":
        if rest:
            raise PointerError("pointer auto takes no url; set FREEFALL_GROUND_URL and FREEFALL_DEXTER_URL")
        ground = pointer_url("ground", cfg)
        urls = {"ground": ground}
        if cfg.dexter_url:
            urls["dexter"] = pointer_url("dexter", cfg)
        return urls
    if vendor == "ground":
        return {"ground": pointer_url(spec, cfg)}
    if vendor == "dexter":
        return {"dexter": pointer_url(spec, cfg)}
    raise PointerError(f"unknown pointer {spec!r} (use auto, ground[:url], dexter or dexter:ws://host:port/ws)")


def guard_for(cfg: Config) -> Callable[[bytes], None] | None:
    """privacy.check against cfg.pointer_guard_box, or None when unset."""
    if not cfg.pointer_guard_box:
        return None
    try:
        x0, y0, x1, y1 = (int(v) for v in cfg.pointer_guard_box.split(","))
    except ValueError as exc:
        raise PointerError("pointer_guard_box must be x0,y0,x1,y1") from exc
    from ..privacy import check

    return lambda jpeg: check(jpeg, (x0, y0, x1, y1))


def get_pointer(spec: str, cfg: Config, *, persistent: bool = False) -> Pointer | None:
    if not spec or spec.strip().lower() in ("off", "none"):
        return None
    from .. import __version__

    version = f"freefall-{__version__}"
    vendor, _ = split_spec(spec)
    guard = guard_for(cfg)
    if vendor == "ground":
        return GroundPointer(
            pointer_url(spec, cfg),
            key=cfg.api_key("dexter"),
            guard=guard,
            min_confidence=cfg.ground_min_confidence,
            timeout_s=cfg.ground_timeout_s,
            package_version=version,
        )
    if vendor == "auto":
        urls = pointer_urls(spec, cfg)
        ground = GroundPointer(
            urls["ground"],
            key=cfg.api_key("dexter"),
            guard=guard,
            min_confidence=cfg.ground_min_confidence,
            timeout_s=cfg.ground_timeout_s,
            package_version=version,
        )
        dexter = None
        if "dexter" in urls:
            dexter = DexterPointer(
                urls["dexter"],
                key=cfg.api_key("dexter"),
                max_seconds=cfg.pointer_max_seconds,
                max_presses=cfg.pointer_max_presses,
                guard=guard,
                package_version=version,
                persistent=persistent,
            )
        return DualLanePointer(
            ground,
            dexter,
            max_presses=cfg.pointer_max_presses,
            fallback=cfg.ground_fallback,
            verify_change=cfg.ground_verify_change,
        )
    return DexterPointer(
        pointer_url(spec, cfg),
        key=cfg.api_key("dexter"),
        max_seconds=cfg.pointer_max_seconds,
        max_presses=cfg.pointer_max_presses,
        guard=guard,
        package_version=version,
        persistent=persistent,
    )
