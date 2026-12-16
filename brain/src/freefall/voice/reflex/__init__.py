"""Warm reflex-brain adapters for subscription CLIs and Pi RPC."""
from __future__ import annotations

import os
from typing import Mapping

from .base import (
    ProcessGoneError,
    ReflexBrain,
    ReflexBrainError,
    ReflexPlanResult,
    ReflexTurnContext,
    cache_hit_from_usage,
    coerce_turn_context,
    split_reflex_output,
)
from .pi_rpc import PiRpcBrain, WarmPiRpcBrain, build_pi_rpc_command
from .stream_cli import (
    PROFILES,
    STREAM_CLI_PRESETS,
    STREAM_CLI_PROFILES,
    StreamCliBrain,
    StreamCliProfile,
    WarmStreamCliBrain,
    get_stream_cli_profile,
    profile_from_command,
)

__all__ = [
    "ReflexBrain",
    "ReflexBrainError",
    "ReflexPlanResult",
    "ReflexTurnContext",
    "ProcessGoneError",
    "StreamCliBrain",
    "WarmStreamCliBrain",
    "StreamCliProfile",
    "STREAM_CLI_PRESETS",
    "STREAM_CLI_PROFILES",
    "PROFILES",
    "get_stream_cli_profile",
    "profile_from_command",
    "PiRpcBrain",
    "WarmPiRpcBrain",
    "build_pi_rpc_command",
    "create_reflex_brain",
    "cache_hit_from_usage",
    "coerce_turn_context",
    "split_reflex_output",
]


def create_reflex_brain(
    backend: str,
    *,
    cli_command: str = "",
    timeout_s: float = 20.0,
    max_turns: int = 10,
    idle_ttl_s: float = 290.0,
    cwd: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> ReflexBrain | None:
    """Create the warm reflex brain selected by [voice] voice_backend."""
    name = (backend or "").strip().lower()
    if name in {"", "off", "none", "fastlane-only"}:
        return None
    if name == "pi-fast" or name.startswith("pi-"):
        return PiRpcBrain(
            command=cli_command or None,
            timeout_s=timeout_s,
            max_turns=max_turns,
            idle_ttl_s=idle_ttl_s,
            cwd=cwd,
            env=env,
        )
    if cli_command:
        profile = profile_from_command(cli_command, name=name)
    elif name in STREAM_CLI_PRESETS:
        profile = get_stream_cli_profile(name)
    else:
        known = ", ".join(sorted(STREAM_CLI_PRESETS))
        raise ValueError(f"unknown voice backend {backend!r}; known: {known}, pi-fast, fastlane-only")
    return StreamCliBrain(
        profile,
        timeout_s=timeout_s,
        max_turns=max_turns,
        idle_ttl_s=idle_ttl_s,
        cwd=cwd,
        env=env,
    )
