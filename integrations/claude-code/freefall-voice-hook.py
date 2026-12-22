#!/usr/bin/env python3
"""Stdlib-only Claude Code voice wake/poll hook for Freefall Hub.

Polls the Freefall Hub's loopback endpoint ``GET /v1/voice/poll?host=claude-code``
and exits with code ``2`` whenever a spoken utterance arrives so Claude Code's
``asyncRewake`` hooks wake immediately and deliver the user's speech into the
active conversation.

Usage:
  # One long-poll window (ideal for Claude Code asyncRewake hook):
  python integrations/claude-code/freefall-voice-hook.py --once --timeout 25

  # Continuous terminal watcher (prints one JSON line per utterance):
  python integrations/claude-code/freefall-voice-hook.py --watch

Environment variables:
  FREEFALL_HUB_URL       Loopback HTTP URL (default: http://127.0.0.1:8765)
  FREEFALL_PORT          Used when FREEFALL_HUB_URL is unset (default: 8765)
  FREEFALL_VOICE_TARGET  Optional target filter
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import ProxyHandler, Request, build_opener


def is_loopback_url(url: str) -> bool:
    parsed = urlsplit(str(url or "").strip())
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def build_poll_url(base_url: str, *, host: str, target: str, timeout_s: float) -> str:
    cleaned = base_url.rstrip("/")
    if not is_loopback_url(cleaned):
        raise ValueError(
            f"Refusing non-loopback Freefall Hub URL: {cleaned!r} "
            "(only 127.0.0.1, localhost, or ::1 allowed)"
        )
    params = {
        "host": host,
        "timeout": f"{max(0.0, min(float(timeout_s), 30.0)):.1f}",
        "ack": "1",
    }
    if target:
        params["target"] = target
    return f"{cleaned}/v1/voice/poll?{urlencode(params)}"


def poll_once(base_url: str, *, host: str, target: str, timeout_s: float) -> list[dict]:
    url = build_poll_url(base_url, host=host, target=target, timeout_s=timeout_s)
    # Never send loopback traffic through system HTTP proxies.
    opener = build_opener(ProxyHandler({}))
    req = Request(url, headers={"Accept": "application/json"}, method="GET")
    with opener.open(req, timeout=max(5.0, float(timeout_s) + 5.0)) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, dict) or not data.get("ok"):
        return []
    utterances = data.get("utterances")
    return utterances if isinstance(utterances, list) else []


def format_wake_message(utterances: list[dict]) -> str:
    lines = [
        str(item.get("text") or "").strip()
        for item in utterances
        if isinstance(item, dict) and str(item.get("text") or "").strip()
    ]
    if not lines:
        return ""
    joined = " | ".join(lines)
    return f"[Freefall Voice] {joined}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freefall loopback voice poll hook for Claude Code")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("FREEFALL_HUB_URL")
        or f"http://127.0.0.1:{os.environ.get('FREEFALL_PORT', '8765')}",
        help="Loopback Freefall Hub base URL (default: http://127.0.0.1:8765)",
    )
    parser.add_argument("--host", default="claude-code", help="Subscriber host label")
    parser.add_argument(
        "--target",
        default=os.environ.get("FREEFALL_VOICE_TARGET", ""),
        help="Optional target ID filter",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=25.0,
        help="Long-poll timeout in seconds (0..30, default 25)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--once",
        action="store_true",
        default=True,
        help="Poll once and exit 2 on utterance, 0 on timeout (default)",
    )
    mode.add_argument(
        "--watch",
        action="store_true",
        help="Poll continuously and print one JSON utterance per line to stdout",
    )
    args = parser.parse_args(argv)

    if args.watch:
        while True:
            try:
                items = poll_once(
                    args.base_url,
                    host=args.host,
                    target=args.target,
                    timeout_s=args.timeout,
                )
                for item in items:
                    print(json.dumps(item, ensure_ascii=False), flush=True)
            except KeyboardInterrupt:
                return 0
            except (URLError, HTTPError, TimeoutError, ValueError, OSError) as exc:
                print(f"[freefall-voice-hook] waiting for hub: {exc}", file=sys.stderr, flush=True)
                time.sleep(2.0)

    try:
        items = poll_once(
            args.base_url,
            host=args.host,
            target=args.target,
            timeout_s=args.timeout,
        )
    except (URLError, HTTPError, TimeoutError, ValueError, OSError):
        # Hub offline or timed out cleanly: do not fail the hook turn.
        return 0

    msg = format_wake_message(items)
    if not msg:
        return 0
    print(msg, file=sys.stderr, flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
