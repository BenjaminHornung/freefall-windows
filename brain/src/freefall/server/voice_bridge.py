"""Pluggable host push adapters and loopback subscriber bus for async voice input.

When the MCP host is actively running a tool call (`freefall_act`, `freefall_run`),
spoken corrections return in-band via `steering` with zero extra turns. When the
host is idle or thinking between tool calls, `VoiceHostAdapter` delivers the
utterance directly into the host chat (Paseo, Pi standalone, Claude Code, Codex,
or any custom loopback HTTP / CLI consumer) without locking Freefall to one vendor.
"""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import shlex
import shutil
import tempfile
import time
from typing import Any, Callable, Protocol
from urllib.parse import urlsplit
import uuid

import httpx

logger = logging.getLogger(__name__)

_MAX_UTTERANCE_CHARS = 500
_TARGET_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_SAFE_SUBPROCESS_TIMEOUT_S = 10.0
_WINDOWS_PASEO_FALLBACK = Path(r"C:\IFI_SourceCode\Utils\Paseo\resources\bin\paseo.cmd")


@dataclass(frozen=True)
class VoiceUtterance:
    """One recognized voice instruction ready for host delivery."""

    id: str
    text: str
    mode: str = "steer"  # "steer" | "interrupt"
    stop: bool = False
    ts: float = field(default_factory=time.time)
    source: str = "voice"

    @classmethod
    def create(
        cls,
        text: str,
        *,
        mode: str = "steer",
        stop: bool = False,
        source: str = "voice",
    ) -> VoiceUtterance:
        cleaned = " ".join(str(text or "").strip().split())[:_MAX_UTTERANCE_CHARS]
        resolved_mode = "interrupt" if mode == "interrupt" else "steer"
        return cls(
            id=f"vu_{uuid.uuid4().hex[:12]}",
            text=cleaned,
            mode=resolved_mode,
            stop=bool(stop),
            ts=round(time.time(), 3),
            source=str(source or "voice"),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "type": "voice.utterance",
            "id": self.id,
            "text": self.text,
            "mode": self.mode,
            "stop": self.stop,
            "ts": self.ts,
            "source": self.source,
        }


@dataclass(frozen=True)
class VoiceDeliveryResult:
    """Outcome of pushing one utterance to an external host."""

    delivered: bool
    backend: str
    target: str = ""
    detail: str = ""
    error: str = ""


class VoiceHostAdapter(Protocol):
    name: str

    async def deliver(
        self,
        utterance: VoiceUtterance,
        *,
        target: str = "",
    ) -> VoiceDeliveryResult: ...


def is_loopback_host(host: str | None) -> bool:
    """Return True only for local loopback addresses or localhost."""
    raw = str(host or "").strip().lower()
    if not raw:
        return False
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    if raw == "localhost":
        return True
    if raw.startswith("::ffff:"):
        raw = raw[7:]
    try:
        return ipaddress.ip_address(raw).is_loopback
    except ValueError:
        return False


def validate_loopback_http_url(url: str) -> str:
    """Validate that a push URL is HTTP(S) and targets loopback only."""
    cleaned = str(url or "").strip()
    if not cleaned or any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise ValueError("voice bridge HTTP URL must not be empty or contain control characters")
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("voice bridge HTTP URL must use http:// or https://")
    if not is_loopback_host(parsed.hostname):
        raise ValueError("voice bridge HTTP URL must target loopback (127.0.0.1, localhost, or ::1)")
    return cleaned


def validate_target_id(target: str) -> str:
    """Validate an agent/session target ID before passing it to a subprocess."""
    cleaned = str(target or "").strip()
    if not cleaned:
        return ""
    if cleaned.startswith("-") or not _TARGET_ID_RE.fullmatch(cleaned):
        raise ValueError(f"invalid voice bridge target id: {cleaned!r}")
    return cleaned


def _peer_host_from_ws(ws: Any) -> str:
    remote = getattr(ws, "remote_address", None)
    if isinstance(remote, (tuple, list)) and remote:
        return str(remote[0] or "")
    if isinstance(remote, str):
        return remote
    return ""


def is_loopback_connection(conn: Any) -> bool:
    """Check whether a websockets ServerConnection originates from loopback."""
    return is_loopback_host(_peer_host_from_ws(conn))


@dataclass
class _WsSubscriber:
    sub_id: str
    ws: Any
    host: str
    target: str
    connected_at: float
    ack_waiters: dict[str, asyncio.Future[bool]] = field(default_factory=dict)


@dataclass
class _PollItem:
    utterance: VoiceUtterance
    target: str
    claimed: asyncio.Future[tuple[bool, str]]


class VoiceSubscriberBus:
    """Loopback WebSocket push + HTTP long-poll bus for open host integrations.

    Pi standalone, Claude Code hooks, Codex bridges, or any local tool can
    subscribe over ``ws://127.0.0.1:<port>/v1/voice/subscribe?host=<name>`` or
    long-poll ``GET http://127.0.0.1:<port>/v1/voice/poll?host=<name>&timeout=25``.
    """

    def __init__(self, *, max_poll_queue: int = 64) -> None:
        self._subscribers: dict[str, _WsSubscriber] = {}
        self._active_pollers: dict[str, tuple[str, str]] = {}
        self._poll_queue: deque[_PollItem] = deque(maxlen=max(1, int(max_poll_queue)))
        self._poll_event: asyncio.Event = asyncio.Event()

    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def poller_count(self) -> int:
        return len(self._active_pollers)

    def has_live_clients(self) -> bool:
        return bool(self._subscribers or self._active_pollers)

    def status(self) -> dict[str, Any]:
        return {
            "ws_subscribers": [
                {"host": sub.host, "target": sub.target}
                for sub in self._subscribers.values()
            ],
            "active_pollers": len(self._active_pollers),
            "queued_poll_items": len(self._poll_queue),
        }

    def register_ws(self, ws: Any, *, host: str = "unknown", target: str = "") -> str:
        sub_id = f"vs_{uuid.uuid4().hex[:10]}"
        clean_host = (str(host or "unknown").strip() or "unknown")[:64]
        clean_target = str(target or "").strip()[:128]
        self._subscribers[sub_id] = _WsSubscriber(
            sub_id=sub_id,
            ws=ws,
            host=clean_host,
            target=clean_target,
            connected_at=time.monotonic(),
        )
        return sub_id

    def unregister_ws(self, sub_id: str) -> None:
        sub = self._subscribers.pop(sub_id, None)
        if sub is None:
            return
        for fut in list(sub.ack_waiters.values()):
            if not fut.done():
                fut.set_result(False)
        sub.ack_waiters.clear()

    def ack(self, sub_id: str, utterance_id: str, ok: bool = True) -> bool:
        sub = self._subscribers.get(sub_id)
        if sub is None:
            return False
        fut = sub.ack_waiters.pop(str(utterance_id or ""), None)
        if fut is None or fut.done():
            return False
        fut.set_result(bool(ok))
        return True

    def _ordered_subscribers(self, target: str) -> list[_WsSubscriber]:
        subs = list(self._subscribers.values())
        if not subs:
            return []
        clean_target = str(target or "").strip()
        # Most recently connected wins ties; exact target match wins first.
        subs.sort(
            key=lambda s: (
                1 if (clean_target and s.target == clean_target) else 0,
                s.connected_at,
            ),
            reverse=True,
        )
        return subs

    async def deliver(
        self,
        utterance: VoiceUtterance,
        *,
        target: str = "",
        ack_timeout_s: float = 2.5,
    ) -> VoiceDeliveryResult:
        if not utterance.text:
            return VoiceDeliveryResult(
                delivered=False,
                backend="subscribe",
                error="empty utterance",
            )
        payload_text = json.dumps(utterance.to_payload())
        loop = asyncio.get_running_loop()

        # 1) Try live WebSocket subscribers (e.g., Pi standalone extension).
        for sub in self._ordered_subscribers(target):
            ack_fut: asyncio.Future[bool] = loop.create_future()
            sub.ack_waiters[utterance.id] = ack_fut
            try:
                await sub.ws.send(payload_text)
                acked = await asyncio.wait_for(ack_fut, timeout=ack_timeout_s)
            except Exception:
                continue
            finally:
                if sub.ack_waiters.get(utterance.id) is ack_fut:
                    sub.ack_waiters.pop(utterance.id, None)
            if acked:
                return VoiceDeliveryResult(
                    delivered=True,
                    backend="subscribe",
                    target=sub.host,
                    detail=f"ws:{sub.host}",
                )

        # 2) Fall back to active HTTP long-pollers (e.g., Claude Code asyncRewake hook).
        if self._active_pollers:
            claim_fut: asyncio.Future[tuple[bool, str]] = loop.create_future()
            item = _PollItem(utterance=utterance, target=str(target or "").strip(), claimed=claim_fut)
            self._poll_queue.append(item)
            self._poll_event.set()
            try:
                claimed_ok, poller_host = await asyncio.wait_for(claim_fut, timeout=ack_timeout_s)
            except TimeoutError:
                claimed_ok, poller_host = False, ""
            if claimed_ok:
                return VoiceDeliveryResult(
                    delivered=True,
                    backend="subscribe",
                    target=poller_host,
                    detail=f"poll:{poller_host}",
                )
            # Remove unclaimed item so we never double-deliver after falling back.
            try:
                self._poll_queue.remove(item)
            except ValueError:
                pass

        return VoiceDeliveryResult(
            delivered=False,
            backend="subscribe",
            detail="no live subscriber",
        )

    def _drain_poll_items(
        self,
        *,
        host: str,
        target: str,
        ack: bool,
    ) -> list[dict[str, Any]]:
        clean_target = str(target or "").strip()
        matched: list[dict[str, Any]] = []
        remaining: deque[_PollItem] = deque(maxlen=self._poll_queue.maxlen)
        while self._poll_queue:
            item = self._poll_queue.popleft()
            target_ok = (not clean_target) or (not item.target) or (item.target == clean_target)
            if target_ok:
                matched.append(item.utterance.to_payload())
                if ack and not item.claimed.done():
                    item.claimed.set_result((True, host))
                if not ack:
                    remaining.append(item)
            else:
                remaining.append(item)
        self._poll_queue.extend(remaining)
        if not self._poll_queue:
            self._poll_event.clear()
        return matched

    async def poll(
        self,
        *,
        host: str = "unknown",
        target: str = "",
        timeout_s: float = 25.0,
        ack: bool = True,
    ) -> list[dict[str, Any]]:
        """Wait up to ``timeout_s`` for queued utterances for HTTP long-pollers."""
        clean_host = (str(host or "unknown").strip() or "unknown")[:64]
        clean_target = str(target or "").strip()[:128]
        clamped_timeout = max(0.0, min(float(timeout_s), 30.0))
        poller_id = f"vp_{uuid.uuid4().hex[:10]}"
        self._active_pollers[poller_id] = (clean_host, clean_target)
        try:
            items = self._drain_poll_items(host=clean_host, target=clean_target, ack=ack)
            if items or clamped_timeout <= 0.0:
                return items
            deadline = time.monotonic() + clamped_timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return []
                self._poll_event.clear()
                items = self._drain_poll_items(host=clean_host, target=clean_target, ack=ack)
                if items:
                    return items
                try:
                    await asyncio.wait_for(self._poll_event.wait(), timeout=remaining)
                except TimeoutError:
                    return []
                items = self._drain_poll_items(host=clean_host, target=clean_target, ack=ack)
                if items:
                    return items
        finally:
            self._active_pollers.pop(poller_id, None)


class SubscriberVoiceBridge:
    """VoiceHostAdapter backed by the Hub's loopback VoiceSubscriberBus."""

    name = "subscribe"

    def __init__(self, bus: VoiceSubscriberBus | None, *, ack_timeout_s: float = 2.5) -> None:
        self._bus = bus
        self._ack_timeout_s = ack_timeout_s

    async def deliver(
        self,
        utterance: VoiceUtterance,
        *,
        target: str = "",
    ) -> VoiceDeliveryResult:
        if self._bus is None:
            return VoiceDeliveryResult(
                delivered=False,
                backend=self.name,
                detail="subscriber bus not configured",
            )
        return await self._bus.deliver(
            utterance,
            target=target,
            ack_timeout_s=self._ack_timeout_s,
        )


def resolve_paseo_cli(explicit: str = "") -> str | None:
    """Locate the Paseo CLI executable without shell probing."""
    candidates: list[str] = []
    if explicit and explicit.strip():
        candidates.append(explicit.strip())
    env_cli = os.environ.get("PASEO_CLI", "").strip()
    if env_cli:
        candidates.append(env_cli)
    for name in ("paseo", "paseo.cmd", "paseo.exe"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    if os.name == "nt" and _WINDOWS_PASEO_FALLBACK.is_file():
        candidates.append(str(_WINDOWS_PASEO_FALLBACK))
    for candidate in candidates:
        p = Path(candidate)
        if p.is_file():
            return str(p)
    return None


def build_paseo_send_command(
    cli_path: str,
    target_id: str,
    prompt_file: Path,
    *,
    behavior: str = "steer",
) -> tuple[list[str], dict[str, str]]:
    """Build argv + env for ``paseo send --prompt-file`` without shell injection.

    When ``cli_path`` is the bundled Windows ``paseo.cmd`` shim, this invokes
    ``Paseo.exe`` directly with ``ELECTRON_RUN_AS_NODE=1`` so ``cmd.exe`` never
    touches any argument.
    """
    safe_target = validate_target_id(target_id)
    if not safe_target:
        raise ValueError("Paseo target agent ID is required")
    safe_behavior = behavior if behavior in ("steer", "queue", "interrupt") else "steer"
    send_args = [
        "send",
        "--behavior",
        safe_behavior,
        "--no-wait",
        "--json",
        safe_target,
        "--prompt-file",
        str(prompt_file),
    ]
    p = Path(cli_path)
    env = dict(os.environ)
    if os.name == "nt" and p.suffix.lower() in (".cmd", ".bat"):
        resources_dir = p.parent.parent
        paseo_exe = resources_dir.parent / "Paseo.exe"
        runner_js = resources_dir / "app.asar.unpacked" / "dist" / "daemon" / "node-entrypoint-runner.js"
        cli_js = resources_dir / "app.asar" / "node_modules" / "@getpaseo" / "cli" / "dist" / "index.js"
        if paseo_exe.is_file() and runner_js.is_file():
            env["ELECTRON_RUN_AS_NODE"] = "1"
            env["PASEO_NODE_ENV"] = "production"
            env["PASEO_CLI"] = str(p)
            return (
                [
                    str(paseo_exe),
                    "--disable-warning=DEP0040",
                    str(runner_js),
                    "node-script",
                    str(cli_js),
                    *send_args,
                ],
                env,
            )
        comspec = os.environ.get("COMSPEC") or "cmd.exe"
        return ([comspec, "/d", "/c", str(p), *send_args], env)
    return ([str(p), *send_args], env)


class PaseoVoiceBridge:
    """Deliver spoken utterances to a Paseo agent via ``paseo send --behavior steer``."""

    name = "paseo"

    def __init__(
        self,
        *,
        default_target: str = "",
        cli_path: str = "",
        timeout_s: float = _SAFE_SUBPROCESS_TIMEOUT_S,
        runner: Callable[..., Any] | None = None,
        use_env_fallback: bool = True,
    ) -> None:
        self._default_target = str(default_target or "").strip()
        self._cli_path = str(cli_path or "").strip()
        self._timeout_s = float(timeout_s)
        self._runner = runner
        self._use_env_fallback = bool(use_env_fallback)

    def resolve_target(self, target: str = "") -> str:
        raw = str(target or "").strip() or self._default_target
        if not raw and self._use_env_fallback:
            raw = os.environ.get("PASEO_AGENT_ID", "").strip()
        return validate_target_id(raw) if raw else ""

    async def deliver(
        self,
        utterance: VoiceUtterance,
        *,
        target: str = "",
    ) -> VoiceDeliveryResult:
        if not utterance.text:
            return VoiceDeliveryResult(delivered=False, backend=self.name, error="empty utterance")
        try:
            resolved_target = self.resolve_target(target)
        except ValueError as exc:
            return VoiceDeliveryResult(delivered=False, backend=self.name, error=str(exc))
        if not resolved_target:
            return VoiceDeliveryResult(
                delivered=False,
                backend=self.name,
                detail="no Paseo agent target registered",
            )
        cli = resolve_paseo_cli(self._cli_path)
        if not cli:
            return VoiceDeliveryResult(
                delivered=False,
                backend=self.name,
                target=resolved_target,
                error="paseo CLI not found",
            )
        behavior = "interrupt" if utterance.mode == "interrupt" and utterance.stop else "steer"
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                prefix="freefall-voice-",
                suffix=".txt",
                delete=False,
            ) as fh:
                fh.write(utterance.text)
                tmp_path = Path(fh.name)
            argv, env = build_paseo_send_command(cli, resolved_target, tmp_path, behavior=behavior)
            rc, stdout, stderr = await self._exec(argv, env)
            if rc == 0:
                return VoiceDeliveryResult(
                    delivered=True,
                    backend=self.name,
                    target=resolved_target,
                    detail=f"paseo:{resolved_target} ({behavior})",
                )
            err = (stderr or stdout or f"exit {rc}").strip()[:240]
            return VoiceDeliveryResult(
                delivered=False,
                backend=self.name,
                target=resolved_target,
                error=err,
            )
        except TimeoutError:
            return VoiceDeliveryResult(
                delivered=False,
                backend=self.name,
                target=resolved_target,
                error=f"paseo send timed out after {self._timeout_s:.1f}s",
            )
        except Exception as exc:
            return VoiceDeliveryResult(
                delivered=False,
                backend=self.name,
                target=resolved_target,
                error=f"{type(exc).__name__}: {exc}"[:240],
            )
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    async def _exec(self, argv: list[str], env: dict[str, str]) -> tuple[int, str, str]:
        if self._runner is not None:
            res = self._runner(argv, env)
            if asyncio.iscoroutine(res):
                res = await res
            return res
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        try:
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=self._timeout_s)
        except TimeoutError:
            proc.kill()
            await proc.communicate()
            raise
        return (
            int(proc.returncode or 0),
            out_b.decode("utf-8", errors="replace"),
            err_b.decode("utf-8", errors="replace"),
        )


class HttpVoiceBridge:
    """Push spoken utterances via JSON HTTP POST to a loopback endpoint."""

    name = "http"

    def __init__(self, url: str, *, timeout_s: float = 5.0) -> None:
        self._url = validate_loopback_http_url(url)
        self._timeout_s = float(timeout_s)

    async def deliver(
        self,
        utterance: VoiceUtterance,
        *,
        target: str = "",
    ) -> VoiceDeliveryResult:
        if not utterance.text:
            return VoiceDeliveryResult(delivered=False, backend=self.name, error="empty utterance")
        body = {**utterance.to_payload(), "target": str(target or "").strip()}
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=self._timeout_s) as client:
                resp = await client.post(self._url, json=body)
            if 200 <= resp.status_code < 300:
                return VoiceDeliveryResult(
                    delivered=True,
                    backend=self.name,
                    target=self._url,
                    detail=f"http:{resp.status_code}",
                )
            return VoiceDeliveryResult(
                delivered=False,
                backend=self.name,
                target=self._url,
                error=f"HTTP {resp.status_code}",
            )
        except Exception as exc:
            return VoiceDeliveryResult(
                delivered=False,
                backend=self.name,
                target=self._url,
                error=f"{type(exc).__name__}: {exc}"[:240],
            )


class CmdVoiceBridge:
    """Run a user-configured local command template with ``shell=False``."""

    name = "cmd"

    def __init__(self, template: str, *, timeout_s: float = _SAFE_SUBPROCESS_TIMEOUT_S) -> None:
        cleaned = str(template or "").strip()
        if not cleaned:
            raise ValueError("cmd voice bridge requires a non-empty command template")
        raw_tokens = shlex.split(cleaned, posix=(os.name != "nt"))
        tokens: list[str] = []
        for tok in raw_tokens:
            if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
                tok = tok[1:-1]
            tokens.append(tok)
        self._tokens = tokens
        if not self._tokens:
            raise ValueError("cmd voice bridge requires a non-empty command template")
        self._timeout_s = float(timeout_s)

    async def deliver(
        self,
        utterance: VoiceUtterance,
        *,
        target: str = "",
    ) -> VoiceDeliveryResult:
        if not utterance.text:
            return VoiceDeliveryResult(delivered=False, backend=self.name, error="empty utterance")
        safe_target = str(target or "").strip()
        values = {
            "text": utterance.text,
            "id": utterance.id,
            "mode": utterance.mode,
            "target": safe_target,
        }
        argv = [
            re.sub(
                r"\{(text|id|mode|target)\}",
                lambda m: values[m.group(1)],
                token,
            )
            for token in self._tokens
        ]
        env = dict(os.environ)
        env.update(
            {
                "FREEFALL_VOICE_TEXT": utterance.text,
                "FREEFALL_VOICE_ID": utterance.id,
                "FREEFALL_VOICE_MODE": utterance.mode,
                "FREEFALL_VOICE_TARGET": safe_target,
                "FREEFALL_VOICE_STOP": "1" if utterance.stop else "0",
            }
        )
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            try:
                out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=self._timeout_s)
            except TimeoutError:
                proc.kill()
                await proc.communicate()
                return VoiceDeliveryResult(
                    delivered=False,
                    backend=self.name,
                    target=argv[0],
                    error=f"cmd timed out after {self._timeout_s:.1f}s",
                )
            if int(proc.returncode or 0) == 0:
                return VoiceDeliveryResult(
                    delivered=True,
                    backend=self.name,
                    target=argv[0],
                    detail=f"cmd:{Path(argv[0]).name}",
                )
            err = (err_b or out_b).decode("utf-8", errors="replace").strip()[:240]
            return VoiceDeliveryResult(
                delivered=False,
                backend=self.name,
                target=argv[0],
                error=err or f"exit {proc.returncode}",
            )
        except Exception as exc:
            return VoiceDeliveryResult(
                delivered=False,
                backend=self.name,
                target=argv[0],
                error=f"{type(exc).__name__}: {exc}"[:240],
            )


class AutoVoiceBridge:
    """Try live loopback subscribers first (Pi/Claude/Codex), then Paseo."""

    name = "auto"

    def __init__(
        self,
        *,
        subscriber_bus: VoiceSubscriberBus | None = None,
        paseo: PaseoVoiceBridge | None = None,
    ) -> None:
        self._subscriber = SubscriberVoiceBridge(subscriber_bus) if subscriber_bus is not None else None
        self._bus = subscriber_bus
        self._paseo = paseo or PaseoVoiceBridge()

    async def deliver(
        self,
        utterance: VoiceUtterance,
        *,
        target: str = "",
    ) -> VoiceDeliveryResult:
        if self._subscriber is not None and self._bus is not None and self._bus.has_live_clients():
            sub_res = await self._subscriber.deliver(utterance, target=target)
            if sub_res.delivered:
                return sub_res
        paseo_res = await self._paseo.deliver(utterance, target=target)
        if paseo_res.delivered:
            return paseo_res
        return VoiceDeliveryResult(
            delivered=False,
            backend=self.name,
            target=paseo_res.target,
            detail=paseo_res.detail or "no connected subscriber or Paseo target",
            error=paseo_res.error,
        )


_VOICE_BRIDGE_REGISTRY: dict[str, Callable[[Any, str, VoiceSubscriberBus | None], VoiceHostAdapter]] = {}


def register_voice_bridge(
    name: str,
    factory: Callable[[Any, str, VoiceSubscriberBus | None], VoiceHostAdapter],
) -> None:
    """Register a custom voice host push backend by lowercase scheme name."""
    key = str(name or "").strip().lower()
    if not key:
        raise ValueError("voice bridge name must not be empty")
    _VOICE_BRIDGE_REGISTRY[key] = factory


def list_voice_bridges() -> list[str]:
    built_ins = ["off", "auto", "paseo", "subscribe", "http", "cmd"]
    custom = sorted(k for k in _VOICE_BRIDGE_REGISTRY if k not in built_ins)
    return built_ins + custom


def make_voice_bridge(
    spec: str | None,
    cfg: Any = None,
    *,
    subscriber_bus: VoiceSubscriberBus | None = None,
) -> VoiceHostAdapter | None:
    """Build a VoiceHostAdapter from a config spec (or None when disabled)."""
    raw = str(spec if spec is not None else getattr(cfg, "voice_bridge", "auto") or "auto").strip()
    if not raw or raw.lower() in ("off", "none", "disabled", "false", "0"):
        return None
    scheme, sep, arg = raw.partition(":")
    key = scheme.strip().lower()
    arg = arg.strip() if sep else ""
    default_target = str(getattr(cfg, "voice_bridge_target", "") or "").strip()

    if key in _VOICE_BRIDGE_REGISTRY:
        return _VOICE_BRIDGE_REGISTRY[key](cfg, arg, subscriber_bus)
    if key == "auto":
        return AutoVoiceBridge(
            subscriber_bus=subscriber_bus,
            paseo=PaseoVoiceBridge(default_target=default_target, use_env_fallback=False),
        )
    if key == "paseo":
        return PaseoVoiceBridge(default_target=arg or default_target)
    if key == "subscribe":
        return SubscriberVoiceBridge(subscriber_bus)
    if key == "http":
        return HttpVoiceBridge(arg)
    if key == "cmd":
        return CmdVoiceBridge(arg)
    raise ValueError(
        f"unknown voice_bridge spec {raw!r}; expected one of: {', '.join(list_voice_bridges())}"
    )
