"""WebSocket sessions, loopback voice subscriber bus, and owner-only local control channel."""

import asyncio
import json
import struct
import time
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import serve as listen
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response

from .dispatch import DryRunOnly
from .ipc import control_path_for, start_control_server
from .session import Session
from .voice_bridge import VoiceSubscriberBus, is_loopback_connection, validate_target_id


def socket_path(port):
    return control_path_for(port)


class Hub:
    def __init__(self, cfg):
        self.cfg = cfg
        self.sessions = set()
        self.voice_bus = VoiceSubscriberBus()
        self.voice_host_registry: dict = {}

    def register_voice_host(
        self,
        *,
        host: str = "",
        target: str = "",
        paseo_agent_id: str = "",
    ) -> dict:
        clean_host = str(host or "").strip()[:64]
        raw_target = str(target or paseo_agent_id or "").strip()
        clean_target = validate_target_id(raw_target) if raw_target else ""
        if clean_host:
            self.voice_host_registry["host"] = clean_host
        if clean_target:
            self.voice_host_registry["target"] = clean_target
        if paseo_agent_id:
            self.voice_host_registry["paseo_agent_id"] = validate_target_id(str(paseo_agent_id).strip())
        self.voice_host_registry["updated_at"] = round(time.time(), 3)
        return {
            "ok": True,
            "registered": dict(self.voice_host_registry),
            "subscribers": self.voice_bus.status(),
        }

    async def process_request(self, connection, request):
        """Serve loopback HTTP ``GET /v1/voice/poll`` alongside WebSocket endpoints."""
        parsed = urlsplit(request.path)
        if parsed.path != "/v1/voice/poll":
            return None
        if not is_loopback_connection(connection):
            return Response(
                403,
                "Forbidden",
                Headers([("Content-Type", "application/json")]),
                b'{"ok":false,"error":"loopback only"}',
            )
        qs = parse_qs(parsed.query)
        host = (qs.get("host") or ["unknown"])[0]
        target = (qs.get("target") or [""])[0]
        raw_timeout = (qs.get("timeout") or ["25"])[0]
        raw_ack = (qs.get("ack") or ["1"])[0].strip().lower()
        try:
            timeout_s = float(raw_timeout)
        except ValueError:
            timeout_s = 25.0
        ack = raw_ack not in ("0", "false", "no", "off")
        utterances = await self.voice_bus.poll(
            host=host,
            target=target,
            timeout_s=timeout_s,
            ack=ack,
        )
        body = json.dumps(
            {
                "ok": True,
                "session_online": bool(self.sessions),
                "utterances": utterances,
            }
        ).encode("utf-8")
        return Response(
            200,
            "OK",
            Headers(
                [
                    ("Content-Type", "application/json"),
                    ("Cache-Control", "no-store"),
                ]
            ),
            body,
        )

    async def _voice_subscribe_ws(self, ws, query: str):
        if not is_loopback_connection(ws):
            await ws.close(1008, "loopback only")
            return
        qs = parse_qs(query)
        host = (qs.get("host") or ["unknown"])[0]
        target = (qs.get("target") or [""])[0]
        sub_id = self.voice_bus.register_ws(ws, host=host, target=target)
        try:
            await ws.send(
                json.dumps(
                    {
                        "type": "voice.subscribed",
                        "host": host,
                        "target": target,
                        "session_online": bool(self.sessions),
                    }
                )
            )
            async for raw in ws:
                if not isinstance(raw, str):
                    continue
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                mtype = msg.get("type")
                if mtype == "voice.ack":
                    self.voice_bus.ack(
                        sub_id,
                        str(msg.get("id") or ""),
                        bool(msg.get("ok", True)),
                    )
                elif mtype == "ping":
                    await ws.send(json.dumps({"type": "pong"}))
        except ConnectionClosed:
            pass
        finally:
            self.voice_bus.unregister_ws(sub_id)

    async def websocket(self, ws):
        parsed = urlsplit(ws.request.path)
        if parsed.path == "/v1/voice/subscribe":
            await self._voice_subscribe_ws(ws, parsed.query)
            return
        if parsed.path != "/v1/session":
            await ws.close(1008, "expected /v1/session or /v1/voice/subscribe")
            return
        s = Session(
            self.cfg,
            ws,
            voice_bus=self.voice_bus,
            voice_host_registry=self.voice_host_registry,
        )
        try:
            raw = await asyncio.wait_for(ws.recv(), 10)
            if not isinstance(raw, str):
                raise ValueError
            first = json.loads(raw)
            if not isinstance(first["data"], dict):
                raise ValueError
            if first["type"] != "session.create":
                raise ValueError
            await s.create(first["data"])
            self.sessions.add(s)
            async for msg in ws:
                try:
                    await s.receive(msg)
                except DryRunOnly as exc:
                    await s.emit("error", code="dry_run_only", message=str(exc))
                except (
                    ValueError,
                    TypeError,
                    KeyError,
                    AttributeError,
                    RecursionError,
                    OverflowError,
                    SyntaxError,
                    struct.error,
                    OSError,
                ):
                    await s.emit(
                        "error",
                        code="bad_event",
                        message="Invalid event or busy session",
                    )
        except (ValueError, TypeError, KeyError, IndexError, RecursionError, TimeoutError):
            await ws.close(1008, "invalid session.create or missing consent")
        except ConnectionClosed:
            pass
        finally:
            self.sessions.discard(s)
            await s.close()

    async def control(self, reader, writer):
        try:
            req = json.loads(await asyncio.wait_for(reader.readline(), 5))
            if isinstance(req, dict) and req.get("op") == "register_voice_host":
                result = {
                    "value": self.register_voice_host(
                        host=str(req.get("host") or ""),
                        target=str(req.get("target") or ""),
                        paseo_agent_id=str(req.get("paseo_agent_id") or ""),
                    )
                }
            elif not self.sessions:
                result = {"offline": True}
            elif len(self.sessions) > 1:
                raise ValueError("connect only one app for MCP control")
            else:
                result = {"value": await next(iter(self.sessions)).call(**req)}
        except ValueError as exc:
            result = {"error": str(exc)}
        except Exception:
            result = {"error": "control request failed"}
        try:
            writer.write(json.dumps(result).encode() + b"\n")
            await writer.drain()
        finally:
            writer.close()


async def serve(host, port, cfg):
    hub = Hub(cfg)
    async with listen(
        hub.websocket,
        host,
        port,
        max_size=8 << 20,
        origins=[None],
        process_request=hub.process_request,
    ):
        async with start_control_server(hub.control, socket_path(port)):
            await asyncio.Future()
