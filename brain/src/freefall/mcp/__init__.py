"""Freefall MCP tools. The app is the only live input backend."""

import asyncio
import atexit
import hmac
import json
import os
import time
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.server import Settings
from mcp.types import ImageContent, TextContent
from starlette.responses import Response
from pydantic import BaseModel, BeforeValidator, Field

from ..config import load_config
from ..server import Session, socket_path
from ..server.ipc import open_control_connection
from ..server.lease import BusyVoiceError
from ..server.office_com import ALLOWLIST_OPS
from ..server.program import normalize_return_frame, normalize_subop_args
from ..server.session import point_command_line
from .headless import HeadlessManager, is_headless_env, resolve_headless_mode

Mode = Literal["dry-run", "background", "drive"]
# Models send "True" or an over-quoted '"image"'; clean those up before validation.
ReturnFrame = Annotated[
    bool | Literal["diff", "image", "text", "auto"], BeforeValidator(normalize_return_frame)
]

_OFFICE_SUBOPS_DESC = "|".join(f"'{op}'" for op in sorted(ALLOWLIST_OPS))
_FREEFALL_UI_DESCRIPTION = (
    "Zero-GPU X-Ray UI Automation (with optional state_id from op='tree' for fail-closed state binding), "
    "offline OCR (find_text), "
    f"scoped WinCOM Office ops (op='office', params={{'subop':{_OFFICE_SUBOPS_DESC}, ...}}), "
    "EchoPath macro replay (op='macro', params={'subop':'list'|'match'|'save'|'replay'|'auto_replay', ...}), "
    "cross-app program macros (op='macro', params={'subop':'save_program','name':'<goal>','steps':[<freefall_run steps with {{param}} placeholders>]} then {'subop':'replay_program','macro_id':'...','params':{...}}; typed text must be a placeholder), "
    "and local Micro-Planner / 0-LLM Fast-Router single-step or multi-step fast-loop execution (op='plan', query='<goal>', params={'execute': False, 'loop': False, 'use_fast_router': True, 'max_steps': 5, 'done_visual': '...', 'stagnation_limit': 2, 'min_confidence': ..., 'verify_inline': ..., 'fresh': ..., 'max_elements': ...})."
)


def _compact_act_line(line: str) -> str:
    """Shorten oversized clipboard echoes in confirmed command lines."""
    if not isinstance(line, str):
        return str(line)
    if line.startswith('clipboard "') and len(line) > 72:
        suffix = ""
        end_quote = line.rfind('"')
        if end_quote > 10:
            suffix = line[end_quote + 1 :]
        preview = line[11:43].replace("\n", "\\n").replace("\t", "\\t")
        return f'clipboard "{preview}..." ({len(line)} chars){suffix}'
    return line


def _compact_act_results(results):
    """Collapse consecutive plain `(ok)` batch lines while preserving errors and notes."""
    if not isinstance(results, list) or not results:
        return results
    shortened = [_compact_act_line(item) for item in results]
    if len(shortened) == 1:
        return shortened
    out: list[str] = []
    plain_ok_run = 0
    for item in shortened:
        is_plain_ok = (
            isinstance(item, str)
            and item.endswith(" (ok)")
            and "[" not in item
            and "error" not in item.lower()
            and "denied" not in item.lower()
            and not item.startswith("expect visual:")
        )
        if is_plain_ok:
            plain_ok_run += 1
            continue
        if plain_ok_run > 0:
            out.append(f"ok ({plain_ok_run} steps)")
            plain_ok_run = 0
        out.append(item)
    if plain_ok_run > 0:
        out.append(f"ok ({plain_ok_run} steps)")
    return out


def _detach_images(value, images: list[str]):
    """Copy `value` with a short note for each base64 `jpeg`, collecting them in order."""
    if isinstance(value, dict):
        detached = {}
        for key, item in value.items():
            if key == "jpeg" and isinstance(item, str) and item:
                images.append(item)
                detached[key] = "[image attached]"
            else:
                detached[key] = _detach_images(item, images)
        return detached
    if isinstance(value, (list, tuple)):
        return [_detach_images(item, images) for item in value]
    return value


def _tool_json(value) -> str:
    """Compact UTF-8 JSON for host-model tool results."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


class LocalHTTP(FastMCP):
    def streamable_http_app(self):
        token = os.environ.get("FREEFALL_MCP_TOKEN", "")
        if len(token) < 32 or not token.isascii() or not token.isprintable() or " " in token:
            raise ValueError("Set FREEFALL_MCP_TOKEN to a random token (32+ printable ASCII characters, no spaces)")
        expected = ("Bearer " + token).encode()
        app = super().streamable_http_app()

        def authenticate(next_app):
            async def handle(scope, receive, send):
                if scope["type"] == "http":
                    values = [v for k, v in scope["headers"] if k.lower() == b"authorization"]
                    if len(values) != 1 or not hmac.compare_digest(values[0], expected):
                        return await Response(status_code=401, headers={"WWW-Authenticate": "Bearer"})(scope, receive, send)
                await next_app(scope, receive, send)
            return handle

        app.add_middleware(authenticate)
        return app


class Decision(BaseModel):
    name: str
    kind: Literal["predicate", "choice", "score"]
    instructions: str
    options: list[str] | None = None
    levels: int | None = Field(None, ge=2, le=10)


class Bridge:
    def __init__(self):
        self.local = None
        self._voice_ledger_seq = 0
        self.is_shared_hub = False
        self._voice_host_registered = False

    async def register_voice_host_from_env(self) -> None:
        """Best-effort bind of the current Paseo/host identity on the shared Hub."""
        if self._voice_host_registered:
            return
        paseo_id = os.environ.get("PASEO_AGENT_ID", "").strip()
        explicit_target = os.environ.get("FREEFALL_VOICE_BRIDGE_TARGET", "").strip()
        host_name = os.environ.get("FREEFALL_VOICE_HOST", "").strip() or (
            "paseo" if paseo_id else ""
        )
        if not (paseo_id or explicit_target):
            return
        path = socket_path(int(os.getenv("FREEFALL_PORT", "8765")))
        try:
            reader, writer, token = await open_control_connection(path)
        except (FileNotFoundError, ConnectionRefusedError, OSError):
            return
        try:
            payload = {
                "op": "register_voice_host",
                "host": host_name or "mcp",
                "target": explicit_target or paseo_id,
                "paseo_agent_id": paseo_id,
            }
            if token is not None:
                payload["token"] = token
            writer.write(json.dumps(payload).encode() + b"\n")
            await writer.drain()
            await asyncio.wait_for(reader.readline(), timeout=2.0)
            self._voice_host_registered = True
        except Exception:
            pass
        finally:
            writer.close()

    async def close(self):
        if self.local:
            await self.local.close()
            self.local = None

    async def call(self, op, **args):
        if not self._voice_host_registered:
            await self.register_voice_host_from_env()
        path = socket_path(int(os.getenv("FREEFALL_PORT", "8765")))
        try:
            reader, writer, token = await open_control_connection(path)
        except (FileNotFoundError, ConnectionRefusedError, OSError):
            pass
        else:
            try:
                payload = dict(op=op, **args)
                if token is not None:
                    payload["token"] = token
                writer.write(json.dumps(payload).encode() + b"\n")
                await writer.drain()
                response = json.loads(await reader.readline())
            finally:
                writer.close()
            if isinstance(response, dict) and not response.get("offline"):
                self.is_shared_hub = True
            if "error" in response:
                message = response["error"]
                if isinstance(message, str) and message.startswith("busy_voice"):
                    reason = message.partition(":")[2].strip() or message
                    raise BusyVoiceError(reason)
                raise ValueError(message)
            if "value" in response:
                await self.close()
                return response["value"]
        self.is_shared_hub = False
        if not self.local:
            cfg = load_config()
            self.local = Session(cfg)
            if os.environ.get("FREEFALL_MCP_ALLOW_LIVE") == "1":
                target = os.environ.get("FREEFALL_TARGET_APP", "").strip() or None
                self.local.target_app = target
                self.local.consent = True
                self.local.modes = {"dry-run", "drive"} | ({"background"} if target else set())
        return await self.local.call(op, **args)


def is_shared_hub(bridge=None) -> bool:
    """True when this bridge or session talks to a running shared hub session."""
    return bool(getattr(bridge, "is_shared_hub", False))


def build(bridge=None, host="127.0.0.1", port=8766, *, http=False):
    bridge = bridge or Bridge()
    observe_cursor = 0
    startup_pending = True

    @asynccontextmanager
    async def lifespan(server):
        reg = getattr(bridge, "register_voice_host_from_env", None)
        if callable(reg):
            try:
                await reg()
            except Exception:
                pass
        try:
            yield {}
        finally:
            await bridge.close()

    # Resolve the SDK lifespan forward reference before settings validation.
    Settings.model_rebuild()
    server = LocalHTTP if http else FastMCP
    m = server(
        "freefall",
        host=host,
        port=port,
        stateless_http=http,
        lifespan=None if http else lifespan,
    )

    @m.tool()
    async def freefall_observe(
        crop: list[int] | None = None,
        zoom: float = 1.0,
        annotate_ui: bool = False,
        include_ui_tree: bool = False,
        include_ocr: bool = False,
        max_edge: int | None = None,
        mode: Literal["auto", "diff", "image", "text"] = "auto",
        detail: Literal["brief", "normal", "full"] | None = None,
        fresh: bool = False,
        since: int | None = None,
    ):
        """Return screen state plus unread voice_events/ledger_seq.
        Default mode='auto' is text-first (UIA/OCR diffs + windows = 0 vision tokens; attaches a compact JPEG only when UIA+OCR are empty).
        mode='text' never attaches an image; mode='diff' sends only the changed-region crop (~80% fewer vision tokens, or none if unchanged); mode='image' sends the frame.
        detail='brief' gives focus, top windows/elements/OCR; 'normal' gives the full summaries; 'full' adds the complete ui_tree and OCR for reading text. When omitted, mode='image' defaults to 'normal' (1:1 with the wire frame, 1366px on the 1366x854 client); other modes default to 'brief'.
        Image resolution follows detail (brief<=960px, normal<=1366px, full<=1600px) unless max_edge overrides it. Payloads report frame_size, image_size and either coord_space='1:1_frame_pixels' or coord_scale, so click coordinates are always frame pixels. The first observe of a session carries one compact 'startup' lane-health line."""
        nonlocal observe_cursor, startup_pending
        t0 = time.perf_counter()
        effective_mode = (
            "image"
            if mode == "auto"
            and (annotate_ui or crop is not None or zoom > 1.01 or max_edge is not None)
            else mode
        )
        effective_detail = detail or ("normal" if effective_mode == "image" else "brief")
        data = await bridge.call(
            "observe",
            crop=crop,
            zoom=zoom,
            annotate_ui=annotate_ui,
            include_ui_tree=include_ui_tree,
            include_ocr=include_ocr,
            max_edge=max_edge,
            mode=effective_mode,
            detail=effective_detail,
            startup=startup_pending,
            fresh=fresh,
        )
        if not isinstance(data, dict):
            data = {"value": data}
        if "startup" in data:
            startup_pending = False
        has_bridge_cursor = hasattr(bridge, "_voice_ledger_seq")
        current_cursor = int(getattr(bridge, "_voice_ledger_seq", 0) or 0) if has_bridge_cursor else observe_cursor
        cursor = max(0, int(since)) if since is not None else current_cursor
        try:
            page = await bridge.call("ledger", since=cursor, limit=200)
        except Exception:
            page = {"entries": [], "seq": cursor}
        if not isinstance(page, dict):
            page = {"entries": [], "seq": cursor}
        raw_entries = page.get("entries")
        if not isinstance(raw_entries, list):
            raw_entries = []
        voice_events = [
            entry
            for entry in raw_entries
            if isinstance(entry, dict)
            and (entry.get("source") == "voice" or entry.get("kind") == "handoff")
        ]
        if voice_events:
            data["voice_events"] = voice_events
        else:
            data.pop("voice_events", None)
        ledger_seq = page.get("seq", page.get("latest_seq", cursor))
        try:
            ledger_seq = max(0, int(ledger_seq))
        except (TypeError, ValueError):
            ledger_seq = cursor
        data["ledger_seq"] = ledger_seq
        next_cursor = max(current_cursor, ledger_seq)
        if has_bridge_cursor:
            bridge._voice_ledger_seq = next_cursor
        else:
            observe_cursor = next_cursor
        timings = data.get("timings")
        if not isinstance(timings, dict):
            timings = {}
            data["timings"] = timings
        timings.setdefault("total_ms", round((time.perf_counter() - t0) * 1000.0, 1))
        jpeg = data.pop("jpeg", None)
        content = [TextContent(type="text", text=_tool_json(data))]
        if jpeg:
            content.append(ImageContent(type="image", data=jpeg, mimeType="image/jpeg"))
        return content

    @m.resource(
        "freefall://activity",
        name="activity",
        description="Recent shared activity ledger entries (voice, MCP, tasks).",
        mime_type="application/json",
    )
    async def freefall_activity() -> str:
        try:
            page = await bridge.call("ledger", since=0, limit=200)
        except Exception as exc:
            page = {"entries": [], "seq": 0, "offline": True, "error": str(exc)[:200]}
        if not isinstance(page, dict):
            page = {"entries": [], "seq": 0}
        return _tool_json(page)

    @m.tool()
    async def freefall_run_task(
        text: str,
        mode: Mode = "dry-run",
        provider: str | None = None,
        decider: str | None = None,
    ) -> dict:
        """Start a task. Poll freefall_task_status with task_id. Drive needs explicit app consent."""
        return await bridge.call(
            "run_task", text=text, mode=mode, provider=provider, decider=decider
        )

    @m.tool()
    async def freefall_task_status(id: int) -> dict:
        """Look up one task by numeric ID, including notes and completion state."""
        return await bridge.call("task_status", id=id)

    @m.tool()
    async def freefall_tasks() -> list[dict]:
        """List this session's active, queued, done and stopped tasks."""
        return await bridge.call("tasks")

    @m.tool()
    async def freefall_act(
        lines: list[str],
        return_frame: ReturnFrame = "text",
        wait_change_ms: int = 800,
        annotate_ui: bool = False,
        verify_inline: bool = False,
        background: bool = False,
        compact: bool = True,
        base_epoch: int | None = None,
        expected_window: str | None = None,
        say: str | None = None,
    ):
        """Run a multi-step command batch in one turn to minimize LLM roundtrips and vision quota.
        Bundle related steps together: click ui:"Name", click text:"Label", type "text", clipboard "A\\tB\\n1\\t2", press ctrl+v, focus "Word", stroke 100 120 180 150 240 120 (multi-point freehand draw/curve in Paint), wait_settle 120 1500, expect window:"Word" 5000, expect visual:"Orange header && filter arrows visible" 4000, point "Click Save".
        For arithmetic keys, use press numpad_divide, numpad_multiply, numpad_add, or numpad_subtract (avoids German-keyboard Shift combos and stops Excel from treating plain '/' as the Lotus menu key).
        Semantic clicks (click ui:"..." / click text:"...") self-heal locally via UIA -> OCR -> local Deixis-0.8B (~150 ms, 0 cloud tokens), so prefer them over guessing pixel coordinates.
        Compound visual assertions separated by `&&` are verified in one single local d1-2B forward pass (0 cloud vision tokens).
        Pass base_epoch from freefall_observe to abort cleanly before destructive steps if an unexpected popup shifts the UI epoch during deliberation.
        Keep wait_settle quiet_ms small (100-250 ms). Ending a batch with wait_settle already settles, so Brain skips its redundant post-act settle. Avoid follow-up freefall_observe calls: the default return_frame="text" already returns the settled screen as `frame` (focused window, top UIA elements, UIA/OCR changes; 0 vision tokens). Pass return_frame="diff" (sharp changed-region crop, ~80% fewer vision tokens), return_frame="image" (exact 1:1 frame pixels, 1366px on the 1366x854 client) or verify_inline=True (0 vision tokens) when text is not enough, and return_frame=False to skip the settle and state entirely.
        Pass `say="..."` to show and (when TTS is configured) speak a short pre-batch status line in the top HUD. Without `say`, Freefall still narrates a concise HUD-only action summary.
        By default compact=True summarizes consecutive plain `(ok)` lines into `ok (N steps)` while keeping errors, strategies and steering intact.
        When a step fails and a dict is returned, failure_context carries failed_step_index, remaining_lines, active_window and top UIA elements so no extra observe is needed.
        If the response contains a 'steering' list (spoken live by the user while you acted), apply it immediately as high-priority user guidance."""
        t0 = time.perf_counter()
        return_frame = normalize_return_frame(return_frame)
        act_kwargs = dict(
            lines=lines,
            return_frame=return_frame,
            wait_change_ms=wait_change_ms,
            annotate_ui=annotate_ui,
            verify_inline=verify_inline,
            background=background,
        )
        if base_epoch is not None:
            act_kwargs["base_epoch"] = base_epoch
        if expected_window is not None:
            act_kwargs["expected_window"] = expected_window
        if isinstance(say, str) and say.strip():
            act_kwargs["say"] = say
        res = await bridge.call("act", **act_kwargs)
        if compact and not background:
            if isinstance(res, list):
                res = _compact_act_results(res)
            elif isinstance(res, dict) and isinstance(res.get("results"), list):
                res = {**res, "results": _compact_act_results(res["results"])}
        # A batch aborted by the epoch guard ran nothing and comes back without a frame.
        if background or not return_frame or not isinstance(res, dict) or "frame" not in res:
            return res
        frame = res.pop("frame")
        jpeg = frame.pop("jpeg", None)
        payload = {"results": res["results"], "frame": frame}
        if "verify" in res:
            payload["verify"] = res["verify"]
        # The user may also speak while the screen settles; the frame carries those notes.
        steering = [*(res.get("steering") or []), *(frame.pop("steering", None) or [])]
        if steering:
            payload["steering"] = steering
        if "failure_context" in res:
            payload["failure_context"] = res["failure_context"]
        if "trace_ms" in res:
            payload["trace_ms"] = res["trace_ms"]
        timings = res.get("timings")
        if not isinstance(timings, dict):
            timings = {}
        timings.setdefault("total_ms", round((time.perf_counter() - t0) * 1000.0, 1))
        payload["timings"] = timings
        content = [TextContent(type="text", text=_tool_json(payload))]
        if jpeg:
            content.append(ImageContent(type="image", data=jpeg, mimeType="image/jpeg"))
        return content

    @m.tool()
    async def freefall_run(
        steps: list[dict],
        return_final: Literal["text", "image", "none"] = "text",
        max_steps: int = 32,
        yield_on_steer: bool = False,
    ):
        """Run a multi-lane program in ONE cloud round-trip.

        Batch mixed lanes instead of paying a model round-trip per lane: `window` (list/launch/focus/maximize/restore), `ui` (tree/act/office/macro/plan), `office` (shorthand for ui office), `act` (keyboard/mouse/stroke/point DSL lines), `browser` (CDP DOM), `point` (pointer lane), `say` (HUD/TTS), `observe` (screen/OCR/UIA), `clipboard` (read/write), and `read`.
        Each step is {"op": <lane>, "args": {...}, "label": "optional", "on_fail": "stop"|"skip"|"retry", "when": "on_prev_ok"|"on_prev_fail"|"always", "expect": {"active_window_contains": "...", "ui_contains": "...", "result_contains": "..."}}. Steps run sequentially via their lane args. Name a lane's sub-operation `op` or `subop`, e.g. {"op":"window","args":{"op":"focus","target":"Excel"}} or {"op":"office","args":{"subop":"excel_write_range","start_cell":"A1","rows":[["A","B"]]}}. For 3 or more consecutive Office COM ops, prefer `office_batch` ({"op":"office","args":{"subop":"office_batch","ops":[...],"sheet":"...","stop_on_error":true}}) to reuse one COM attach per app.
        A `window` focus that does not reach the foreground fails its step, so by default the program stops before typing into another window. `launch` does not prove the foreground: add a focus step before `act`. To maximize, use {"op":"window","args":{"op":"maximize","target":"Paint"}}, never `press win+up` (it opens Snap Assist and loses the focus).
        `on_fail="retry"` retries once after 120 ms, `"skip"` continues past a failure, and `"stop"` (default) halts immediately and returns failed_step_index, failed_step, remaining_steps, results, state and timings for diagnosis without a follow-up observe. An `act` retry resumes at the failed line (see retried_lines) and never repeats lines that ran; a `launch` that timed out is not retried. A user stop or voice action halts the program whatever on_fail says.
        On success `return_final="text"` attaches a lightweight final_state (active_window + top UIA elements); `"image"` attaches a fresh observe image; `"none"` skips it. Images from steps and final_state follow the JSON as image content, in the order of their "[image attached]" notes. Unknown/disallowed ops or programs over max_steps (at most 100) are rejected before any step executes.
        `yield_on_steer=True` asks the hub to hand back control between steps when the user speaks a live correction, instead of finishing the program first. Such a program is not done even if `ok` is true: apply the returned `steering`, then send the `remaining_steps` that still fit."""
        program_kwargs: dict = dict(steps=steps, return_final=return_final, max_steps=max_steps)
        if yield_on_steer:
            program_kwargs["yield_on_steer"] = True
        res = await bridge.call("run_program", **program_kwargs)
        images: list[str] = []
        res = _detach_images(res, images)
        if not images:
            return res
        return [
            TextContent(type="text", text=_tool_json(res)),
            *(ImageContent(type="image", data=jpeg, mimeType="image/jpeg") for jpeg in images),
        ]

    @m.tool()
    async def freefall_say(text: str, speak: bool = True) -> dict:
        """Show a short status line in Freefall's Skydive-style top HUD and optionally speak it through the configured TTS backend (FREEFALL_TTS). Uses HUD-only when TTS is off or unavailable; pass speak=False for silent HUD narration."""
        return await bridge.call("say", text=text, speak=speak)

    @m.tool()
    async def freefall_point(
        instruction: str,
        return_frame: bool = False,
        wait_change_ms: int = 800,
        lane: Literal["auto", "ground", "dexter"] = "auto",
    ):
        """Hand one short mouse step, e.g. 'Click the "Apply" button', to the pointer lane.
        lane=auto resolves unambiguous UIA controls (including bare labels like "Speichern" or "Save", with DE/EN aliases) UIA-first (~94 ms) before falling back to the visual Grounder (with strip_top/strip_bottom single-probe fast path for ribbons/palettes/taskbars), and routes drags/servo to Dexter; lane=ground|dexter overrides.
        For multi-step workflows, prefer putting `point "..."` lines inside a bundled `freefall_act` call.
        The response reports ok, status, lane, latency_ms, cascade_stage (strip_top, strip_bottom, stage1_native_zoom, stage1_zoom_refined, or null) and cascade_probes."""
        t0 = time.perf_counter()
        res = await bridge.call(
            "act",
            lines=[point_command_line(instruction, lane)],
            return_frame=return_frame,
            wait_change_ms=wait_change_ms,
            point_telemetry=True,
        )
        if not return_frame:
            return res
        frame = res.pop("frame")
        jpeg = frame.pop("jpeg", None)
        payload = {**res, "frame": frame}
        timings = res.get("timings")
        if not isinstance(timings, dict):
            timings = {}
        timings.setdefault("total_ms", round((time.perf_counter() - t0) * 1000.0, 1))
        payload["timings"] = timings
        content = [TextContent(type="text", text=_tool_json(payload))]
        if jpeg:
            content.append(ImageContent(type="image", data=jpeg, mimeType="image/jpeg"))
        return content

    @m.tool(description=_FREEFALL_UI_DESCRIPTION)
    async def freefall_ui(
        op: Literal["tree", "act", "find_text", "office", "macro", "plan"] = "tree",
        id: str | None = None,
        action: Literal[
            "invoke",
            "click",
            "set_value",
            "set_text",
            "toggle",
            "expand",
            "collapse",
            "select",
            "scroll",
            "focus",
            "increment",
            "decrement",
        ] = "invoke",
        value: str | None = None,
        query: str | None = None,
        rect: list[int] | None = None,
        return_frame: bool = False,
        wait_change_ms: int = 600,
        fresh: bool = False,
        state_id: str | None = None,
        params: dict | None = None,
    ):
        t0 = time.perf_counter()
        if op in ("office", "macro"):
            call_params = normalize_subop_args(params or {})
            if "subop" not in call_params and value:
                call_params["subop"] = value
            return await bridge.call(op, **call_params)
        if op == "plan":
            raw_params = dict(params or {})
            goal = str(raw_params.get("goal") or query or value or "").strip()
            loop_enabled = bool(raw_params.get("loop", False))
            call_params: dict = {
                "goal": goal,
                "execute": bool(raw_params.get("execute", False)),
                "return_frame": raw_params.get("return_frame", return_frame),
            }
            if loop_enabled:
                call_params["loop"] = True
                if raw_params.get("verify_inline") is not None:
                    call_params["verify_inline"] = bool(raw_params["verify_inline"])
                else:
                    call_params["verify_inline"] = True
                if raw_params.get("fresh_tree") is not None:
                    call_params["fresh_tree"] = bool(raw_params["fresh_tree"])
                elif raw_params.get("fresh") is not None:
                    call_params["fresh_tree"] = bool(raw_params["fresh"])
                elif fresh:
                    call_params["fresh_tree"] = True
                if raw_params.get("max_steps") is not None:
                    call_params["max_steps"] = raw_params["max_steps"]
                if raw_params.get("done_visual") is not None:
                    call_params["done_visual"] = raw_params["done_visual"]
                if raw_params.get("stagnation_limit") is not None:
                    call_params["stagnation_limit"] = raw_params["stagnation_limit"]
                if raw_params.get("smart_verify") is not None:
                    call_params["smart_verify"] = bool(raw_params["smart_verify"])
                if raw_params.get("use_echopath") is not None:
                    call_params["use_echopath"] = bool(raw_params["use_echopath"])
                if raw_params.get("use_fast_router") is not None:
                    call_params["use_fast_router"] = bool(raw_params["use_fast_router"])
            else:
                call_params["verify_inline"] = bool(raw_params.get("verify_inline", False))
                call_params["fresh"] = bool(raw_params.get("fresh", fresh))
                if raw_params.get("use_fast_router") is not None:
                    call_params["use_fast_router"] = bool(raw_params["use_fast_router"])
            if raw_params.get("min_confidence") is not None:
                call_params["min_confidence"] = raw_params["min_confidence"]
            if raw_params.get("max_elements") is not None:
                call_params["max_elements"] = raw_params["max_elements"]
            res = await bridge.call("plan", **call_params)
            if (
                isinstance(res, dict)
                and isinstance(res.get("act"), dict)
                and isinstance(res["act"].get("frame"), dict)
                and res["act"]["frame"].get("jpeg")
            ):
                act_copy = dict(res["act"])
                frame_copy = dict(act_copy["frame"])
                jpeg = frame_copy.pop("jpeg", None)
                act_copy["frame"] = frame_copy
                payload = {**res, "act": act_copy}
                content = [TextContent(type="text", text=_tool_json(payload))]
                if jpeg:
                    content.append(ImageContent(type="image", data=jpeg, mimeType="image/jpeg"))
                return content
            return res
        effective_state_id = state_id
        if not effective_state_id and isinstance(params, dict):
            raw_sid = params.get("state_id")
            if isinstance(raw_sid, str) and raw_sid.strip():
                effective_state_id = raw_sid.strip()
        ui_kwargs: dict = {
            "subop": op,
            "id": id,
            "action": action,
            "value": value,
            "query": query,
            "rect": rect,
            "return_frame": return_frame,
            "wait_change_ms": wait_change_ms,
            "fresh": fresh,
        }
        if effective_state_id:
            ui_kwargs["state_id"] = effective_state_id
        res = await bridge.call("ui", **ui_kwargs)
        if return_frame and isinstance(res, dict) and "frame" in res:
            frame = res.pop("frame")
            jpeg = frame.pop("jpeg", None)
            timings = res.get("timings")
            if not isinstance(timings, dict):
                timings = {}
                res["timings"] = timings
            timings.setdefault("total_ms", round((time.perf_counter() - t0) * 1000.0, 1))
            content = [TextContent(type="text", text=_tool_json({**res, "frame": frame}))]
            if jpeg:
                content.append(ImageContent(type="image", data=jpeg, mimeType="image/jpeg"))
            return content
        if isinstance(res, dict):
            timings = res.get("timings")
            if not isinstance(timings, dict):
                res["timings"] = {"total_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
            elif "total_ms" not in timings:
                timings["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return res

    @m.tool()
    async def freefall_window(
        op: Literal["list", "launch", "focus", "maximize", "restore", "set_target", "set_display"] = "list",
        target: str | None = None,
        exe: str | None = None,
        args: list[str] | None = None,
        background: bool = True,
        display_id: int | None = None,
    ) -> dict:
        """List windows, launch apps without stealing focus (background=True), focus windows, maximize/restore and focus them natively (instead of win+up, which opens Snap Assist), or switch target app / monitor. When an app has several windows, focus/maximize/restore prefer the one this session launched last."""
        return await bridge.call(
            "window",
            subop=op,
            target=target,
            exe=exe,
            args=args,
            background=background,
            display_id=display_id,
        )

    @m.tool()
    async def freefall_workspace(
        op: Literal["status", "create", "launch", "attach", "pip_open", "pip_close", "unpark", "close"] = "status",
        mode: Literal["auto", "vdd", "pip", "rdp-child"] = "auto",
        target: str | None = None,
        exe: str | None = None,
        args: list[str] | None = None,
        display_id: int | None = None,
        width: int = 720,
        height: int = 450,
        offscreen: bool = True,
    ) -> dict:
        """Manage parallel Windows Virtual Display (VDD) and live Picture-in-Picture (PiP) workspaces. Use offscreen=True PiP in background mode; in drive mode use offscreen=False (or freefall_window launch) so Drive clicks land on-screen without opening PiP."""
        return await bridge.call(
            "workspace",
            subop=op,
            mode=mode,
            target=target,
            exe=exe,
            args=args,
            display_id=display_id,
            width=width,
            height=height,
            offscreen=offscreen,
        )

    @m.tool()
    async def freefall_clipboard(
        op: Literal["read", "write"] = "read",
        text: str | None = None,
    ) -> dict:
        """Read or write plain text in the Windows clipboard without extra roundtrips."""
        return await bridge.call("clipboard", subop=op, text=text)

    @m.tool()
    async def freefall_browser(
        op: Literal["tabs", "launch", "navigate", "snapshot", "click", "fill", "press", "eval", "screenshot"] = "snapshot",
        url: str | None = None,
        ref: str | None = None,
        text: str | None = None,
        key: str | None = None,
        script: str | None = None,
        tab_id: str | None = None,
        cdp_url: str | None = None,
        browser: str = "auto",
        port: int = 9222,
        headless: bool = False,
        offscreen: bool = False,
    ):
        """Fast CDP DOM/AX lane for Chrome, Edge, or Lightpanda (10x fewer tokens than screenshots). Use snapshot -> @eN refs -> click/fill."""
        res = await bridge.call(
            "browser",
            subop=op,
            url=url,
            ref=ref,
            text=text,
            key=key,
            script=script,
            tab_id=tab_id,
            cdp_url=cdp_url,
            browser=browser,
            port=port,
            headless=headless,
            offscreen=offscreen,
        )
        if op == "screenshot" and isinstance(res, dict) and res.get("jpeg"):
            jpeg = res.pop("jpeg")
            return [
                TextContent(type="text", text=_tool_json({"ok": True})),
                ImageContent(type="image", data=jpeg, mimeType="image/jpeg"),
            ]
        return res

    @m.tool()
    async def freefall_decide(questions: list[Decision]) -> list[dict]:
        """Ask predicate, choice (options) or score (levels) questions about the screen without acting."""
        return await bridge.call(
            "decide", questions=[q.model_dump() for q in questions]
        )

    @m.tool()
    async def freefall_stop() -> dict:
        """Cancel the current task and pending commands. A fresh frame is required to resume."""
        return await bridge.call("stop")

    @m.tool()
    async def freefall_set_mode(mode: Mode) -> dict:
        """Select a supported input mode while idle. Only the app can grant drive consent."""
        return await bridge.call("set_mode", mode=mode)

    return m


def run(http=None, *, headless: bool = False, headless_mode: str | None = None):
    manager: HeadlessManager | None = None
    if headless or is_headless_env():
        manager = HeadlessManager(
            port=int(os.getenv("FREEFALL_PORT", "8765")),
            mode=resolve_headless_mode(headless_mode),
        )
        atexit.register(manager.close)

    if not http:
        if manager is not None:
            asyncio.run(manager.ensure_ready())
        try:
            return build().run()
        finally:
            if manager is not None:
                manager.close()

    host, port = http.rsplit(":", 1)
    if host != "127.0.0.1":
        raise ValueError("MCP HTTP requires 127.0.0.1")

    async def serve_http():
        # A shared local brain must survive individual stateless HTTP requests.
        bridge = Bridge()
        try:
            if manager is not None:
                await manager.ensure_ready()
            await build(bridge, host, int(port), http=True).run_streamable_http_async()
        finally:
            await bridge.close()
            if manager is not None:
                await manager.aclose()

    try:
        asyncio.run(serve_http())
    finally:
        if manager is not None:
            manager.close()
