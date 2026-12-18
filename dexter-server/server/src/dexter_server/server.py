import asyncio
import base64
import binascii
import hmac
import logging
import os
import signal
import sys
from collections.abc import Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import click
from aiohttp import web
from websockets.asyncio.server import ServerConnection
from websockets.asyncio.server import serve as listen
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request
from websockets.protocol import State

from dexter_model.quantize import QUANTIZE_MODES
from dexter_server.config import (
    AUTO_GROUND_MODEL,
    BUSY,
    CAPTURE_SIZES,
    CLOSE_TIMEOUT_S,
    DEFAULT_GROUND_MODEL,
    DEFAULT_GROUND_QUANTIZE,
    DEFAULT_LANES,
    DEIXIS_ALIASES,
    DEIXIS_MODEL,
    DEXTER_LANE,
    DEXTER_MODEL,
    GROUND_LANE,
    GROUND_MODELS,
    GROUND_QUANTIZE_MODES,
    GROUND_ROUTE,
    GUI_OWL_ALIASES,
    HEALTH_ROUTE,
    HOLO_MODEL,
    HTTP_HOST,
    HTTP_PORT,
    KEY_VARIABLE,
    LANES,
    LOG_FORMAT,
    MAX_HTTP_BODY_BYTES,
    MAX_MESSAGE_BYTES,
    MLX_DEVICE,
    NOT_FOUND,
    PING_S,
    REFUSED,
    RETRY_AFTER_S,
    SESSION_OVER,
    VRAM_CAP_VARIABLE,
    WEBSOCKET_ROUTE,
    WRONG_KEY,
)
from dexter_server.gpu_slot import (
    AUTO_QUANTIZE,
    ResidentSlot,
    SlotBusyError,
    VramBudget,
    VramBudgetError,
    VramMemory,
    apply_vram_cap,
    device_total_mb,
    resolve_quantize,
    validate_lane_budget,
)
from dexter_server.runner import ModelDirError, ModelRunner, Runner, download_model_dir
from dexter_server.session import Connection, build_thin_config

log = logging.getLogger(__name__)
process_log = logging.getLogger("dexter_server")
GROUND_MODULE = "dexter_server.ground_runner"
DEIXIS_MODULE = "dexter_server.deixis_runner"
SLOT = web.AppKey("slot", ResidentSlot)
GROUND = web.AppKey("ground", object)
SESSION_KEY = web.AppKey("key", object)
EXECUTOR = web.AppKey("executor", object)
GROUND_MODEL = web.AppKey("ground_model", str)
GROUND_REQUEST = web.AppKey("ground_request", object)


def quantize_choices() -> list[str]:
    return list(dict.fromkeys((*QUANTIZE_MODES, "nvfp4")))


def is_websocket_route(request: Request) -> bool:
    parts = urlsplit(request.path)
    return parts.path == WEBSOCKET_ROUTE and not parts.query


def read_bearer(request: Request) -> str | None:
    headers = request.headers.get_all("Authorization")
    if len(headers) != 1:
        return None
    scheme, _, token = headers[0].partition(" ")
    return token if scheme == "Bearer" and token else None


def key_matches(offered: str | None, key: str) -> bool:
    return offered is not None and hmac.compare_digest(offered.encode(), key.encode())


class SessionServer:
    def __init__(
        self,
        runner: Runner | None,
        key: str | None,
        idle_unload_s: float = 0.0,
        slot: ResidentSlot | None = None,
    ):
        if key == "":
            raise ValueError("the key must be None or a non-empty string")
        if idle_unload_s < 0.0:
            raise ValueError("idle_unload_s must be >= 0")
        self.runner = runner
        self.key = key
        self.idle_unload_s = idle_unload_s
        self.slot = slot
        self.thin_config = (
            None if runner is None else build_thin_config(runner.checkpoint)
        )
        self.checked_sizes: set[tuple[int, int]] = set()
        self.occupant: ServerConnection | None = None
        self.clients: set[ServerConnection] = set()
        self.stopped: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    def stop(self) -> None:
        if not self.stopped.done():
            self.stopped.set_result(None)

    async def run(self, host: str, port: int, on_open: Callable[[], None]) -> None:
        idle_task = (
            asyncio.create_task(self._sleep_when_idle())
            if self.idle_unload_s > 0.0
            else None
        )
        try:
            async with listen(
                self.take_client,
                host,
                port,
                compression=None,
                max_size=MAX_MESSAGE_BYTES,
                ping_interval=PING_S,
                ping_timeout=PING_S,
                close_timeout=CLOSE_TIMEOUT_S,
            ):
                on_open()
                await self.stopped
                await asyncio.gather(
                    *(
                        ws.close(SESSION_OVER, "the server is stopping")
                        for ws in list(self.clients)
                    )
                )
        finally:
            if idle_task is not None:
                idle_task.cancel()
                with suppress(asyncio.CancelledError):
                    await idle_task

    async def _sleep_when_idle(self) -> None:
        interval_s = min(max(self.idle_unload_s / 4.0, 0.25), 5.0)
        while True:
            await asyncio.sleep(interval_s)
            try:
                await self.sleep_when_idle_once(self.idle_unload_s)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("the idle auto-sleep check failed")

    async def sleep_when_idle_once(self, idle_unload_s: float) -> list[str]:
        """Unloads the idle model, through the slot when there is one."""
        if self.slot is None:
            if self.runner is None:
                return []
            slept = await self.runner.sleep_if_idle(idle_unload_s)
            return [self.runner.lane] if slept else []
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.slot.sleep_idle, idle_unload_s)

    async def take_client(self, ws: ServerConnection) -> None:
        refusal = self.refusal_for(ws)
        if refusal is not None:
            await ws.close(*refusal)
            return
        self.occupant = ws
        self.clients.add(ws)
        try:
            await self.serve_client(ws)
        finally:
            self.clients.discard(ws)
            if self.occupant is ws:
                self.occupant = None

    async def serve_client(self, ws: ServerConnection) -> None:
        if self.runner is None:
            await ws.close(*dexter_unavailable())
            return
        try:
            first = await ws.recv(decode=False)
        except ConnectionClosed:
            return
        connection = Connection(ws, self.runner, self.thin_config, self.checked_sizes)
        await connection.serve(first)

    def refusal_for(self, ws: ServerConnection) -> tuple[int, str] | None:
        assert ws.request is not None
        if self.key is not None and not (
            is_websocket_route(ws.request)
            and key_matches(read_bearer(ws.request), self.key)
        ):
            return WRONG_KEY, "wrong or missing key"
        if not is_websocket_route(ws.request):
            return NOT_FOUND, f"the server speaks on {WEBSOCKET_ROUTE} only"
        if self.stopped.done():
            return SESSION_OVER, "the server is stopping"
        if self.runner is None:
            return dexter_unavailable()
        if self.occupant is not None and self.occupant.state is State.OPEN:
            return BUSY, "another client is connected to this server"
        return None


def dexter_unavailable() -> tuple[int, str]:
    """The close code and reason for /ws when only the ground lane is served."""
    return (
        REFUSED,
        f"the {DEXTER_LANE} lane is not served here; "
        f"serve with --lanes {DEXTER_LANE},{GROUND_LANE} to enable {WEBSOCKET_ROUTE}",
    )


def read_key() -> str | None:
    key = os.environ.get(KEY_VARIABLE)
    if key == "":
        raise click.ClickException(
            f"{KEY_VARIABLE} is empty. Unset it to serve without a key."
        )
    return key


def stop_on_signals(loop: asyncio.AbstractEventLoop, stop: Callable[[], None]) -> None:
    for stop_signal in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(stop_signal, stop)
        except NotImplementedError:
            # The event loops of Windows have no add_signal_handler. A plain handler
            # runs in the main thread between bytecodes, so it hands the stop over.
            signal.signal(stop_signal, lambda *_: loop.call_soon_threadsafe(stop))


class GroundUnavailableError(RuntimeError):
    """The ground lane was asked for, but its module is not installed."""


def is_deixis_model(model: str) -> bool:
    """Whether the ground lane runs Deixis in a supervised llama-server child."""
    return str(model).strip().lower() in DEIXIS_ALIASES


def is_llama_ground_model(model: str) -> bool:
    """Whether the ground lane runs a GGUF model in a supervised llama-server child."""
    return str(model).strip().lower() in (*DEIXIS_ALIASES, *GUI_OWL_ALIASES)


def resolve_ground_model(requested: str) -> str:
    """Resolve ``auto`` to Deixis-0.8B when its binary and GGUFs exist, else Holo."""
    normalized = str(requested or DEFAULT_GROUND_MODEL).strip().lower()
    if normalized != AUTO_GROUND_MODEL:
        return normalized
    try:
        from dexter_server.deixis_runner import deixis_assets_available  # noqa: PLC0415

        available, reason = deixis_assets_available()
    except Exception as error:  # noqa: BLE001
        available, reason = False, str(error)
    if available:
        return DEIXIS_MODEL
    process_log.info(
        "ground model auto: %s unavailable (%s); falling back to %s",
        DEIXIS_MODEL,
        reason,
        HOLO_MODEL,
    )
    return HOLO_MODEL


def load_deixis_runner(
    model: str, device: str, quantize: str, use_cuda_graphs: bool
) -> object:
    """Starts the llama-server child of the Deixis grounder, files and all."""
    try:
        from dexter_server.deixis_runner import (  # noqa: PLC0415
            DeixisRunner,
            DeixisUnavailableError,
        )
    except ImportError as error:
        raise GroundUnavailableError(
            f"the {GROUND_LANE} lane needs {DEIXIS_MODULE}, which is not installed; "
            f"serve with --lanes {DEXTER_LANE} to leave it out"
        ) from error
    try:
        return DeixisRunner.load(model, device, quantize, use_cuda_graphs)
    except DeixisUnavailableError as error:
        raise GroundUnavailableError(str(error)) from error


def close_ground_runner(ground: object | None) -> None:
    """Stops what the ground lane holds, so no child outlives the server."""
    if ground is None:
        return
    # close() is the supervised llama-server lane, sleep() the PyTorch grounder:
    # both free the lane, and the first one the runner answers is enough.
    for name in ("close", "sleep"):
        stop = getattr(ground, name, None)
        if not callable(stop):
            continue
        try:
            stop()
        except Exception:  # noqa: BLE001 - a stuck lane must not block shutdown
            log.exception("the %s lane did not stop cleanly", GROUND_LANE)
        return


def load_ground_runner(
    model: str, device: str, quantize: str, use_cuda_graphs: bool
) -> object:
    """Loads the grounder lazily, so a dexter-only server needs no grounder."""
    if is_llama_ground_model(model):
        return load_deixis_runner(model, device, quantize, use_cuda_graphs)
    try:
        from dexter_server.ground_runner import GroundRunner  # noqa: PLC0415
    except ImportError as error:
        raise GroundUnavailableError(
            f"the {GROUND_LANE} lane needs {GROUND_MODULE}, which is not installed; "
            f"serve with --lanes {DEXTER_LANE} to leave it out"
        ) from error
    loader = getattr(GroundRunner, "load", None)
    if not callable(loader):
        raise GroundUnavailableError(f"{GROUND_MODULE} has no GroundRunner.load")
    return loader(model, device, quantize, use_cuda_graphs)


def parse_lanes(text: str) -> tuple[str, ...]:
    lanes = tuple(
        dict.fromkeys(part.strip() for part in text.split(",") if part.strip())
    )
    if not lanes:
        raise click.BadParameter(f"say which lanes to serve, one of {', '.join(LANES)}")
    unknown = [lane for lane in lanes if lane not in LANES]
    if unknown:
        raise click.BadParameter(
            f"unknown lane {', '.join(unknown)}; choose from {', '.join(LANES)}"
        )
    return lanes


def resolve_cuda_graphs(device: str, requested: bool | None) -> bool:
    """Graphs default to on for CUDA, because eager serving costs 860 ms a step."""
    if requested is not None:
        return requested
    if device.strip().lower() == "auto":
        import torch  # noqa: PLC0415

        return bool(torch.cuda.is_available())
    return device.strip().lower().startswith("cuda")


def resolve_vram_budget(
    device: str, requested_cap_mb: int | None, accept_vram_risk: bool
) -> VramBudget:
    return VramBudget.resolve(
        device_total_mb(device),
        requested_cap_mb,
        accept_vram_risk=accept_vram_risk,
    )


def ground_payload(result: Any) -> dict[str, Any]:
    norm = getattr(result, "norm", None)
    return {
        "found": bool(result.found),
        "x": result.x,
        "y": result.y,
        "norm": None if norm is None else list(norm),
        "confidence": float(result.confidence),
        "model": str(result.model),
        "timings": {name: float(value) for name, value in result.timings.items()},
        "tokens": int(getattr(result, "tokens", 0)),
        "reason": getattr(result, "reason", None),
    }


def read_http_bearer(request: web.Request) -> str | None:
    headers = request.headers.getall("Authorization", [])
    if len(headers) != 1:
        return None
    scheme, _, token = headers[0].partition(" ")
    return token if scheme == "Bearer" and token else None


def http_authorized(request: web.Request, key: str | None) -> bool:
    return key is None or key_matches(read_http_bearer(request), key)


def busy_response(reason: str) -> web.Response:
    return web.json_response(
        {"reason": reason}, status=503, headers={"Retry-After": str(RETRY_AFTER_S)}
    )


def bad_request(reason: str) -> web.Response:
    return web.json_response({"reason": reason}, status=400)


async def serve_health(request: web.Request) -> web.Response:
    if not http_authorized(request, request.app[SESSION_KEY]):
        return web.json_response({"reason": "wrong or missing key"}, status=401)
    return web.json_response(request.app[SLOT].health())


async def serve_ground(request: web.Request) -> web.Response:
    app = request.app
    if not http_authorized(request, app[SESSION_KEY]):
        return web.json_response({"reason": "wrong or missing key"}, status=401)
    ground = app[GROUND]
    if ground is None:
        return web.json_response(
            {"reason": f"the {GROUND_LANE} lane is not served here"}, status=501
        )
    try:
        body = await request.json()
    except ValueError:
        return bad_request("the body is not JSON")
    if not isinstance(body, dict):
        return bad_request("the body is not a JSON object")
    instruction = body.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        return bad_request("instruction must be a non-empty string")
    image = body.get("image_jpeg_b64")
    if not isinstance(image, str) or not image:
        return bad_request("image_jpeg_b64 must be a non-empty base64 string")
    try:
        jpeg = base64.b64decode(image, validate=True)
    except (binascii.Error, ValueError):
        return bad_request("image_jpeg_b64 is not base64")
    model = body.get("model") or app[GROUND_MODEL]
    if not isinstance(model, str):
        return bad_request("model must be a string")
    try:
        min_confidence = float(body.get("min_confidence", 0.0))
    except (TypeError, ValueError):
        return bad_request("min_confidence must be a number")
    request_cls = app[GROUND_REQUEST]
    prepared = request_cls(
        instruction=instruction,
        image_jpeg=jpeg,
        model=model,
        min_confidence=min_confidence,
    )
    try:
        lease, result = await app[SLOT].run_in_executor(
            GROUND_LANE, app[EXECUTOR], ground.run, prepared
        )
    except SlotBusyError as error:
        log.info("ground request refused: %s", error)
        return busy_response(str(error))
    except VramBudgetError as error:
        log.warning("ground request refused: %s", error)
        return busy_response(error.reason)
    log.info(
        "ground: found=%s tokens=%s after %s",
        bool(result.found),
        getattr(result, "tokens", 0),
        "sleep " + ", ".join(lease.slept) if lease.slept else "no swap",
    )
    return web.json_response(ground_payload(result))


def load_ground_request() -> Callable[..., object]:
    try:
        from dexter_server.ground_runner import GroundRequest  # noqa: PLC0415
    except ImportError as error:
        raise GroundUnavailableError(
            f"the {GROUND_LANE} lane needs {GROUND_MODULE}, which is not installed"
        ) from error
    return GroundRequest


def build_http_app(
    *,
    slot: ResidentSlot,
    ground: object | None,
    key: str | None,
    executor: object,
    ground_model: str,
    ground_request: Callable[..., object] | None = None,
) -> web.Application:
    """The loopback HTTP front of the server: /v1/ground and /v1/health."""
    app = web.Application(client_max_size=MAX_HTTP_BODY_BYTES)
    app[SLOT] = slot
    app[GROUND] = ground
    app[SESSION_KEY] = key
    app[EXECUTOR] = executor
    app[GROUND_MODEL] = ground_model
    app[GROUND_REQUEST] = (
        None
        if ground is None
        else (ground_request if ground_request is not None else load_ground_request())
    )
    app.router.add_get(HEALTH_ROUTE, serve_health)
    app.router.add_post(GROUND_ROUTE, serve_ground)
    return app


@asynccontextmanager
async def http_front(app: web.Application | None, host: str, port: int):
    """Runs the aiohttp site inside the loop that already serves /ws."""
    if app is None or port <= 0:
        yield None
        return
    front = web.AppRunner(app)
    await front.setup()
    try:
        site = web.TCPSite(front, host, port)
        await site.start()
        yield site
    finally:
        await front.cleanup()


async def serve_until_stopped(
    runner: Runner | None,
    key: str | None,
    host: str,
    port: int,
    idle_unload_s: float = 0.0,
    slot: ResidentSlot | None = None,
    http_app: web.Application | None = None,
    http_port: int = 0,
    ground: object | None = None,
) -> None:
    server = SessionServer(runner, key, idle_unload_s=idle_unload_s, slot=slot)
    stop_on_signals(asyncio.get_running_loop(), server.stop)
    keyed = "with a key" if key else "without a key"
    try:
        async with http_front(http_app, HTTP_HOST, http_port):
            await server.run(
                host,
                port,
                lambda: process_log.info(
                    "serving on ws://%s:%d%s, %s%s",
                    host,
                    port,
                    WEBSOCKET_ROUTE,
                    keyed,
                    f", http on http://{HTTP_HOST}:{http_port}"
                    if http_port > 0 and http_app is not None
                    else "",
                ),
            )
    finally:
        # The Deixis lane owns a llama-server child process: stopping the
        # server has to stop it too, or the GPU stays busy after the exit.
        close_ground_runner(ground)


def load_runner(
    model_dir: Path,
    device: str,
    *,
    dtype: str = "auto",
    compile_model: bool = False,
    quantize: str | None = None,
    use_cuda_graphs: bool = False,
) -> Runner:
    if device != MLX_DEVICE:
        return ModelRunner.load(
            model_dir,
            device,
            CAPTURE_SIZES,
            dtype=dtype,
            compile_model=compile_model,
            quantize=None if quantize in (None, "none") else quantize,
            use_cuda_graphs=use_cuda_graphs,
        )
    import mlx.core as mx  # noqa: PLC0415

    from dexter_server.mlx_runner import MlxRunner  # noqa: PLC0415

    return MlxRunner.load(model_dir, mx.bfloat16, CAPTURE_SIZES)


@click.group()
def main() -> None:
    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr, format=LOG_FORMAT, force=True
    )
    logging.getLogger("websockets").setLevel(logging.WARNING)


@main.command()
@click.option("--host", required=True)
@click.option("--port", required=True, type=click.IntRange(1, 65535))
@click.option(
    "--device",
    required=True,
    help=f"A torch device such as cuda:0, or {MLX_DEVICE} for Apple silicon.",
)
@click.option(
    "--dtype",
    envvar="DEXTER_DTYPE",
    type=click.Choice(["auto", "bf16", "fp16", "fp32"], case_sensitive=False),
    default="auto",
    show_default=True,
    help="Weight/compute precision for PyTorch devices (pointer_head always stays fp32).",
)
@click.option(
    "--compile",
    "compile_model",
    is_flag=True,
    default=False,
    help="Enable torch.compile optimize mode on the prefix encoder.",
)
@click.option(
    "--quantize",
    envvar="DEXTER_QUANTIZE",
    type=click.Choice([AUTO_QUANTIZE, *quantize_choices()], case_sensitive=False),
    default=AUTO_QUANTIZE,
    show_default=True,
    help=(
        "Optional weight quantization (torchao on CUDA or PyTorch fallback; "
        f"excludes pointer_head). {AUTO_QUANTIZE} is fp8_w8a8 on a small card, "
        "else none."
    ),
)
@click.option(
    "--idle-unload-s",
    envvar="DEXTER_IDLE_UNLOAD_S",
    type=click.FloatRange(min=0.0),
    default=0.0,
    show_default=True,
    help="Unload CUDA model weights from VRAM after this many idle seconds (0 disables).",
)
@click.option(
    "--lanes",
    default=DEFAULT_LANES,
    show_default=True,
    help=f"The lanes to serve, comma separated, from {', '.join(LANES)}.",
)
@click.option(
    "--ground-model",
    type=click.Choice(GROUND_MODELS, case_sensitive=False),
    default=DEFAULT_GROUND_MODEL,
    show_default=True,
    help="The grounder checkpoint of the ground lane.",
)
@click.option(
    "--ground-quantize",
    type=click.Choice(GROUND_QUANTIZE_MODES, case_sensitive=False),
    default=DEFAULT_GROUND_QUANTIZE,
    show_default=True,
    help="Weight quantization of the ground lane.",
)
@click.option(
    "--http-port",
    type=click.IntRange(0, 65535),
    default=HTTP_PORT,
    show_default=True,
    help="Loopback HTTP port for /v1/ground and /v1/health (0 disables HTTP).",
)
@click.option(
    "--vram-cap-mb",
    envvar=VRAM_CAP_VARIABLE,
    type=click.IntRange(1, 1000000),
    default=None,
    help="VRAM cap in MB (default: 4096 on a 6 GB card, else 85% of the card).",
)
@click.option(
    "--i-accept-vram-risk",
    is_flag=True,
    default=False,
    help="Allow a --vram-cap-mb above the default on a small GPU.",
)
@click.option(
    "--cuda-graphs/--no-cuda-graphs",
    "use_cuda_graphs",
    default=None,
    help="Capture static-shape CUDA graphs (default: on for CUDA, off on CPU).",
)
def serve(
    host: str,
    port: int,
    device: str,
    dtype: str,
    compile_model: bool,
    quantize: str,
    idle_unload_s: float,
    lanes: str,
    ground_model: str,
    ground_quantize: str,
    http_port: int,
    vram_cap_mb: int | None,
    i_accept_vram_risk: bool,
    use_cuda_graphs: bool | None,
) -> None:
    key = read_key()
    served = parse_lanes(lanes)
    ground_only = DEXTER_LANE not in served
    if ground_only and http_port <= 0:
        raise click.ClickException(
            f"a {GROUND_LANE}-only server has no {WEBSOCKET_ROUTE} endpoint; "
            "set --http-port above 0 to serve the ground lane over HTTP"
        )
    auto_ground = str(ground_model).strip().lower() == AUTO_GROUND_MODEL
    resolved_ground = (
        resolve_ground_model(ground_model) if GROUND_LANE in served else ground_model
    )
    llama_ground_only = ground_only and is_llama_ground_model(resolved_ground)
    if llama_ground_only:
        # The llama-server child owns the CUDA context and no PyTorch runner
        # loads in this process, so nothing here may touch torch.cuda.
        graphs = False
        try:
            budget = VramBudget.resolve(
                None, vram_cap_mb, accept_vram_risk=i_accept_vram_risk
            )
            quantize = resolve_quantize(device, quantize, budget.total_mb)
            validate_lane_budget(
                GROUND_LANE, resolved_ground, ground_quantize, budget.cap_mb
            )
        except VramBudgetError as error:
            raise click.ClickException(str(error)) from error
    else:
        graphs = resolve_cuda_graphs(device, use_cuda_graphs)
        try:
            budget = resolve_vram_budget(device, vram_cap_mb, i_accept_vram_risk)
            quantize = resolve_quantize(device, quantize, budget.total_mb)
            # The cap only binds a measured card. A ground-only server never loads
            # the PyTorch dexter lane, so it needs no budget for it.
            if budget.total_mb is not None:
                if not ground_only:
                    validate_lane_budget(
                        DEXTER_LANE, DEXTER_MODEL, quantize, budget.cap_mb
                    )
                if GROUND_LANE in served:
                    validate_lane_budget(
                        GROUND_LANE, resolved_ground, ground_quantize, budget.cap_mb
                    )
        except VramBudgetError as error:
            raise click.ClickException(str(error)) from error
    ground_model = resolved_ground
    # A ground-only server runs the Deixis llama-server child, so it never
    # initializes PyTorch CUDA in the parent; a PyTorch grounder still needs
    # the cap.
    fraction = (
        None
        if llama_ground_only
        else apply_vram_cap(device, budget.cap_mb, budget.total_mb)
    )
    process_log.info(
        "vram cap: %d MB%s",
        budget.cap_mb,
        "" if fraction is None else f" (memory fraction {fraction:.3f})",
    )
    slot = ResidentSlot(
        cap_mb=budget.cap_mb,
        # A ground-only server serves no dexter lane, so the slot only knows
        # the ground lane. Otherwise /ws always serves dexter.
        lanes=served if ground_only else (DEXTER_LANE, *served),
        device=device,
        # A llama-server child keeps its VRAM outside this process, so the
        # health probe must not initialize PyTorch CUDA to read counters.
        memory=VramMemory(None) if llama_ground_only else None,
    )
    runner: Runner | None = None
    if not ground_only:
        try:
            runner = load_runner(
                download_model_dir(),
                device,
                dtype=dtype,
                compile_model=compile_model,
                quantize=quantize,
                use_cuda_graphs=graphs,
            )
        except ModelDirError as error:
            raise click.ClickException(str(error)) from error
        process_log.info(
            "loaded the model on %s (dtype=%s, quantize=%s, cuda_graphs=%s)",
            device,
            dtype,
            quantize,
            graphs,
        )
        slot.register(DEXTER_LANE, runner, resident=(GROUND_LANE not in served))
        runner.bind_slot(slot, DEXTER_LANE)
    ground = None
    if GROUND_LANE in served:
        # Offload dexter before loading the ground lane so two CUDA models
        # are never resident simultaneously at startup.
        if runner is not None:
            runner.sleep()
        try:
            ground = load_ground_runner(ground_model, device, ground_quantize, graphs)
        except GroundUnavailableError as error:
            if auto_ground and is_deixis_model(ground_model):
                process_log.warning(
                    "%s failed to start (%s); falling back to %s",
                    ground_model,
                    error,
                    HOLO_MODEL,
                )
                try:
                    if llama_ground_only:
                        # The PyTorch fallback now loads in this process: resolve
                        # its card budget and graphs before pinning the cap.
                        budget = resolve_vram_budget(
                            device, vram_cap_mb, i_accept_vram_risk
                        )
                        graphs = resolve_cuda_graphs(device, use_cuda_graphs)
                    if budget.total_mb is not None:
                        validate_lane_budget(
                            GROUND_LANE, HOLO_MODEL, ground_quantize, budget.cap_mb
                        )
                    ground_model = HOLO_MODEL
                    # A ground-only Deixis start skipped the PyTorch cap; the
                    # HOLO fallback runs in-process and must be pinned first.
                    apply_vram_cap(device, budget.cap_mb, budget.total_mb)
                    if llama_ground_only:
                        slot.memory = VramMemory(device)
                        slot.cap_mb = budget.cap_mb
                    ground = load_ground_runner(
                        ground_model, device, ground_quantize, graphs
                    )
                except (GroundUnavailableError, VramBudgetError) as fallback_error:
                    raise click.ClickException(str(fallback_error)) from fallback_error
            else:
                raise click.ClickException(str(error)) from error
        slot.register(GROUND_LANE, ground, resident=True)
        process_log.info(
            "loaded the ground lane %s (quantize=%s, cuda_graphs=%s)",
            ground_model,
            ground_quantize,
            graphs,
        )
    if idle_unload_s > 0.0:
        process_log.info("idle auto-sleep enabled after %.1fs", idle_unload_s)
    http_app = None
    if http_port > 0:
        try:
            http_app = build_http_app(
                slot=slot,
                ground=ground,
                key=key,
                executor=None if runner is None else runner.executor,
                ground_model=ground_model,
            )
        except GroundUnavailableError as error:
            # serve_until_stopped never took ownership; stop the child here.
            close_ground_runner(ground)
            raise click.ClickException(str(error)) from error
        except BaseException:
            close_ground_runner(ground)
            raise
    asyncio.run(
        serve_until_stopped(
            runner,
            key,
            host,
            port,
            idle_unload_s,
            slot=slot,
            http_app=http_app,
            http_port=http_port,
            ground=ground,
        )
    )


@main.command()
@click.option(
    "--device",
    default="auto",
    show_default=True,
    help="Target torch device (auto selects cuda:0 when available, else cpu).",
)
@click.option(
    "--dtype",
    envvar="DEXTER_DTYPE",
    type=click.Choice(["auto", "bf16", "fp16", "fp32"], case_sensitive=False),
    default="auto",
    show_default=True,
)
@click.option("--runs", default=20, show_default=True, type=click.IntRange(1, 1000))
@click.option("--warmup", default=5, show_default=True, type=click.IntRange(0, 100))
@click.option(
    "--synthetic",
    is_flag=True,
    default=False,
    help="Benchmark JPEG pipeline and representative tensor block without model weights.",
)
@click.option(
    "--model-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
)
@click.option("--compile", "compile_model", is_flag=True, default=False)
@click.option(
    "--quantize",
    envvar="DEXTER_QUANTIZE",
    type=click.Choice(quantize_choices(), case_sensitive=False),
    default="none",
    show_default=True,
)
@click.option(
    "--cuda-graphs",
    "use_cuda_graphs",
    is_flag=True,
    default=False,
    help="Capture static-shape CUDA graphs, falling back to eager on unsupported ops.",
)
@click.option("--json", "as_json", is_flag=True, default=False)
def bench(
    device: str,
    dtype: str,
    runs: int,
    warmup: int,
    synthetic: bool,
    model_dir: Path | None,
    compile_model: bool,
    quantize: str,
    use_cuda_graphs: bool,
    as_json: bool,
) -> None:
    from dexter_server.bench import (  # noqa: PLC0415
        format_bench_report,
        run_model_bench,
        run_synthetic_bench,
    )

    if synthetic:
        report = run_synthetic_bench(
            device=device,
            dtype=dtype,
            runs=runs,
            warmup=warmup,
            compile_model=compile_model,
            quantize=quantize,
            use_cuda_graphs=use_cuda_graphs,
        )
    else:
        try:
            report = run_model_bench(
                model_dir=model_dir,
                device=device,
                dtype=dtype,
                runs=runs,
                warmup=warmup,
                compile_model=compile_model,
                quantize=quantize,
                use_cuda_graphs=use_cuda_graphs,
            )
        except ModelDirError as error:
            raise click.ClickException(str(error)) from error
    click.echo(format_bench_report(report, as_json=as_json))


@main.command(
    name="ground-bench",
    context_settings={"ignore_unknown_options": True},
)
@click.argument("arguments", nargs=-1, type=click.UNPROCESSED)
def ground_bench(arguments: tuple[str, ...]) -> None:
    """Runs the ground-lane benchmark that ships with the grounder module."""
    try:
        from dexter_server import ground_bench as module  # noqa: PLC0415
    except ImportError as error:
        raise click.ClickException(
            f"ground-bench needs {GROUND_MODULE}, which is not installed"
        ) from error
    entry = getattr(module, "main", None)
    if not callable(entry):
        raise click.ClickException(f"{GROUND_MODULE} has no main() to delegate to")
    if isinstance(entry, click.Command):
        entry.main(args=list(arguments), standalone_mode=False)
    else:
        entry()


@main.command()
@click.option(
    "--device",
    default="auto",
    show_default=True,
    help="Target torch device (auto selects cuda:0 when available, else cpu).",
)
@click.option(
    "--no-probe",
    is_flag=True,
    default=False,
    help="Skip the quick synthetic latency probe.",
)
@click.option("--json", "as_json", is_flag=True, default=False)
def doctor(device: str, no_probe: bool, as_json: bool) -> None:
    from dexter_server.bench import (  # noqa: PLC0415
        collect_doctor_report,
        format_doctor_report,
    )

    report = collect_doctor_report(device=device, run_probe=not no_probe)
    click.echo(format_doctor_report(report, as_json=as_json))


if __name__ == "__main__":
    main()
