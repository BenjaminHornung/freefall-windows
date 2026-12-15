import asyncio
import hmac
import logging
import os
import signal
import sys
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from urllib.parse import urlsplit

import click
from websockets.asyncio.server import ServerConnection
from websockets.asyncio.server import serve as listen
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request
from websockets.protocol import State

from dexter_model.quantize import QUANTIZE_MODES
from dexter_server.config import (
    BUSY,
    CAPTURE_SIZES,
    CLOSE_TIMEOUT_S,
    KEY_VARIABLE,
    LOG_FORMAT,
    MAX_MESSAGE_BYTES,
    MLX_DEVICE,
    NOT_FOUND,
    PING_S,
    SESSION_OVER,
    WEBSOCKET_ROUTE,
    WRONG_KEY,
)
from dexter_server.runner import ModelDirError, ModelRunner, Runner, download_model_dir
from dexter_server.session import Connection, build_thin_config

log = logging.getLogger(__name__)
process_log = logging.getLogger("dexter_server")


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
        self, runner: Runner, key: str | None, idle_unload_s: float = 0.0
    ):
        if key == "":
            raise ValueError("the key must be None or a non-empty string")
        if idle_unload_s < 0.0:
            raise ValueError("idle_unload_s must be >= 0")
        self.runner = runner
        self.key = key
        self.idle_unload_s = idle_unload_s
        self.thin_config = build_thin_config(runner.checkpoint)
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
                await self.runner.sleep_if_idle(self.idle_unload_s)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("the idle auto-sleep check failed")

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
        if self.occupant is not None and self.occupant.state is State.OPEN:
            return BUSY, "another client is connected to this server"
        return None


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


async def serve_until_stopped(
    runner: Runner,
    key: str | None,
    host: str,
    port: int,
    idle_unload_s: float = 0.0,
) -> None:
    server = SessionServer(runner, key, idle_unload_s=idle_unload_s)
    stop_on_signals(asyncio.get_running_loop(), server.stop)
    keyed = "with a key" if key else "without a key"
    await server.run(
        host,
        port,
        lambda: process_log.info(
            "serving on ws://%s:%d%s, %s", host, port, WEBSOCKET_ROUTE, keyed
        ),
    )


def load_runner(
    model_dir: Path,
    device: str,
    *,
    dtype: str = "auto",
    compile_model: bool = False,
    quantize: str | None = None,
) -> Runner:
    if device != MLX_DEVICE:
        return ModelRunner.load(
            model_dir,
            device,
            CAPTURE_SIZES,
            dtype=dtype,
            compile_model=compile_model,
            quantize=None if quantize in (None, "none") else quantize,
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
    type=click.Choice(quantize_choices(), case_sensitive=False),
    default="none",
    show_default=True,
    help="Optional weight quantization (torchao on CUDA or PyTorch fallback; excludes pointer_head).",
)
@click.option(
    "--idle-unload-s",
    envvar="DEXTER_IDLE_UNLOAD_S",
    type=click.FloatRange(min=0.0),
    default=0.0,
    show_default=True,
    help="Unload CUDA model weights from VRAM after this many idle seconds (0 disables).",
)
def serve(
    host: str,
    port: int,
    device: str,
    dtype: str,
    compile_model: bool,
    quantize: str,
    idle_unload_s: float,
) -> None:
    key = read_key()
    try:
        runner = load_runner(
            download_model_dir(),
            device,
            dtype=dtype,
            compile_model=compile_model,
            quantize=quantize,
        )
    except ModelDirError as error:
        raise click.ClickException(str(error)) from error
    process_log.info(
        "loaded the model on %s (dtype=%s, quantize=%s)", device, dtype, quantize
    )
    if idle_unload_s > 0.0:
        process_log.info("idle auto-sleep enabled after %.1fs", idle_unload_s)
    asyncio.run(serve_until_stopped(runner, key, host, port, idle_unload_s))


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
