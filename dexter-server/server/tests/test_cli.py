import ast
import signal
from pathlib import Path

import pytest
from click.testing import CliRunner

from dexter_server import runner as model_dir
from dexter_server import server as cli
from dexter_server.config import KEY_VARIABLE

SERVE_OPTIONS = {"--host": "h", "--port": "1", "--device": "cpu"}


def serve_arguments(*left_out: str) -> list[str]:
    return [
        "serve",
        *(
            part
            for name, value in SERVE_OPTIONS.items()
            if name not in left_out
            for part in (name, value)
        ),
    ]


@pytest.mark.parametrize("missing", list(SERVE_OPTIONS))
def test_serve_requires_the_host_the_port_and_the_device(missing):
    result = CliRunner().invoke(cli.main, serve_arguments(missing))
    assert result.exit_code == 2
    assert f"Missing option '{missing}'" in result.output


@pytest.mark.parametrize("port", ["0", "65536", "abc"])
def test_serve_refuses_a_bad_port(port):
    result = CliRunner().invoke(
        cli.main, ["serve", "--host", "h", "--port", port, "--device", "cpu"]
    )
    assert result.exit_code == 2


def test_serve_says_what_is_wrong_with_the_downloaded_model_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(model_dir, "snapshot_download", lambda **_: str(tmp_path))
    result = CliRunner().invoke(cli.main, serve_arguments())
    assert result.exit_code == 1
    assert "not a model directory" in result.output


@pytest.mark.parametrize(("value", "expected"), [(None, None), ("k", "k")])
def test_the_key_comes_from_the_environment(monkeypatch, value, expected):
    monkeypatch.delenv(KEY_VARIABLE, raising=False)
    if value is not None:
        monkeypatch.setenv(KEY_VARIABLE, value)
    assert cli.read_key() == expected


def test_an_empty_key_is_refused(monkeypatch):
    monkeypatch.setenv(KEY_VARIABLE, "")
    result = CliRunner().invoke(cli.main, serve_arguments())
    assert result.exit_code == 1
    assert KEY_VARIABLE in result.output




class Loop:
    def __init__(self, *, takes_signals: bool):
        self.takes_signals, self.handlers, self.handed_over = takes_signals, {}, []

    def add_signal_handler(self, number, callback):
        if not self.takes_signals:
            raise NotImplementedError
        self.handlers[number] = callback

    def call_soon_threadsafe(self, callback):
        self.handed_over.append(callback)


def stop():
    raise AssertionError("the loop runs the stop, not the test")


def test_a_loop_that_takes_signal_handlers_gets_the_stop_for_both_signals(monkeypatch):
    monkeypatch.setattr(signal, "signal", lambda *_: pytest.fail("no plain handler is needed"))
    loop = Loop(takes_signals=True)
    cli.stop_on_signals(loop, stop)
    assert loop.handlers == {signal.SIGTERM: stop, signal.SIGINT: stop}


def test_on_a_loop_without_signal_handlers_a_signal_hands_the_stop_to_the_loop(monkeypatch):
    plain = {}
    monkeypatch.setattr(signal, "signal", plain.__setitem__)
    loop = Loop(takes_signals=False)
    cli.stop_on_signals(loop, stop)
    assert set(plain) == {signal.SIGTERM, signal.SIGINT}
    assert loop.handed_over == []
    plain[signal.SIGINT](signal.SIGINT, None)
    assert loop.handed_over == [stop]


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
CLIENT_SIDE = ("dexter_client", "dexter_mcp", "vla_client")


def imported_roots(path: Path) -> set[str]:
    roots = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


@pytest.mark.parametrize("package", ["dexter_server", "dexter_model"])
def test_the_server_never_imports_the_client_side(package):
    files = sorted((SRC_DIR / package).rglob("*.py"))
    assert files
    offenders = {str(path.relative_to(SRC_DIR)): sorted(imported_roots(path) & set(CLIENT_SIDE)) for path in files}
    assert {name: roots for name, roots in offenders.items() if roots} == {}


MLX_SIDE = ("mlx", "dexter_mlx")
MLX_IMPORTERS = {"dexter_server/mlx_runner.py", "dexter_server/server.py"}


@pytest.mark.parametrize("package", ["dexter_server", "dexter_model"])
def test_only_the_mlx_runner_and_its_launcher_import_mlx(package):
    files = sorted((SRC_DIR / package).rglob("*.py"))
    offenders = {
        name: roots
        for path in files
        if (name := path.relative_to(SRC_DIR).as_posix()) not in MLX_IMPORTERS
        and (roots := sorted(imported_roots(path) & set(MLX_SIDE)))
    }
    assert offenders == {}


def test_the_mlx_backbone_never_imports_the_server_or_the_torch_model():
    files = sorted((SRC_DIR / "dexter_mlx").rglob("*.py"))
    assert files
    assert set().union(*(imported_roots(path) for path in files)) & {"dexter_server", "dexter_model"} == set()
