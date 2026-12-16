"""CPU-only tests for the keep-alive socket behind ``deixis_runner.http_json``.

The child is a stdlib ``http.server`` on an ephemeral loopback port, exactly like
the doubles in ``test_deixis_runner.py``; nothing here starts ``llama-server`` or
touches CUDA. Run with ``CUDA_VISIBLE_DEVICES=-1``.

The point of these tests is the transport contract that replaced the per-call
``urllib.request.urlopen``: one socket per (host, port), one reconnect on a
socket the child already dropped, and the same exception mapping as before.
"""

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from dexter_server.deixis_runner import (
    DeixisServerError,
    DeixisTimeoutError,
    close_http_connection,
    close_http_connections,
    http_json,
)

HOST = "127.0.0.1"
ANSWER = '{"x": 713, "y": 89}'


class QuietServer(ThreadingHTTPServer):
    """A server whose clients may hang up early, which is normal here."""

    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        pass


class StubChild:
    """The HTTP face of ``llama-server``, with a scripted connection regime.

    ``behaviour`` is consumed one entry per request: ``ok`` answers 200, ``drop``
    hangs up without a response, ``silent_close`` answers and then closes the
    socket without telling the client, ``status 503`` answers an error status.
    ``raw`` answers that exact body instead, whatever the path is.
    """

    def __init__(
        self,
        behaviour: list[str] | None = None,
        *,
        delay_s: float = 0.0,
        raw: bytes | None = None,
    ) -> None:
        self.behaviour = list(behaviour or [])
        self.delay_s = delay_s
        self.raw = raw
        self.ports: list[int] = []
        self.requests = 0
        child = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:  # noqa: N802 - http.server names these
                self.serve()

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                self.serve()

            def serve(self) -> None:
                child.ports.append(self.client_address[1])
                child.requests += 1
                step = child.behaviour.pop(0) if child.behaviour else "ok"
                if child.delay_s:
                    time.sleep(child.delay_s)
                if step == "drop":
                    self.close_connection = True
                    return
                payload = child.raw
                status = 503 if step == "status 503" else 200
                if payload is None:
                    payload = json.dumps(self.answer()).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                if step == "silent_close":
                    # No ``Connection: close`` header: the client keeps a socket
                    # the child already gave up on, which is the dead-socket case.
                    self.close_connection = True

            def answer(self) -> dict:
                if self.path == "/health":
                    return {"status": "ok"}
                return {
                    "choices": [{"message": {"role": "assistant", "content": ANSWER}}],
                    "timings": {"prompt_ms": 12.5, "predicted_ms": 7.5},
                    "usage": {"completion_tokens": 8},
                }

            def log_message(self, *args) -> None:
                pass

        self.server = QuietServer((HOST, 0), Handler)
        self.port = int(self.server.server_address[1])
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://{HOST}:{self.port}/health"

    @property
    def chat_url(self) -> str:
        return f"http://{HOST}:{self.port}/v1/chat/completions"

    @property
    def sockets(self) -> int:
        return len(set(self.ports))

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5.0)


@pytest.fixture
def child():
    opened: list[StubChild] = []

    def build(
        behaviour: list[str] | None = None,
        *,
        delay_s: float = 0.0,
        raw: bytes | None = None,
    ) -> StubChild:
        stub = StubChild(behaviour, delay_s=delay_s, raw=raw)
        opened.append(stub)
        return stub

    yield build
    close_http_connections()
    for stub in opened:
        stub.stop()


def test_repeated_calls_reuse_one_socket(child):
    stub = child()
    answers = [http_json(stub.url) for _ in range(8)]
    assert answers == [{"status": "ok"}] * 8
    assert stub.requests == 8
    assert stub.sockets == 1


def test_the_health_socket_carries_the_completion_too(child):
    stub = child()
    http_json(stub.url)
    reply = http_json(
        stub.chat_url,
        {"model": "deixis-0.8b", "messages": [{"role": "user", "content": []}]},
        15.0,
    )
    assert reply["choices"][0]["message"]["content"] == ANSWER
    assert stub.sockets == 1


def test_a_socket_the_child_silently_dropped_costs_one_reconnect(child):
    stub = child(["silent_close", "ok", "ok"])
    assert http_json(stub.url) == {"status": "ok"}
    assert stub.sockets == 1
    # The child closed the socket without saying so; the next call reconnects.
    assert http_json(stub.url) == {"status": "ok"}
    assert http_json(stub.url) == {"status": "ok"}
    assert stub.sockets == 2


def test_a_socket_that_dies_before_answering_is_retried_once(child):
    stub = child(["ok", "drop", "ok"])
    assert http_json(stub.url) == {"status": "ok"}
    assert http_json(stub.url) == {"status": "ok"}
    assert stub.sockets == 2
    assert stub.requests == 3


def test_close_http_connection_forces_a_fresh_socket(child):
    stub = child()
    http_json(stub.url)
    assert stub.sockets == 1
    close_http_connection(HOST, stub.port)
    assert http_json(stub.url) == {"status": "ok"}
    assert stub.sockets == 2


def test_an_error_status_stays_a_server_error(child):
    stub = child(["status 503"])
    with pytest.raises(DeixisServerError) as caught:
        http_json(stub.url)
    assert str(caught.value) == f"{stub.url} answered 503"


def test_a_timeout_stays_a_timeout_after_a_reused_socket(child):
    stub = child(delay_s=0.4)
    with pytest.raises(DeixisTimeoutError) as caught:
        http_json(stub.url, timeout_s=0.2)
    assert "did not answer within 0.2s" in str(caught.value)
    # A socket whose read timed out is dropped, not reused for the next body.
    stub.delay_s = 0.0
    assert http_json(stub.url) == {"status": "ok"}


def test_a_child_that_hangs_up_on_connect_is_a_server_error():
    """A listener that closes every connection is the "not answering" case."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind((HOST, 0))
    listener.listen(8)
    port = int(listener.getsockname()[1])
    stop = threading.Event()

    def hang_up() -> None:
        listener.settimeout(0.05)
        while not stop.is_set():
            try:
                client, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            client.close()

    thread = threading.Thread(target=hang_up, daemon=True)
    thread.start()
    try:
        with pytest.raises(DeixisServerError) as caught:
            http_json(f"http://{HOST}:{port}/health", timeout_s=2.0)
        assert "is not answering" in str(caught.value)
    finally:
        stop.set()
        listener.close()
        thread.join(5.0)


def test_a_body_that_is_not_json_stays_a_server_error(child):
    stub = child(raw=b"not json")
    with pytest.raises(DeixisServerError) as caught:
        http_json(stub.url)
    assert "not JSON" in str(caught.value)


def test_a_json_scalar_stays_a_server_error(child):
    stub = child(raw=b"[]")
    with pytest.raises(DeixisServerError) as caught:
        http_json(stub.url)
    assert "answered with list" in str(caught.value)
