"""Owned HTTP transport has no helper executors and bounds/cancels each SSE job."""
import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from services.encoder_http import EncoderHTTPClient

BASE = "https://fixture-encoder.hf.space"
CONFIG = {"api_prefix": "/gradio_api", "protocol": "sse_v3", "dependencies": [
    {"id": 0, "api_name": "encode", "inputs": [1], "outputs": [3]},
    {"id": 1, "api_name": "encode_pinned", "inputs": [1, 2], "outputs": [3]},
    {"id": 2, "api_name": "metadata", "inputs": [], "outputs": [4]},
    {"id": 3, "api_name": "runtime", "inputs": [], "outputs": [5]},
]}
EVENT = "a" * 32


class Bytes(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks, self.closed = chunks, False
    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
    async def aclose(self):
        self.closed = True


@pytest.fixture
def running_loop():
    loop = asyncio.new_event_loop()
    started = threading.Event()
    def run():
        loop.call_soon(started.set)
        loop.run_forever()
    thread = threading.Thread(target=run, name="test-application-loop")
    thread.start()
    assert started.wait(20)
    try:
        yield loop
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(20)
        assert not thread.is_alive()
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()


def make_client(loop, *, chunks=None, failure=None):
    calls, streams, transports = [], [], []
    class Transport(httpx.MockTransport):
        closed = False
        async def aclose(self):
            self.closed = True
            await super().aclose()
    async def respond(request):
        calls.append(request)
        assert request.headers["authorization"] == "Bearer fixture-secret"
        if request.url.path == "/config":
            return httpx.Response(200, json=CONFIG)
        if request.url.path == "/gradio_api/cancel":
            return httpx.Response(200, json={"success": True})
        if request.method == "POST":
            if failure == "redirect":
                return httpx.Response(307, headers={"location": "https://attacker.invalid/"})
            return httpx.Response(200, json={"event_id": EVENT})
        stream = Bytes(chunks or [b'event: complete\ndata: [{"ok":true}]\n\n'])
        streams.append(stream)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)
    def factory():
        value = Transport(respond)
        transports.append(value)
        return value
    return EncoderHTTPClient(BASE, loop=loop, token="fixture-secret", transport_factory=factory), calls, streams, transports


def test_complete_closes_stream_transport_and_never_creates_internal_executors(caplog,running_loop):
    client, calls, streams, transports = make_client(running_loop,chunks=[
        b": comment\r\nevent: heartbeat\r\ndata: null\r\n\r\n",
        'event: complete\r\ndata: [{"text":"Việt Nam"}]\r\n\r\n'.encode()[:40],
        'event: complete\r\ndata: [{"text":"Việt Nam"}]\r\n\r\n'.encode()[40:],
    ])
    caplog.set_level("INFO", logger="httpx")
    job = client.submit(api_name="/metadata")
    assert not calls  # submit does not spawn a future, thread or HTTP request.
    assert job.result(timeout=15) == {"text": "Việt Nam"}
    assert streams[0].closed and transports[0].closed
    assert len(calls) == 3 and all(call.url.host == "fixture-encoder.hf.space" for call in calls)
    assert not any("fixture-secret" in record.getMessage() for record in caplog.records)
    assert not any(isinstance(value, ThreadPoolExecutor) for value in vars(client).values())
    client.close()
    client.close()
    with pytest.raises(RuntimeError):
        client.submit(api_name="/metadata")


def test_parameter_order_and_independent_sessions(running_loop):
    client, calls, _, transports = make_client(running_loop)
    try:
        for text in ("first", "second"):
            assert client.submit(api_name="/encode_pinned", kind="query", text=text).result(timeout=15)
        posts = [json.loads(req.content) for req in calls if req.method == "POST"]
        assert [post["data"] for post in posts] == [["first", "query"], ["second", "query"]]
        assert posts[0]["session_hash"] != posts[1]["session_hash"]
        assert sum(req.url.path == "/config" for req in calls) == 1
        assert all(t.closed for t in transports)
    finally:
        client.close()


@pytest.mark.parametrize("chunks", [
    [b'event: error\ndata: ["private upstream detail"]\n\n'],
    [b'event: complete\ndata: {"not":"one-output-list"}\n\n'],
    [b'event: complete\ndata: [1,2]\n\n'],
    [b'event: complete\ndata: [NaN]\n\n'],
    [b'event: complete\ndata: [1e10000]\n\n'],
    [b'event: complete\ndata: [1]'],  # incomplete frame
    [b'event: invented\ndata: null\n\n'],
    [b'event: complete\ndata: ["\xff"]\n\n'],
    [b'x' * 262145],
    [b'event: heartbeat\ndata: null\n\n' * 65],
])
def test_bad_or_unfinished_sse_is_redacted_and_cancelled(chunks,running_loop):
    client, calls, streams, transports = make_client(running_loop,chunks=chunks)
    try:
        with pytest.raises(ValueError) as exc:
            client.submit(api_name="/metadata").result(timeout=15)
        assert "private upstream" not in str(exc.value)
        assert streams[0].closed and transports[0].closed
        cancels = [req for req in calls if req.url.path == "/gradio_api/cancel"]
        assert len(cancels) == 1
        cancel = json.loads(cancels[0].content)
        assert cancel["event_id"] == EVENT and cancel["fn_index"] == 2
        assert cancel["session_hash"] == json.loads(calls[1].content)["session_hash"]
    finally:
        client.close()


def test_redirect_is_not_followed_and_never_receives_credential(running_loop):
    client, calls, _, transports = make_client(running_loop,failure="redirect")
    with pytest.raises(ValueError):
        client.submit(api_name="/metadata").result(timeout=15)
    assert all(req.url.host == "fixture-encoder.hf.space" for req in calls)
    assert transports[0].closed
    client.close()


@pytest.mark.parametrize("url", [
    "http://fixture-encoder.hf.space", "https://attacker.invalid",
    "https://fixture-encoder.hf.space/path", "https://user:pw@fixture-encoder.hf.space",
    "https://fixture-encoder.hf.space?key=secret", "https://fixture-encoder.hf.space:444",
])
def test_untrusted_endpoint_is_rejected_before_any_io(url,running_loop):
    with pytest.raises(ValueError):
        EncoderHTTPClient(url, loop=running_loop, token="fixture-secret")


def test_timeout_cancels_blocked_read_and_closes_every_resource_without_helper_threads(monkeypatch,running_loop):
    from services import encoder_http
    entered, closed = threading.Event(), threading.Event()
    controls, calls = [], []
    class Proxy:
        def __getattr__(self, name):
            return getattr(asyncio, name)
        def timeout(self, seconds):
            if 0 < seconds <= 15:
                context = asyncio.timeout(None)
                controls.append((asyncio.get_running_loop(), context))
                return context
            return asyncio.timeout(seconds)
    monkeypatch.setattr(encoder_http, "asyncio", Proxy())
    class Blocked(httpx.AsyncByteStream):
        async def __aiter__(self):
            entered.set()
            await asyncio.Event().wait()
            yield b""
        async def aclose(self):
            closed.set()
    async def respond(request):
        calls.append(request)
        if request.url.path == "/config":
            return httpx.Response(200, json=CONFIG)
        if request.url.path.endswith("/cancel"):
            return httpx.Response(200, json={})
        if request.method == "POST":
            return httpx.Response(200, json={"event_id": EVENT})
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Blocked())
    client = EncoderHTTPClient(BASE, loop=running_loop, token="fixture-secret",
                               transport_factory=lambda: httpx.MockTransport(respond))
    with ThreadPoolExecutor(max_workers=1) as workers:
        future = workers.submit(client.submit(api_name="/metadata").result, timeout=15)
        assert entered.wait(20)
        loop, deadline = controls[0]
        loop.call_soon_threadsafe(deadline.reschedule, loop.time())
        with pytest.raises(TimeoutError):
            future.result(timeout=20)
    assert closed.is_set() and calls[-1].url.path == "/gradio_api/cancel"
    client.close()


def test_close_cancels_active_owned_job_and_drains_its_async_stream(running_loop):
    entered, closed = threading.Event(), threading.Event()
    class Blocked(httpx.AsyncByteStream):
        async def __aiter__(self):
            entered.set()
            await asyncio.Event().wait()
            yield b""
        async def aclose(self):
            closed.set()
    async def respond(request):
        if request.url.path == "/config":
            return httpx.Response(200, json=CONFIG)
        if request.url.path.endswith("/cancel"):
            return httpx.Response(200, json={})
        if request.method == "POST":
            return httpx.Response(200, json={"event_id": EVENT})
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Blocked())
    client = EncoderHTTPClient(BASE, loop=running_loop, token="fixture-secret",
                               transport_factory=lambda: httpx.MockTransport(respond))
    with ThreadPoolExecutor(max_workers=1) as workers:
        future = workers.submit(client.submit(api_name="/metadata").result, timeout=15)
        assert entered.wait(20)
        client.close()
        with pytest.raises(InterruptedError):
            future.result(timeout=20)
    assert closed.is_set()
