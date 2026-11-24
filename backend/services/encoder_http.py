"""Bounded JSON-only Gradio calls, without SDK executors or background telemetry.

Protocol: https://gradio.app/guides/querying-gradio-apps-with-curl
Each result runs in the caller's synchronous worker and schedules I/O on the
application's running loop. It owns only its HTTP transport; the 15s operation
deadline includes queueing/heartbeats. Failure
allows at most 3s additional best-effort remote cancellation before closing.
"""
import asyncio
import json
import math
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager, suppress
from concurrent.futures import CancelledError

import httpx

_PARAMETERS = {"metadata": (), "runtime": (), "encode": ("text",),
               "encode_pinned": ("text", "kind")}
_LIMIT = 262144


def space_url(value):
    """Only deployment-discovered HF Space origins may receive the Hub token."""
    url = httpx.URL(value)
    if (url.scheme != "https" or not re.fullmatch(r"[a-z0-9-]+\.hf\.space", url.host)
            or url.port not in (None, 443) or url.username or url.password
            or url.path not in ("", "/") or url.query or url.fragment):
        raise ValueError("Invalid encoder Space origin")
    return str(url).rstrip("/")


def _invalid_number(_value):
    raise ValueError("Nonfinite encoder JSON")


def _finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("Nonfinite encoder JSON")
    return parsed


def _json(raw):
    try:
        return json.loads(raw, parse_constant=_invalid_number, parse_float=_finite_float)
    except (ValueError, UnicodeError, RecursionError):
        raise ValueError("Invalid encoder transport JSON") from None


async def _close(resource, deadline):
    # A close that itself stalls must not outlive the operation + 3s grace.
    async with asyncio.timeout_at(min(deadline, asyncio.get_running_loop().time() + 3)):
        await resource.aclose()


@asynccontextmanager
async def _response(transport, method, url, token, body=None, *, deadline):
    headers = {"accept-encoding": "identity"}
    if token:
        headers["authorization"] = f"Bearer {token}"
    if body is not None:
        headers["content-type"] = "application/json"
    request = httpx.Request(method, url, headers=headers,
                           content=None if body is None else json.dumps(body).encode())
    request.extensions["timeout"] = {"connect": 3, "read": 10, "write": 3, "pool": 3}
    response = await transport.handle_async_request(request)
    try:
        # No redirect, content encoding, upload/download files, or SDK logging.
        if response.status_code != 200 or response.headers.get("content-encoding", "identity") != "identity":
            raise ValueError("Encoder HTTP request failed")
        yield response
    finally:
        await _close(response, deadline)


async def _json_response(transport, method, url, token, body=None, *, deadline):
    async with _response(transport, method, url, token, body, deadline=deadline) as response:
        raw = bytearray()
        async for chunk in response.aiter_bytes(chunk_size=65536):
            raw.extend(chunk)
            if len(raw) > _LIMIT:
                raise ValueError("Encoder HTTP response is oversized")
        return _json(raw)


async def _completion(response):
    if response.headers.get("content-type", "").split(";")[0].strip() != "text/event-stream":
        raise ValueError("Encoder did not return an event stream")
    pending, lines, total, frames = b"", [], 0, 0
    async for chunk in response.aiter_raw():
        total += len(chunk)
        if total > _LIMIT:
            raise ValueError("Encoder event stream is oversized")
        pending += chunk
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            line = line.rstrip(b"\r")
            if line:
                lines.append(line)
                continue
            if not lines:
                continue
            frames += 1
            if frames > 64:
                raise ValueError("Too many encoder events")
            event, data = None, []
            for item in lines:
                if item.startswith(b":"):
                    continue
                field, _, value = item.partition(b":")
                value = value.removeprefix(b" ")
                if field == b"event" and event is None:
                    event = value
                elif field == b"data":
                    data.append(value)
                else:
                    raise ValueError("Invalid encoder event frame")
            lines = []
            if event is None and not data:  # SSE comment.
                continue
            if event in (b"heartbeat", b"generating"):
                continue
            if event != b"complete":
                raise ValueError("Encoder job failed")
            value = _json(b"\n".join(data))
            if not isinstance(value, list) or len(value) != 1:
                raise ValueError("Invalid encoder output count")
            return value[0]
    raise ValueError("Encoder event stream ended without completion")


class EncoderHTTPClient:
    """No owned threads. close cancels jobs; callers retain/drain their workers."""
    def __init__(self, origin, *, loop, token=None, transport_factory=None):
        self.origin = space_url(origin)
        if not loop.is_running() or loop.is_closed():
            raise ValueError("Encoder requires a running application event loop")
        self._application_loop = loop
        self._token = token
        self._factory = transport_factory or (lambda: httpx.AsyncHTTPTransport(retries=0))
        self._lock, self._jobs, self._closed = threading.Lock(), set(), False
        self._indices = None

    def submit(self, *, api_name, **kwargs):
        name = api_name.removeprefix("/")
        parameters = _PARAMETERS.get(name)
        if parameters is None or set(kwargs) != set(parameters):
            raise ValueError("Unsupported encoder operation")
        if any(not isinstance(value, str) or len(value) > 16000 for value in kwargs.values()):
            raise ValueError("Invalid encoder input")
        if name == "encode_pinned" and kwargs["kind"] not in ("query", "passage"):
            raise ValueError("Invalid encoder input kind")
        with self._lock:
            if self._closed:
                raise RuntimeError("Encoder transport is closed")
        return _Job(self, name, [kwargs[key] for key in parameters])

    async def _discover(self, transport, *, deadline):
        with self._lock:
            indices = self._indices
        if indices is not None:
            return indices
        config = await _json_response(transport, "GET", self.origin + "/config", self._token,
                                      deadline=deadline)
        indices = {}
        if (not isinstance(config, dict) or config.get("api_prefix") != "/gradio_api"
                or config.get("protocol") != "sse_v3"
                or not isinstance(config.get("dependencies"), list)):
            raise ValueError("Unexpected encoder API configuration")
        for dep in config["dependencies"]:
            if not isinstance(dep, dict):
                raise ValueError("Invalid encoder API dependency")
            name = dep.get("api_name")
            if name not in _PARAMETERS:
                continue
            if (name in indices or type(dep.get("id")) is not int or dep["id"] < 0
                    or not isinstance(dep.get("inputs"), list)
                    or len(dep["inputs"]) != len(_PARAMETERS[name])
                    or not isinstance(dep.get("outputs"), list) or len(dep["outputs"]) != 1):
                raise ValueError("Unexpected encoder API signature")
            indices[name] = dep["id"]
        if set(indices) != set(_PARAMETERS) or len(set(indices.values())) != len(indices):
            raise ValueError("Encoder API endpoints are incomplete")
        with self._lock:
            self._indices = indices
        return indices

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            jobs = tuple(self._jobs)
        for job in jobs:
            job.cancel()


class _Job:
    def __init__(self, client, name, data):
        self.client, self.name, self.data = client, name, data
        self._lock, self._cancelled = threading.Lock(), threading.Event()
        self._loop = self._task = None
        self._used = False

    def cancel(self):
        with self._lock:
            if self._cancelled.is_set():
                return
            self._cancelled.set()
            if self._loop is not None and not self._loop.is_closed() and not self._task.done():
                with suppress(RuntimeError):  # The application may already be stopping.
                    self._loop.call_soon_threadsafe(self._task.cancel)

    def _detach(self):
        with self._lock:
            self._loop = self._task = None

    async def _run(self, operation_deadline):
        client, event_id, indices, transport = self.client, None, None, None
        session = uuid.uuid4().hex
        remaining = operation_deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Encoder operation deadline exceeded before dispatch")
        cleanup_deadline = asyncio.get_running_loop().time() + remaining + 3
        try:
            with self._lock:
                self._loop, self._task = asyncio.get_running_loop(), asyncio.current_task()
                if self._cancelled.is_set():
                    raise InterruptedError("Encoder job cancelled")
            transport = client._factory()
            try:
                async with asyncio.timeout(remaining):
                    indices = await client._discover(transport, deadline=cleanup_deadline)
                    accepted = await _json_response(
                        transport, "POST", client.origin + "/gradio_api/call/" + self.name,
                        client._token, {"data": self.data, "session_hash": session},
                        deadline=cleanup_deadline,
                    )
                    if (not isinstance(accepted, dict) or not isinstance(accepted.get("event_id"), str)
                            or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", accepted["event_id"])):
                        raise ValueError("Invalid encoder job acknowledgement")
                    event_id = accepted["event_id"]
                    async with _response(
                        transport, "GET", client.origin + "/gradio_api/call/" + self.name + "/" + event_id,
                        client._token, deadline=cleanup_deadline,
                    ) as response:
                        return await _completion(response)
            except BaseException:
                self._detach()  # Repeated caller cancellation cannot interrupt cleanup.
                if event_id is not None:
                    with suppress(Exception, asyncio.CancelledError):
                        async with asyncio.timeout_at(min(
                            cleanup_deadline, asyncio.get_running_loop().time() + 3,
                        )):
                            await _json_response(
                                transport, "POST", client.origin + "/gradio_api/cancel", client._token,
                                {"event_id": event_id, "session_hash": session,
                                 "fn_index": indices[self.name]}, deadline=cleanup_deadline,
                            )
                raise
        finally:
            self._detach()
            if transport is not None:
                await _close(transport, cleanup_deadline)

    def result(self, *, timeout):
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 15:
            raise ValueError("Invalid encoder job deadline")
        # The backend's tracked worker owns this call. Reuse the application's
        # loop/DNS executor; asyncio.run would join a stalled per-call DNS pool.
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("Encoder result must run in a synchronous worker")
        with self._lock:
            if self._used:
                raise RuntimeError("Encoder job result is single-use")
            self._used = True
        client = self.client
        with client._lock:
            if client._closed:
                raise RuntimeError("Encoder transport is closed")
            if len(client._jobs) >= 4:
                raise RuntimeError("Encoder transport is busy")
            client._jobs.add(self)
        try:
            future = asyncio.run_coroutine_threadsafe(
                self._run(time.monotonic() + timeout), client._application_loop,
            )
            # Wait until async cancellation cleanup finishes; Future.cancel() would
            # acknowledge cancellation before the response/transport actually closes.
            return future.result()
        except (CancelledError, asyncio.CancelledError):
            raise InterruptedError("Encoder job cancelled") from None
        except (TimeoutError, InterruptedError):
            raise
        except (httpx.HTTPError, OSError):
            raise ValueError("Encoder HTTP transport failed") from None
        finally:
            with client._lock:
                client._jobs.discard(self)
