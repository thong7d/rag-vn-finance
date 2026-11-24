"""A timed-out encoder call must not wait for an uncancellable DNS worker."""
import asyncio
import threading

import httpx
import pytest

from services.encoder_http import EncoderHTTPClient


async def test_encoder_reuses_application_loop_and_does_not_join_its_dns_executor(monkeypatch):
    from services import encoder_http
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    controls = []
    class Proxy:
        def __getattr__(self, name):
            return getattr(asyncio, name)
        def timeout(self, seconds):
            assert 0 < seconds <= 15
            control = asyncio.timeout(None)
            controls.append(control)
            return control
    monkeypatch.setattr(encoder_http, "asyncio", Proxy())
    def resolver():
        entered.set()
        try:
            assert release.wait(20)
        finally:
            finished.set()
    async def respond(request):
        await asyncio.to_thread(resolver)  # Simulates OS DNS that ignores task cancellation.
        return httpx.Response(200, json={})
    client = EncoderHTTPClient(
        "https://fixture-encoder.hf.space", loop=asyncio.get_running_loop(),
        transport_factory=lambda: httpx.MockTransport(respond),
    )
    result = asyncio.create_task(asyncio.to_thread(client.submit(api_name="/metadata").result, timeout=15))
    try:
        assert await asyncio.to_thread(entered.wait, 20)
        controls[0].reschedule(asyncio.get_running_loop().time())
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(result, 20)
        assert not finished.is_set()  # Return/cleanup did not join the loop's shared DNS pool.
    finally:
        release.set()
        client.close()
        assert await asyncio.to_thread(finished.wait, 20)
