"""Response and transport close share an absolute, bounded cleanup deadline."""
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from services.encoder_http import EncoderHTTPClient
from tests.unit.test_encoder_http import CONFIG, EVENT, Bytes, running_loop as running_loop


@pytest.mark.parametrize("resource",["response","transport"])
def test_stalled_close_is_interrupted_at_cleanup_deadline(running_loop,monkeypatch,resource):
    from services import encoder_http
    entered, finished = threading.Event(), threading.Event()
    release, controls = asyncio.Event(), []
    class Proxy:
        def __getattr__(self,name):
            return getattr(asyncio,name)
        def timeout_at(self,deadline):
            control = asyncio.timeout(None)
            controls.append((asyncio.get_running_loop(),control))
            return control
    monkeypatch.setattr(encoder_http,"asyncio",Proxy())
    async def block_close():
        entered.set()
        try:
            await release.wait()
        finally:
            finished.set()
    class Stream(Bytes):
        async def aclose(self):
            if resource=="response":
                await block_close()
            await super().aclose()
    async def respond(request):
        if request.url.path == "/config":
            return httpx.Response(200,json=CONFIG)
        if request.method == "POST":
            return httpx.Response(200,json={"event_id":EVENT})
        return httpx.Response(200,headers={"content-type":"text/event-stream"},
                              stream=Stream([b'event: complete\ndata: [1]\n\n']))
    class Transport(httpx.MockTransport):
        async def aclose(self):
            if resource=="transport":
                await block_close()
            await super().aclose()
    client=EncoderHTTPClient("https://fixture-encoder.hf.space",loop=running_loop,
                             transport_factory=lambda:Transport(respond))
    try:
        with ThreadPoolExecutor(max_workers=1) as workers:
            future=workers.submit(client.submit(api_name="/metadata").result,timeout=15)
            try:
                assert entered.wait(20)
                assert controls,"transport close has no bounded cleanup context"
                loop,control=controls[-1]
                loop.call_soon_threadsafe(control.reschedule,loop.time())
                with pytest.raises(TimeoutError):
                    future.result(timeout=20)
                assert finished.is_set()
            finally:
                running_loop.call_soon_threadsafe(release.set)
    finally:
        client.close()
