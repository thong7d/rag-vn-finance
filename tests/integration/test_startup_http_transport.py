"""Startup exercises the real HTTP client against an in-process Gradio protocol peer."""
import json

import httpx
import pytest

from services.encoder_http import EncoderHTTPClient
from tests.integration.test_release_startup import (
    adapter as adapter, resource_source as resource_source, startup_case as startup_case,
)
from tests.unit.test_encoder_http import CONFIG, Bytes


async def test_factory_handshake_uses_application_loop_and_closes_each_http_transport(startup_case):
    case = startup_case
    owner = case.create()
    pending, transports, calls = {}, [], []
    class Transport(httpx.MockTransport):
        closed = False
        async def aclose(self):
            self.closed = True
            await super().aclose()
    async def respond(request):
        calls.append(request)
        assert request.headers["authorization"] == "Bearer fixture-hub"
        if request.url.path == "/config":
            return httpx.Response(200, json=CONFIG)
        if request.method == "POST":
            values = json.loads(request.content)["data"]
            name = request.url.path.rsplit("/", 1)[-1]
            raw = case.config.encoder.contract.model_dump(mode="json")
            if name == "encode_pinned":
                from rag_release.manifest import canonical_hash
                reference = next(ref for ref in owner.refs if ref.text == values[0])
                raw = {"contract": raw, "input_sha256": canonical_hash(
                    {"text": values[0], "kind": values[1]}), "vector": reference.vector}
            event = f"{len(pending):032x}"
            pending[event] = raw
            return httpx.Response(200, json={"event_id": event})
        event = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              stream=Bytes([f"event: complete\ndata: {json.dumps([pending[event]])}\n\n".encode()]))
    def transport_factory():
        value = Transport(respond)
        transports.append(value)
        return value
    def encoder_factory(origin, **kwargs):
        return EncoderHTTPClient(origin, **kwargs, transport_factory=transport_factory)
    owner.encoder_factory = encoder_factory
    try:
        runtime = await owner.wait()
        assert runtime.manifest == case.manifest
        assert len(pending) == 3 and len(transports) == 3
        assert all(transport.closed for transport in transports)
        assert sum(request.url.path == "/config" for request in calls) == 1
    finally:
        await owner.aclose()
    assert case.state.qdrant[0].closed


@pytest.mark.parametrize("overrides", [
    {"id": "different/encoder"},
    {"host": "https://attacker.invalid"},
    {"host": "https://fixture-encoder.hf.space/?secret=yes"},
    {"runtime": {"sha": "9" * 40, "stage": "BUILDING"}},
])
async def test_deployment_identity_origin_and_stage_refuse_before_runtime_construction(startup_case,overrides):
    case = startup_case
    owner = case.create()
    async def respond(request):
        assert request.url.path.startswith("/api/spaces/")
        return httpx.Response(200, json={
            "id": "fixture/encoder", "host": "https://fixture-encoder.hf.space",
            "sha": "9" * 40, "runtime": {"sha": "9" * 40, "stage": "RUNNING"}, **overrides,
        })
    owner.transport_factory = lambda: httpx.MockTransport(respond)
    with pytest.raises(ValueError):
        await owner.wait()
    await owner.aclose()
    assert not case.state.qdrant and not case.state.gradio
