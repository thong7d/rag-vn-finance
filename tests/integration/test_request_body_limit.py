"""Reject oversized and chunked JSON before parsing or persistence."""
import httpx
import pytest

from tests.integration.test_request_lifecycle import request_app as request_app


@pytest.mark.asyncio
@pytest.mark.parametrize("chunked", [False, True])
async def test_large_body_is_rejected_even_when_content_length_is_absent(request_app, chunked):
    async def chunks():
        for _ in range(12):
            yield b"x" * 8192

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=request_app.app),
                                base_url="http://testserver") as client:
        await client.post("/api/identity")
        response = await client.post("/api/ask", content=chunks() if chunked else b"x" * 98304,
                                     headers={"Content-Type": "application/json"})
    assert response.status_code == 413
    assert request_app.state["retrieval_calls"] == 0
    assert request_app.state["provider_snapshots"] == []
    assert await request_app.snapshot() is None
