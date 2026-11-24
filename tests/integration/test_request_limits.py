"""Admission, durable spend limits, deadlines, and validation through real ASGI."""

import asyncio
import importlib
import uuid

import httpx
import pytest
from sqlalchemy import func, select

from core import config
from db.models import ChatMessage
from tests.integration.test_request_lifecycle import (
    drive_ask,
    parse_frame,
    request_app as request_app,
)


def configure_limits(harness, monkeypatch, **overrides):
    values = {
        "GUEST_REQUESTS_PER_MINUTE": 60,
        "IP_REQUESTS_PER_MINUTE": 120,
        "DAILY_TOKEN_BUDGET": 1_000_000,
        "GUEST_DAILY_TOKEN_BUDGET": 1_000_000,
        "REQUEST_DEADLINE_SECONDS": 60,
        **overrides,
    }
    for name, value in values.items():
        monkeypatch.setenv(name, str(value))
    config.get_settings.cache_clear()
    harness.app = importlib.import_module("main").create_app()
    harness.app.state.ready = True
    harness.app.state.startup_status = "ready"
    harness.app.state.release_id = "request-limits-test"


def client_for(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 12345)),
        base_url="http://testserver",
    )


async def bootstrap(client):
    response = await client.post("/api/identity")
    assert response.status_code == 200
    return response.json()["user_id"]


async def post_question(client):
    return await client.post("/api/ask", json={
        "question": "A bounded request " + uuid.uuid4().hex,
        "session_id": str(uuid.uuid4()),
    })


async def message_count(harness):
    async with harness.factory() as session:
        return await session.scalar(select(func.count()).select_from(ChatMessage))


class HeldASGIRequest:
    """A real request whose response stays open until its transport disconnects."""

    def __init__(self, app, request):
        self.app = app
        self.request = request
        self.disconnected = asyncio.Event()
        self.responded = asyncio.Event()
        self.token_received = asyncio.Event()
        self.status = None
        self.task = None
        self.events = []

    async def run(self):
        body_sent = False
        buffer = ""

        async def receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {
                    "type": "http.request", "body": self.request.content, "more_body": False,
                }
            await self.disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            nonlocal buffer
            if message["type"] == "http.response.start":
                self.status = message["status"]
                self.responded.set()
            elif message["type"] == "http.response.body":
                buffer += message.get("body", b"").decode("utf-8")
                while "\n\n" in buffer:
                    frame, buffer = buffer.split("\n\n", 1)
                    parsed = parse_frame(frame)
                    if parsed is not None:
                        self.events.append(parsed)
                        if parsed[0] == "token":
                            self.token_received.set()

        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": "/api/ask", "raw_path": b"/api/ask", "query_string": b"",
            "root_path": "",
            "headers": [(name.lower(), value) for name, value in self.request.headers.raw],
            "client": ("127.0.0.1", 12345), "server": ("testserver", 80),
        }
        await self.app(scope, receive, send)

    async def start(self):
        self.task = asyncio.create_task(self.run())
        await asyncio.wait_for(self.responded.wait(), timeout=3)
        return self

    async def close(self):
        self.disconnected.set()
        if self.task is not None:
            try:
                await asyncio.wait_for(self.task, timeout=5)
            finally:
                if not self.task.done():
                    self.task.cancel()
                    await asyncio.gather(self.task, return_exceptions=True)


@pytest.mark.asyncio
async def test_fifth_stream_is_rejected_and_disconnection_releases_a_slot(
    request_app, monkeypatch,
):
    configure_limits(request_app, monkeypatch)
    request_app.state["mode"] = "cancel"
    held = []
    async with client_for(request_app.app) as client:
        await bootstrap(client)

        async def open_request():
            request = client.build_request("POST", "/api/ask", json={
                "question": "Held inference " + uuid.uuid4().hex,
                "session_id": str(uuid.uuid4()),
            })
            connection = HeldASGIRequest(request_app.app, request)
            held.append(connection)
            return await connection.start()

        try:
            for _ in range(4):
                connection = await open_request()
                assert connection.status == 200
                await asyncio.wait_for(connection.token_received.wait(), timeout=3)
            provider_count = len(request_app.state["provider_snapshots"])
            assert provider_count == 4

            fifth = await open_request()
            assert fifth.status == 503, "The fifth stream must receive immediate backpressure"
            await asyncio.wait_for(fifth.task, timeout=3)
            assert len(request_app.state["provider_snapshots"]) == provider_count
            assert await message_count(request_app) == 4

            await held[0].close()
            replacement = await open_request()
            assert replacement.status == 200
            await asyncio.wait_for(replacement.token_received.wait(), timeout=3)
            assert len(request_app.state["provider_snapshots"]) == 5
        finally:
            for connection in reversed(held):
                await connection.close()

    assert all(stream.closed for stream in request_app.state["streams"])


@pytest.mark.asyncio
async def test_guest_request_quota_returns_429_before_another_provider_call(
    request_app, monkeypatch,
):
    configure_limits(request_app, monkeypatch, GUEST_REQUESTS_PER_MINUTE=1)
    async with client_for(request_app.app) as client:
        await bootstrap(client)
        assert (await post_question(client)).status_code == 200
        provider_count = len(request_app.state["provider_snapshots"])

        rejected = await post_question(client)

    assert rejected.status_code == 429
    assert rejected.json()["detail"]["code"] == "GUEST_RATE_LIMIT"
    assert int(rejected.headers["retry-after"]) > 0
    assert len(request_app.state["provider_snapshots"]) == provider_count
    assert await message_count(request_app) == 1


@pytest.mark.asyncio
async def test_ip_quota_applies_across_independent_guest_identities(
    request_app, monkeypatch,
):
    configure_limits(request_app, monkeypatch, IP_REQUESTS_PER_MINUTE=1)
    async with client_for(request_app.app) as first, client_for(request_app.app) as second:
        first_owner = await bootstrap(first)
        second_owner = await bootstrap(second)
        assert first_owner != second_owner
        assert (await post_question(first)).status_code == 200
        provider_count = len(request_app.state["provider_snapshots"])

        rejected = await post_question(second)

    assert rejected.status_code == 429
    assert rejected.json()["detail"]["code"] == "IP_RATE_LIMIT"
    assert int(rejected.headers["retry-after"]) > 0
    assert len(request_app.state["provider_snapshots"]) == provider_count
    assert await message_count(request_app) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("budget_setting", ["DAILY_TOKEN_BUDGET", "GUEST_DAILY_TOKEN_BUDGET"])
async def test_insufficient_token_budget_rejects_before_provider_or_message_creation(
    request_app, monkeypatch, budget_setting,
):
    configure_limits(request_app, monkeypatch, **{budget_setting: 1})

    result = await drive_ask(request_app)

    assert result["status"] == 429
    assert request_app.state["retrieval_calls"] == 0
    assert request_app.state["provider_snapshots"] == []
    assert await message_count(request_app) == 0


@pytest.mark.asyncio
async def test_restarting_admission_does_not_reset_persisted_daily_reservations(
    request_app, monkeypatch,
):
    configure_limits(request_app, monkeypatch)
    async with client_for(request_app.app) as client:
        await bootstrap(client)
        assert (await post_question(client)).status_code == 200

    model = getattr(importlib.import_module("db.models"), "TokenBudget")
    async with request_app.factory() as session:
        budgets = (await session.execute(select(model))).scalars().all()
        before = {(str(row.day), row.scope): row.reserved_tokens for row in budgets}
    assert before, "Token reservations must be stored in the database"
    assert all(tokens > 0 for tokens in before.values())
    spent = max(before.values())
    provider_count = len(request_app.state["provider_snapshots"])

    # A fresh app creates a fresh in-memory admission controller. Its global
    # budget equals what the previous app has already durably reserved.
    configure_limits(request_app, monkeypatch, DAILY_TOKEN_BUDGET=spent)
    async with client_for(request_app.app) as client:
        await bootstrap(client)
        rejected = await post_question(client)

    assert rejected.status_code == 429
    assert len(request_app.state["provider_snapshots"]) == provider_count
    assert await message_count(request_app) == 1
    async with request_app.factory() as session:
        budgets = (await session.execute(select(model))).scalars().all()
        after = {(str(row.day), row.scope): row.reserved_tokens for row in budgets}
    assert after == before


@pytest.mark.asyncio
async def test_request_deadline_records_failure_and_closes_the_live_provider(
    request_app, monkeypatch,
):
    configure_limits(request_app, monkeypatch, REQUEST_DEADLINE_SECONDS=0.5)
    request_app.state["mode"] = "cancel"

    result = await drive_ask(request_app)

    assert result["status"] == 200
    assert any(kind == "token" for kind, _ in result["events"])
    assert not any(kind == "done" for kind, _ in result["events"])
    errors = [payload for kind, payload in result["events"] if kind == "error"]
    assert len(errors) == 1
    assert errors[0]["code"] == "DEADLINE_EXCEEDED"
    failed = await request_app.snapshot()
    assert failed["status"] == "failed"
    assert failed["error_code"] == "DEADLINE_EXCEEDED"
    assert failed["completed_at"] is not None
    assert request_app.state["streams"]
    assert all(stream.closed for stream in request_app.state["streams"])


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [
    {"question": ""},
    {"question": "   "},
    {"question": "x" * 4001},
    {"question": "Valid question", "session_id": "invalid-uuid"},
])
async def test_invalid_request_is_rejected_before_storage_or_provider(request_app, payload):
    async with client_for(request_app.app) as client:
        await bootstrap(client)
        response = await client.post("/api/ask", json=payload)

    assert response.status_code == 422
    assert request_app.state["retrieval_calls"] == 0
    assert request_app.state["provider_snapshots"] == []
    assert await message_count(request_app) == 0


@pytest.mark.asyncio
async def test_short_deadline_cancels_provider_startup_before_a_stream_exists(
    request_app, monkeypatch,
):
    configure_limits(request_app, monkeypatch, REQUEST_DEADLINE_SECONDS=0.05)
    startup_started = asyncio.Event()
    clients = []

    class StartupClient:
        def __init__(self, **_):
            self.chat = type("Chat", (), {"completions": self})()
            self.closed = False
            clients.append(self)

        async def create(self, **_):
            startup_started.set()
            await asyncio.Event().wait()

        async def close(self):
            self.closed = True

    generation = importlib.import_module("services.generation")
    monkeypatch.setattr(generation, "AsyncOpenAI", StartupClient)

    from tests.support.deadlines import RequestDeadlines
    deadlines = RequestDeadlines(monkeypatch, seconds=0.05)
    task = asyncio.create_task(drive_ask(request_app))
    try:
        await asyncio.wait_for(startup_started.wait(), timeout=5)
        assert len(deadlines.scopes) == 1, "The configured request timeout must own provider startup"
        deadlines.expire()
        result = await task
    finally:
        deadlines.expire()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert result["status"] == 200
    assert result["accepted_snapshot"]["status"] == "pending"
    assert startup_started.is_set(), "This case must reach provider startup before timing out"
    assert not any(kind == "done" for kind, _ in result["events"])
    errors = [payload for kind, payload in result["events"] if kind == "error"]
    assert len(errors) == 1
    assert errors[0]["code"] == "DEADLINE_EXCEEDED"
    failed = await request_app.snapshot()
    assert failed["status"] == "failed"
    assert failed["error_code"] == "DEADLINE_EXCEEDED"
    assert failed["completed_at"] is not None
    assert request_app.state["streams"] == []
    assert len(clients) == 1, "A deadline must not start another provider"
    assert clients[0].closed
