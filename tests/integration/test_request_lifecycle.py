"""Request persistence regressions against real SQL and production HTTP/SSE.

A file-backed SQLite database and an independent reader connection establish
whether a row is committed when the HTTP/SSE consumer can first observe it.
Only external retrieval/provider boundaries and a DB commit fault are faked.
"""

import asyncio
import importlib
import json
from types import SimpleNamespace
import uuid

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from core import config
import db.engine as db_engine
from db.models import Base, ChatMessage


QUESTION = "Request lifecycle integration question"
SESSION_ID = "748790ee-64c2-4673-a2f2-4666522258bb"
RELEASE_ID = "request-lifecycle-test"
SENSITIVE_ERROR = "private database/provider failure https://provider.invalid?api_key=fake-secret"


def parse_frame(frame):
    kind = None
    data = []
    for line in frame.splitlines():
        if line.startswith("event:"):
            kind = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            data.append(line.removeprefix("data:").lstrip())
    return (kind, json.loads("\n".join(data))) if kind is not None else None


def assert_sanitized(text):
    assert "private database/provider failure" not in text
    assert "provider.invalid" not in text
    assert "fake-secret" not in text


@pytest_asyncio.fixture
async def request_app(monkeypatch, tmp_path):
    monkeypatch.setitem(config.Settings.model_config, "env_file", None)
    for name, value in {
        "ENVIRONMENT": "test",
        "SESSION_SECRET": "request-lifecycle-session-secret-longer-than-32-characters",
        "ADMIN_API_KEY": "test-request-admin",
        "ALLOWED_ORIGINS": "http://testserver",
        "GEMINI_API_KEY": "test-request-gemini",
        "GEMINI_API_KEY_2": "",
        "MISTRAL_API_KEY": "test-request-mistral",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    config.get_settings.cache_clear()

    main = importlib.import_module("main")
    retrieval = importlib.import_module("services.retrieval")
    generation = importlib.import_module("services.generation")
    initial_tasks = set(asyncio.all_tasks())
    database_url = "sqlite+aiosqlite:///" + str(tmp_path / "requests.sqlite").replace("\\", "/")
    engine = create_async_engine(database_url, poolclass=NullPool)
    reader_engine = create_async_engine(database_url, poolclass=NullPool)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    reader = async_sessionmaker(reader_engine, expire_on_commit=False)
    monkeypatch.setattr(db_engine, "engine", engine)
    monkeypatch.setattr(db_engine, "AsyncSessionLocal", factory)

    @event.listens_for(engine.sync_engine, "connect")
    def foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")

    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)

    faults = {"fail_next_commit": False}
    state = {
        "mode": "success",
        "retrieval_calls": 0,
        "provider_snapshots": [],
        "streams": [],
    }

    @event.listens_for(engine.sync_engine, "commit")
    def injected_commit_failure(_connection):
        if faults["fail_next_commit"]:
            faults["fail_next_commit"] = False
            raise RuntimeError(SENSITIVE_ERROR)

    async def snapshot():
        async with reader() as session:
            row = (await session.execute(
                select(ChatMessage).where(
                    ChatMessage.session_id == SESSION_ID,
                    ChatMessage.question == QUESTION,
                )
            )).scalar_one_or_none()
            if row is None:
                return None
            return {
                "id": row.id,
                "answer": row.answer,
                "status": getattr(row, "status", None),
                "error_code": getattr(row, "error_code", None),
                "request_id": getattr(row, "request_id", None),
                "release_id": getattr(row, "release_id", None),
                "completed_at": getattr(row, "completed_at", None),
            }

    def retrieve(*_):
        state["retrieval_calls"] += 1
        if state["mode"] == "retrieval_failure":
            raise RuntimeError(SENSITIVE_ERROR)
        return [("fixture-chunk", 1.0)]

    class ProviderStream:
        def __init__(self):
            self.index = 0
            self.closed = False
            state["streams"].append(self)

        def __aiter__(self):
            return self

        async def __anext__(self):
            if state["mode"] == "provider_failure":
                raise RuntimeError(SENSITIVE_ERROR)
            self.index += 1
            if self.index == 1:
                token = "PARTIAL" if state["mode"] == "cancel" else "FINAL ANSWER"
                return SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content=token))]
                )
            if state["mode"] == "cancel":
                await asyncio.Event().wait()
            raise StopAsyncIteration

        async def close(self):
            self.closed = True

    class ProviderClient:
        def __init__(self, **_):
            self.chat = SimpleNamespace(completions=self)

        async def create(self, **_):
            state["provider_snapshots"].append(await snapshot())
            if state["mode"] == "completion_commit_failure":
                faults["fail_next_commit"] = True
            return ProviderStream()

        async def close(self):
            return None

    monkeypatch.setattr(retrieval, "dense_retrieve", retrieve)
    monkeypatch.setattr(retrieval, "sparse_retrieve", retrieve)
    monkeypatch.setattr(retrieval, "fuse_and_rerank", lambda *_: [{
        "chunk_id": "fixture-chunk", "text": "Fixed financial evidence.",
        "title": "Fixture", "url": "https://example.invalid", "score": 1.0,
    }])
    monkeypatch.setattr(generation, "AsyncOpenAI", ProviderClient)
    app = main.create_app()
    app.state.ready = True
    app.state.startup_status = "ready"
    app.state.release_id = RELEASE_ID

    try:
        yield SimpleNamespace(
            app=app, state=state, faults=faults, snapshot=snapshot, factory=factory,
        )
    finally:
        # Wait for legacy fire-and-forget work before disposing its test database.
        # This harness cleanup runs after the boundary-time assertions.
        leftovers = [
            task for task in asyncio.all_tasks()
            if task not in initial_tasks and task is not asyncio.current_task() and not task.done()
        ]
        if leftovers:
            await asyncio.wait_for(asyncio.gather(*leftovers, return_exceptions=True), timeout=3)
        await reader_engine.dispose()
        await engine.dispose()
        config.get_settings.cache_clear()


async def drive_ask(harness, *, disconnect_after_token=False):
    """Drive ASGI directly so response.start/done are observed before producer resumes."""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=harness.app), base_url="http://testserver",
    ) as client:
        bootstrap = await client.post("/api/identity")
        assert bootstrap.status_code == 200
        request = client.build_request(
            "POST", "/api/ask",
            json={"question": QUESTION, "session_id": SESSION_ID, "decompose": False},
        )

    disconnect = asyncio.Event()
    sent_request = False
    result = {
        "status": None, "events": [], "body": b"", "accepted_snapshot": None,
        "done_snapshots": [],
    }
    buffer = ""

    async def receive():
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": request.content, "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal buffer
        if message["type"] == "http.response.start":
            result["status"] = message["status"]
            if message["status"] == 200:
                result["accepted_snapshot"] = await harness.snapshot()
        elif message["type"] == "http.response.body":
            body = message.get("body", b"")
            result["body"] += body
            buffer += body.decode("utf-8")
            while "\n\n" in buffer:
                frame, buffer = buffer.split("\n\n", 1)
                event_data = parse_frame(frame)
                if event_data is None:
                    continue
                kind, payload = event_data
                result["events"].append((kind, payload))
                if kind == "done":
                    result["done_snapshots"].append(await harness.snapshot())
                if kind == "token" and disconnect_after_token:
                    disconnect.set()
                    await asyncio.sleep(0)

    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": "/api/ask", "raw_path": b"/api/ask", "query_string": b"",
        "root_path": "", "headers": [(name.lower(), value) for name, value in request.headers.raw],
        "client": ("127.0.0.1", 12345), "server": ("testserver", 80),
    }
    await asyncio.wait_for(harness.app(scope, receive, send), timeout=15)
    return result


@pytest.mark.asyncio
async def test_accepted_request_is_committed_pending_before_any_provider_call(request_app):
    result = await drive_ask(request_app)

    assert result["status"] == 200, result["body"]
    pending = result["accepted_snapshot"]
    assert pending is not None, "HTTP acceptance must follow a durable pending request row"
    assert pending["status"] == "pending"
    assert pending["answer"] == ""
    assert pending["completed_at"] is None
    assert isinstance(pending["request_id"], str) and pending["request_id"]
    uuid.UUID(pending["request_id"])
    assert pending["release_id"] == RELEASE_ID
    assert request_app.state["provider_snapshots"]
    assert all(
        row is not None and row["status"] == "pending" and row["answer"] == ""
        for row in request_app.state["provider_snapshots"]
    )


@pytest.mark.asyncio
async def test_done_is_emitted_only_after_the_matching_successful_answer_is_committed(request_app):
    result = await drive_ask(request_app)

    done_events = [payload for kind, payload in result["events"] if kind == "done"]
    assert len(done_events) == 1
    assert len(result["done_snapshots"]) == 1
    committed = result["done_snapshots"][0]
    assert committed is not None, "done was observable before the answer row was committed"
    assert committed["status"] == "succeeded"
    assert committed["id"] == done_events[0]["message_id"]
    assert committed["answer"] == done_events[0]["full_answer"] == "FINAL ANSWER"
    assert committed["completed_at"] is not None
    assert committed["error_code"] is None
    assert result["events"][-1][0] == "done"
    assert all(stream.closed for stream in request_app.state["streams"])


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["retrieval_failure", "provider_failure"])
async def test_fatal_pipeline_failure_is_durable_and_uses_a_safe_error_code(request_app, mode):
    request_app.state["mode"] = mode

    result = await drive_ask(request_app)

    assert result["status"] == 200
    assert not any(kind == "done" for kind, _ in result["events"])
    errors = [payload for kind, payload in result["events"] if kind == "error"]
    assert len(errors) == 1
    assert result["events"][-1][0] == "error"
    assert isinstance(errors[0].get("code"), str) and errors[0]["code"]
    assert_sanitized(result["body"].decode("utf-8"))
    failed = await request_app.snapshot()
    assert failed is not None, "Failed requests must remain diagnosable in durable history"
    assert failed["status"] == "failed"
    assert failed["error_code"] == errors[0]["code"]
    assert failed["completed_at"] is not None
    assert failed["answer"] == ""
    assert all(stream.closed for stream in request_app.state["streams"])


@pytest.mark.asyncio
async def test_consumer_disconnect_marks_request_cancelled_and_closes_the_provider(request_app):
    request_app.state["mode"] = "cancel"

    result = await drive_ask(request_app, disconnect_after_token=True)

    assert any(kind == "token" for kind, _ in result["events"])
    assert not any(kind in {"done", "error"} for kind, _ in result["events"])
    cancelled = await request_app.snapshot()
    assert cancelled is not None, "Disconnect must not erase the accepted request"
    assert cancelled["status"] == "cancelled"
    assert cancelled["error_code"]
    assert cancelled["completed_at"] is not None
    assert cancelled["answer"] == ""
    assert request_app.state["streams"]
    assert all(stream.closed for stream in request_app.state["streams"])


@pytest.mark.asyncio
async def test_pending_commit_failure_rejects_http_before_retrieval_or_provider(request_app):
    request_app.faults["fail_next_commit"] = True

    result = await drive_ask(request_app)

    assert result["status"] == 503
    assert not any(kind == "done" for kind, _ in result["events"])
    assert request_app.state["retrieval_calls"] == 0
    assert request_app.state["provider_snapshots"] == []
    assert await request_app.snapshot() is None
    assert_sanitized(result["body"].decode("utf-8"))


@pytest.mark.asyncio
async def test_final_commit_failure_emits_terminal_error_and_never_done(request_app):
    request_app.state["mode"] = "completion_commit_failure"

    result = await drive_ask(request_app)

    assert result["status"] == 200
    assert not any(kind == "done" for kind, _ in result["events"])
    errors = [payload for kind, payload in result["events"] if kind == "error"]
    assert len(errors) == 1
    assert result["events"][-1][0] == "error"
    assert errors[0].get("code")
    assert_sanitized(result["body"].decode("utf-8"))
    failed = await request_app.snapshot()
    assert failed is not None
    assert failed["status"] == "failed"
    assert failed["error_code"] == errors[0]["code"]
    assert failed["completed_at"] is not None
    assert failed["answer"] == ""
