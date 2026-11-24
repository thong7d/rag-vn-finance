"""Readiness and lifecycle regressions with explicit, network-free ASGI startup.

Health endpoint state-table tests deliberately set public app state directly.
Lifecycle tests separately prove that production lifespan owns the initializer,
publishes its outcome, and cancels/awaits it before resource cleanup.
"""

import asyncio
import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import pytest_asyncio

from core import config


SENSITIVE_ERROR = (
    "private initializer exception "
    "https://provider.invalid/internal?api_key=not-a-real-provider-secret"
)


@pytest_asyncio.fixture
async def readiness_app(monkeypatch, tmp_path):
    monkeypatch.setitem(config.Settings.model_config, "env_file", None)
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("SESSION_SECRET", "readiness-test-session-secret-longer-than-32-characters")
    monkeypatch.setenv("ADMIN_API_KEY", "test-readiness-admin")
    monkeypatch.setenv("ALLOWED_ORIGINS", "http://testserver")
    monkeypatch.setenv("GEMINI_API_KEY", "test-readiness-provider")
    monkeypatch.setenv("MISTRAL_API_KEY", "test-readiness-provider")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    config.get_settings.cache_clear()

    main = importlib.import_module("main")
    ask = importlib.import_module("routers.ask")
    qdrant = importlib.import_module("qdrant_client")
    initial_tasks = set(asyncio.all_tasks())

    # Keep the current legacy startup network-free while reproducing its bug.
    # The future initializer boundary below replaces these legacy operations.
    class EmptyQdrant:
        def __init__(self, **_):
            pass

        def scroll(self, **_):
            return [], None

        def close(self):
            return None

    monkeypatch.setattr(qdrant, "QdrantClient", EmptyQdrant)
    monkeypatch.setattr(main, "get_sqlite_path", lambda: str(tmp_path / "unused.sqlite"))
    monkeypatch.setattr(main, "init_db", Mock(return_value=True))
    monkeypatch.setattr(main.retrieval_service, "init_retrieval", lambda *_: None)
    initialize = AsyncMock()
    dispose_db = AsyncMock()
    close_retrieval = AsyncMock()
    monkeypatch.setattr(main, "initialize_dependencies", initialize, raising=False)
    monkeypatch.setattr(main, "close_retrieval", close_retrieval, raising=False)
    monkeypatch.setattr(main, "dispose_db", dispose_db)

    yield SimpleNamespace(
        app=main.create_app(),
        main=main,
        ask=ask,
        initialize=initialize,
        dispose_db=dispose_db,
        close_retrieval=close_retrieval,
    )

    # Harness cleanup prevents the known untracked task from escaping its test.
    # Assertions below inspect production shutdown before this safety net runs.
    leftovers = [
        task for task in asyncio.all_tasks()
        if task not in initial_tasks and task is not asyncio.current_task() and not task.done()
    ]
    for task in leftovers:
        task.cancel()
    if leftovers:
        await asyncio.wait_for(asyncio.gather(*leftovers, return_exceptions=True), timeout=2)
    config.get_settings.cache_clear()


def client_for(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


async def wait_for_event(event, message):
    try:
        await asyncio.wait_for(event.wait(), timeout=2)
    except TimeoutError:
        raise AssertionError(message) from None


async def wait_for_state(predicate, message):
    deadline = asyncio.get_running_loop().time() + 2
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError(message)


def assert_sanitized(response):
    assert "private initializer exception" not in response.text
    assert "provider.invalid" not in response.text
    assert "not-a-real-provider-secret" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("phase,ready", [
    ("initializing", False), ("failed", False), ("ready", True),
])
async def test_liveness_does_not_depend_on_retrieval_readiness(readiness_app, phase, ready):
    app = readiness_app.app
    app.state.ready = ready
    app.state.startup_status = phase
    app.state.startup_error = RuntimeError(SENSITIVE_ERROR)

    async with client_for(app) as client:
        response = await client.get("/livez")

    assert response.status_code == 200
    assert_sanitized(response)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/readyz", "/api/health"])
@pytest.mark.parametrize("phase,ready,expected_code", [
    ("initializing", False, 503),
    ("failed", False, 503),
    ("ready", True, 200),
])
async def test_readiness_and_legacy_health_report_the_actual_app_state(
    readiness_app, path, phase, ready, expected_code,
):
    app = readiness_app.app
    app.state.ready = ready
    app.state.startup_status = phase
    app.state.startup_error = RuntimeError(SENSITIVE_ERROR)

    async with client_for(app) as client:
        response = await client.get(path)

    assert response.status_code == expected_code
    assert response.json()["status"] == phase
    assert_sanitized(response)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["initializing", "failed"])
async def test_authenticated_ask_is_rejected_before_touching_pipeline_when_not_ready(
    readiness_app, monkeypatch, phase,
):
    app = readiness_app.app
    app.state.ready = False
    app.state.startup_status = phase
    entered_pipeline = []
    authorize = AsyncMock()
    monkeypatch.setattr(readiness_app.ask, "authorize_session", authorize)

    async def provider_pipeline(*args, **kwargs):
        entered_pipeline.append(True)
        yield 'event: done\ndata: {"full_answer": "should never run"}\n\n'

    monkeypatch.setattr(readiness_app.ask, "_run_pipeline", provider_pipeline)
    async with client_for(app) as client:
        identity = await client.post("/api/identity")
        assert identity.status_code == 200
        response = await client.post("/api/ask", json={"question": "A valid question"})

    assert response.status_code == 503
    assert entered_pipeline == []
    authorize.assert_not_awaited()
    assert_sanitized(response)


@pytest.mark.asyncio
async def test_lifespan_serves_unready_until_the_initializer_has_finished(
    readiness_app, monkeypatch,
):
    app = readiness_app.app
    started = asyncio.Event()
    release = asyncio.Event()

    async def initializer(_app):
        started.set()
        await release.wait()

    monkeypatch.setattr(readiness_app.main, "initialize_dependencies", initializer)
    try:
        async with app.router.lifespan_context(app):
            await wait_for_event(started, "Lifespan did not start its dependency initializer")
            assert app.state.ready is False
            async with client_for(app) as client:
                response = await client.get("/readyz")
                assert response.status_code == 503
                assert response.json()["status"] == "initializing"
                assert (await client.get("/livez")).status_code == 200

                release.set()
                await wait_for_state(
                    lambda: getattr(app.state, "ready", False),
                    "Successful initialization never made the app ready",
                )
                for path in ["/readyz", "/api/health"]:
                    response = await client.get(path)
                    assert response.status_code == 200
                    assert response.json()["status"] == "ready"
    finally:
        release.set()

    assert app.state.ready is False
    readiness_app.close_retrieval.assert_awaited_once()
    readiness_app.dispose_db.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_initialization_is_observable_without_leaking_the_exception(
    readiness_app, monkeypatch,
):
    app = readiness_app.app
    started = asyncio.Event()

    async def initializer(_app):
        started.set()
        raise RuntimeError(SENSITIVE_ERROR)

    monkeypatch.setattr(readiness_app.main, "initialize_dependencies", initializer)
    async with app.router.lifespan_context(app):
        await wait_for_event(started, "Lifespan did not invoke the failing initializer")
        await wait_for_state(
            lambda: getattr(app.state, "startup_status", None) == "failed",
            "A failed initializer never marked startup as failed",
        )
        assert app.state.ready is False
        async with client_for(app) as client:
            assert (await client.get("/livez")).status_code == 200
            for path in ["/readyz", "/api/health"]:
                response = await client.get(path)
                assert response.status_code == 503
                assert response.json()["status"] == "failed"
                assert_sanitized(response)

    readiness_app.close_retrieval.assert_awaited_once()
    readiness_app.dispose_db.assert_awaited_once()


@pytest.mark.asyncio
async def test_shutdown_cancels_and_awaits_initializer_before_closing_resources(
    readiness_app, monkeypatch,
):
    app = readiness_app.app
    started = asyncio.Event()
    cancel_seen = asyncio.Event()
    allow_cancel_cleanup = asyncio.Event()
    initializer_finished = asyncio.Event()
    initializer_tasks = []

    async def initializer(_app):
        initializer_tasks.append(asyncio.current_task())
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancel_seen.set()
            await allow_cancel_cleanup.wait()
            raise
        finally:
            initializer_finished.set()

    monkeypatch.setattr(readiness_app.main, "initialize_dependencies", initializer)
    manager = app.router.lifespan_context(app)
    shutdown = None
    entered = False
    try:
        await manager.__aenter__()
        entered = True
        await wait_for_event(started, "Lifespan did not create its initializer task")
        shutdown = asyncio.create_task(manager.__aexit__(None, None, None))
        await wait_for_event(cancel_seen, "Shutdown did not cancel the initializer")
        assert not shutdown.done(), "Shutdown returned before initializer cancellation finished"
        readiness_app.close_retrieval.assert_not_awaited()
        readiness_app.dispose_db.assert_not_awaited()

        allow_cancel_cleanup.set()
        await asyncio.wait_for(shutdown, timeout=2)
        assert initializer_finished.is_set()
        assert initializer_tasks[0].done(), "Initializer task outlived application shutdown"
        assert app.state.ready is False
        readiness_app.close_retrieval.assert_awaited_once()
        readiness_app.dispose_db.assert_awaited_once()
    finally:
        allow_cancel_cleanup.set()
        if shutdown is not None:
            if not shutdown.done():
                await asyncio.wait_for(shutdown, timeout=2)
        elif entered:
            await manager.__aexit__(None, None, None)
