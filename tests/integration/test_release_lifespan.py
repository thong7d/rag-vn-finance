"""Configured release startup owns readiness and closes after retained work drains."""
import asyncio
import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio

from core import config
from tests.integration.test_release_retriever import adapter as adapter
from tests.integration.test_release_runtime import runtime_case as runtime_case
from tests.integration.test_verified_sparse_resource import resource_source as resource_source
from tests.integration.test_release_startup import startup_case as startup_case


@pytest_asyncio.fixture
async def release_app(monkeypatch, runtime_case, tmp_path):
    monkeypatch.setitem(config.Settings.model_config, 'env_file', None)
    monkeypatch.setenv('ENVIRONMENT', 'test')
    monkeypatch.setenv('RELEASE_DEPLOYMENT_PATH', str(tmp_path / 'deployment.json'))
    monkeypatch.setenv('RELEASE_DEPLOYMENT_SHA256', '1' * 64)
    config.get_settings.cache_clear()
    main = importlib.import_module('main')
    monkeypatch.setattr(main, 'init_db', lambda: True)
    monkeypatch.setattr(main, 'check_db', AsyncMock())
    monkeypatch.setattr(main, 'dispose_db', AsyncMock())
    monkeypatch.setattr(importlib.import_module('services.request_store'), 'recover_pending_requests', AsyncMock())
    def forbidden(*_, **__):
        pytest.fail('Legacy startup/cleanup consulted')
    monkeypatch.setattr(main, 'get_sqlite_path', forbidden)
    monkeypatch.setattr(main.retrieval_service, 'init_retrieval', forbidden)
    monkeypatch.setattr(main, 'close_retrieval', forbidden)
    entered, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def wait():
        entered.set()
        await release.wait()
        return runtime_case.value
    async def close():
        closed.set()
    owner = SimpleNamespace(wait=wait, aclose=close)
    monkeypatch.setattr(main, 'create_runtime_initializer', lambda _: owner, raising=False)
    try:
        yield SimpleNamespace(main=main, app=main.create_app(), runtime=runtime_case.value,
                              owner=owner, entered=entered, release=release, closed=closed)
    finally:
        release.set()
        config.get_settings.cache_clear()


async def test_verified_runtime_published_only_after_wait_and_closed_after_drain(release_app):
    case = release_app
    context = case.app.router.lifespan_context(case.app)
    await context.__aenter__()
    exit_task = None
    unblock = asyncio.Event()
    try:
        await asyncio.wait_for(case.entered.wait(), 2)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=case.app), base_url='http://testserver') as client:
            assert (await client.get('/readyz')).status_code == 503
            assert case.app.state.runtime is None
            case.release.set()
            await asyncio.wait_for(case.app.state.startup_task, 2)
            assert (await client.get('/readyz')).status_code == 200
        assert case.app.state.runtime is case.runtime
        assert case.app.state.release_id == case.runtime.release_id
        drain = asyncio.create_task(unblock.wait())
        case.app.state.cleanup_tasks.add(drain)
        exit_task = asyncio.create_task(context.__aexit__(None, None, None))
        await asyncio.sleep(0)
        assert not case.closed.is_set()
        unblock.set()
        await asyncio.wait_for(exit_task, 2)
        assert case.closed.is_set() and case.app.state.runtime is None
        case.main.dispose_db.assert_awaited_once()
    finally:
        unblock.set()
        if exit_task is None:
            await context.__aexit__(None, None, None)
        elif not exit_task.done():
            await exit_task


async def test_failed_release_startup_never_falls_back_to_legacy(release_app):
    case = release_app
    async def fail():
        raise ValueError('private provider key and deployment details')
    case.owner.wait = fail
    async with case.app.router.lifespan_context(case.app):
        await asyncio.wait_for(case.app.state.startup_task, 2)
        assert not case.app.state.ready and case.app.state.startup_status == 'failed'
        assert case.app.state.runtime is None
        assert case.closed.is_set()


async def test_cleanup_error_still_disposes_database(release_app):
    case = release_app
    async def fail():
        raise ValueError('private startup failure')
    async def close_fail():
        raise RuntimeError('private SDK close failure')
    case.owner.wait, case.owner.aclose = fail, close_fail
    with pytest.raises(RuntimeError, match='close failure'):
        async with case.app.router.lifespan_context(case.app):
            await case.app.state.startup_task
    case.main.dispose_db.assert_awaited_once()


async def test_shutdown_rejects_late_runtime_after_cancel(release_app):
    case = release_app
    cancelled, unblock = asyncio.Event(), asyncio.Event()
    async def wait():
        case.entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            await unblock.wait()
            return case.runtime
    case.owner.wait = wait
    context = case.app.router.lifespan_context(case.app)
    await context.__aenter__()
    await asyncio.wait_for(case.entered.wait(), 2)
    exiting = asyncio.create_task(context.__aexit__(None, None, None))
    try:
        await asyncio.wait_for(cancelled.wait(), 2)
        assert not case.app.state.ready and case.app.state.runtime is None
    finally:
        unblock.set()
        await asyncio.wait_for(exiting, 2)
    assert not case.app.state.ready and case.app.state.runtime is None
    assert case.closed.is_set()


async def test_lifespan_drives_real_initializer_with_local_external_fixtures(release_app, startup_case, monkeypatch):
    case = release_app
    owner = startup_case.create()
    monkeypatch.setattr(case.main, 'create_runtime_initializer', lambda _: owner)
    async with case.app.router.lifespan_context(case.app):
        await asyncio.wait_for(case.app.state.startup_task, 5)
        assert case.app.state.ready
        assert case.app.state.runtime.manifest == startup_case.manifest
        assert case.app.state.runtime_owner is owner
        assert startup_case.state.qdrant and startup_case.state.gradio
        assert not startup_case.state.qdrant[0].closed
        assert not startup_case.state.gradio[0].closed
    assert case.app.state.runtime is None
    assert all(client.closed for client in startup_case.state.qdrant)
    assert all(client.closed for client in startup_case.state.gradio)
