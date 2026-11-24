"""ASGI requests retain one verified release across admission and persistence."""
import importlib
import asyncio
import threading

import httpx
import pytest
from sqlalchemy import select

from core import budgets
from db.models import ChatMessage
from tests.integration.test_release_retriever import adapter as adapter
from tests.integration.test_release_runtime import runtime_case as runtime_case
from tests.integration.test_verified_sparse_resource import resource_source as resource_source
from tests.integration.test_request_lifecycle import (
    QUESTION, SESSION_ID, drive_ask, parse_frame, request_app as request_app,
)


@pytest.mark.parametrize('phase', ['admission', 'persistence'])
async def test_request_captures_release_before_any_admission_await(
    request_app, runtime_case, monkeypatch, phase,
):
    app, runtime = request_app.app, runtime_case.value
    app.state.runtime = runtime
    app.state.release_id = 'stale-independent-pointer'
    ask = importlib.import_module('routers.ask')
    if phase == 'admission':
        acquire = app.state.admission.acquire
        async def swap(*args):
            app.state.runtime = object()
            return await acquire(*args)
        monkeypatch.setattr(app.state.admission, 'acquire', swap)
    else:
        begin = ask.begin_request
        async def swap(**kwargs):
            app.state.runtime = object()
            await begin(**kwargs)
        monkeypatch.setattr(ask, 'begin_request', swap)
    monkeypatch.setattr(budgets, 'request_token_reservation',
                        lambda **_: pytest.fail('Legacy reservation consulted'))
    monkeypatch.setattr(ask, 'stream_answer',
                        lambda *_args, **_kwargs: pytest.fail('Legacy generation consulted'))
    for name in ('dense_retrieve', 'sparse_retrieve', 'fuse_and_rerank'):
        monkeypatch.setattr(ask.retrieval_service, name,
                            lambda *_: pytest.fail('Legacy retrieval consulted'))
    result = await drive_ask(request_app)
    assert result['status'] == 200
    assert result['accepted_snapshot']['release_id'] == runtime.release_id
    assert request_app.state['provider_snapshots'][0]['release_id'] == runtime.release_id
    assert result['done_snapshots'][0]['status'] == 'succeeded'
    for event, payload in result['events']:
        if event in ('meta', 'done'):
            assert payload['release_id'] == runtime.release_id
        elif event == 'sources':
            assert payload['sources']
            assert all(source['release_id'] == runtime.release_id for source in payload['sources'])
    async with request_app.factory() as session:
        row = (await session.execute(select(ChatMessage))).scalar_one()
        assert row.reserved_tokens == runtime.token_reservation(decompose=False)


async def test_release_decomposition_and_reservation_use_the_same_plan(request_app, runtime_case, monkeypatch):
    from services.release_runtime import ReleaseRuntime
    runtime = runtime_case.value
    request_app.app.state.runtime = runtime
    seen = []
    def decompose(self, question):
        seen.append((self, question))
        return [question]
    monkeypatch.setattr(ReleaseRuntime, 'decompose_query', decompose)
    monkeypatch.setattr(importlib.import_module('routers.ask'), 'decompose_query',
                        lambda *_: pytest.fail('Legacy decomposition consulted'))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=request_app.app),
                                base_url='http://testserver') as client:
        assert (await client.post('/api/identity')).status_code == 200
        response = await client.post('/api/ask', json={
            'question': QUESTION, 'session_id': SESSION_ID, 'decompose': True,
        })
    events = [parse_frame(frame) for frame in response.text.strip().split('\n\n')]
    assert response.status_code == 200 and events[-1][0] == 'done'
    assert seen == [(runtime, QUESTION)]
    async with request_app.factory() as session:
        row = (await session.execute(select(ChatMessage))).scalar_one()
        assert row.reserved_tokens == runtime.token_reservation(decompose=True)


async def test_invalid_runtime_fails_before_persistence(request_app):
    request_app.app.state.runtime = object()
    result = await drive_ask(request_app)
    assert result['status'] == 503
    assert await request_app.snapshot() is None
    assert request_app.state['provider_snapshots'] == []


async def test_configured_release_without_runtime_cannot_fall_back(request_app):
    request_app.app.state.retrieval_mode = 'release'
    request_app.app.state.runtime = None
    result = await drive_ask(request_app)
    assert result['status'] == 503
    assert await request_app.snapshot() is None
    assert request_app.state['provider_snapshots'] == []


async def test_release_disconnect_closes_provider_and_records_cancelled(request_app, runtime_case):
    request_app.app.state.runtime = runtime_case.value
    request_app.state['mode'] = 'cancel'
    result = await drive_ask(request_app, disconnect_after_token=True)
    assert result['status'] == 200
    assert any(event == 'token' for event, _ in result['events'])
    assert not any(event == 'done' for event, _ in result['events'])
    assert (await request_app.snapshot())['status'] == 'cancelled'
    assert request_app.state['streams'] and all(stream.closed for stream in request_app.state['streams'])
    assert not request_app.app.state.cleanup_tasks


async def test_empty_release_retrieval_cannot_open_provider(request_app, runtime_case, monkeypatch):
    from rag_release.serving_retrieval import RetrievalResult
    from services.release_runtime import ReleaseRuntime
    request_app.app.state.runtime = runtime_case.value
    async def retrieve(*_, **__):
        return RetrievalResult(sources=(), degraded=('dense', 'sparse'))
    monkeypatch.setattr(ReleaseRuntime, 'retrieve', retrieve)
    result = await drive_ask(request_app)
    assert result['events'][-1] == ('error', {
        'code': 'RETRIEVAL_UNAVAILABLE', 'message': 'The answer could not be completed.',
    })
    assert request_app.state['provider_snapshots'] == []
    assert (await request_app.snapshot())['status'] == 'failed'


@pytest.mark.parametrize('when', ['before_start', 'during_wait'])
async def test_cancelled_retained_drain_keeps_slot_until_real_worker_finishes(request_app, runtime_case, monkeypatch, when):
    from rag_release.serving_retrieval import RetrievalResult
    from services.release_runtime import ReleaseRuntime
    from tests.integration.test_request_limits import HeldASGIRequest
    app = request_app.app
    app.state.runtime = runtime_case.value
    entered, release = threading.Event(), threading.Event()
    def work():
        entered.set()
        assert release.wait(timeout=5)
        return RetrievalResult(sources=(), degraded=())
    async def retrieve(self, question, queries, *, run_sync):
        return await run_sync(work)
    monkeypatch.setattr(ReleaseRuntime, 'retrieve', retrieve)
    if when == 'before_start':
        create_task = asyncio.create_task
        cancelled = []
        def cancel_first_drain(coro, **kwargs):
            task = create_task(coro, **kwargs)
            if kwargs.get('name', '').startswith('drain-') and not cancelled:
                cancelled.append(task)
                task.cancel()
            return task
        monkeypatch.setattr(asyncio, 'create_task', cancel_first_drain)
    held = None
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://testserver') as client:
            assert (await client.post('/api/identity')).status_code == 200
            request = client.build_request('POST', '/api/ask', json={
                'question': QUESTION, 'session_id': SESSION_ID,
            })
            held = await HeldASGIRequest(app, request).start()
            assert await asyncio.to_thread(entered.wait, 2)
            await held.close()
        assert len(app.state.cleanup_tasks) == 1
        drain = next(iter(app.state.cleanup_tasks))
        await asyncio.sleep(0)  # Let the retained drain enter its protected wait.
        if when == 'during_wait':
            drain.cancel()
        await asyncio.sleep(0)
        assert not drain.done() and app.state.admission._active == 1
        assert drain in app.state.cleanup_tasks
        release.set()
        await asyncio.wait_for(asyncio.gather(drain, return_exceptions=True), 2)
        assert app.state.admission._active == 0
        assert not app.state.cleanup_tasks
    finally:
        release.set()
        if held is not None:
            await held.close()
        await asyncio.gather(*tuple(app.state.cleanup_tasks), return_exceptions=True)
