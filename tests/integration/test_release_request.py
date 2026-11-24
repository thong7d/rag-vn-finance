"""ASGI requests retain one verified release across admission and persistence."""
import importlib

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
