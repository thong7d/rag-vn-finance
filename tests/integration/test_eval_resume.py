"""Attempt reservations survive interruption and prevent silent budget resets."""
import asyncio
import json

import pytest

from rag_release.eval_resume import resume_retrieval
from rag_release.manifest import canonical_hash
from tests.integration.test_retrieval_eval_runner import case, inline
from tests.integration.test_release_retriever import adapter as adapter
from tests.integration.test_release_retriever import resource_source as resource_source


def cases():
    return [case(), {**case(), 'qa_id': canonical_hash('second'), 'question': 'VNM'}]


async def test_resume_reuses_completed_case_and_charges_interrupted_attempt(adapter, tmp_path, monkeypatch):
    original = type(adapter.value).retrieve
    questions = []

    async def interrupt(*args, **kwargs):
        questions.append(args[1])
        if len(questions) == 2:
            raise asyncio.CancelledError()
        return await original(*args, **kwargs)

    monkeypatch.setattr(type(adapter.value), 'retrieve', interrupt)
    path = tmp_path / 'checkpoint.json'
    with pytest.raises(asyncio.CancelledError):
        await resume_retrieval(adapter.value, cases(), run_sync=inline, checkpoint=path,
                               max_attempts=3, deadline_seconds=5)
    report = await resume_retrieval(adapter.value, cases(), run_sync=inline, checkpoint=path,
                                    max_attempts=3, deadline_seconds=5)
    assert questions == ['HPG', 'VNM', 'VNM']
    assert report['complete'] and report['attempts_reserved'] == 3
    assert len(report['cases']) == 2
    again = await resume_retrieval(adapter.value, cases(), run_sync=inline, checkpoint=path,
                                   max_attempts=3, deadline_seconds=5)
    assert again == report and len(questions) == 3
    assert 'question' not in path.read_text()


async def test_deadline_consumes_attempt_and_resume_cannot_reset_budget(adapter, tmp_path, monkeypatch):
    calls = []

    async def blocked(*args, **kwargs):
        calls.append(1)
        await asyncio.Event().wait()

    monkeypatch.setattr(type(adapter.value), 'retrieve', blocked)
    path = tmp_path / 'checkpoint.json'
    with pytest.raises(TimeoutError):
        await resume_retrieval(adapter.value, [case()], run_sync=inline, checkpoint=path,
                               max_attempts=1, deadline_seconds=.02)
    with pytest.raises(ValueError, match='budget exhausted'):
        await resume_retrieval(adapter.value, [case()], run_sync=inline, checkpoint=path,
                               max_attempts=1, deadline_seconds=5)
    assert len(calls) == 1


@pytest.mark.parametrize('change', ['input', 'budget', 'corrupt'])
async def test_resume_refuses_different_run_or_corruption_before_provider(adapter, tmp_path, change):
    path = tmp_path / 'checkpoint.json'
    await resume_retrieval(adapter.value, [case()], run_sync=inline, checkpoint=path,
                           max_attempts=2, deadline_seconds=5)
    calls = len(adapter.calls)
    rows, budget = [case()], 2
    if change == 'input':
        rows[0]['question'] = 'changed'
    elif change == 'budget':
        budget = 3
    else:
        path.write_text('{bad json')
    with pytest.raises(ValueError):
        await resume_retrieval(adapter.value, rows, run_sync=inline, checkpoint=path,
                               max_attempts=budget, deadline_seconds=5)
    assert len(adapter.calls) == calls


async def test_failed_case_is_recorded_and_not_automatically_retried(adapter, tmp_path, monkeypatch):
    calls = []

    async def fail(*args, **kwargs):
        calls.append(1)
        raise RuntimeError('private')

    monkeypatch.setattr(type(adapter.value), 'retrieve', fail)
    path = tmp_path / 'checkpoint.json'
    for _ in range(2):
        report = await resume_retrieval(adapter.value, [case()], run_sync=inline, checkpoint=path,
                                        max_attempts=2, deadline_seconds=5)
        assert not report['complete'] and report['metrics'] is None
    assert len(calls) == 1 and 'private' not in path.read_text()


async def test_second_writer_is_refused_while_first_runs(adapter, tmp_path, monkeypatch):
    started = asyncio.Event()

    async def blocked(*args, **kwargs):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(type(adapter.value), 'retrieve', blocked)
    path = tmp_path / 'checkpoint.json'
    task = asyncio.create_task(resume_retrieval(
        adapter.value, [case()], run_sync=inline, checkpoint=path, max_attempts=2, deadline_seconds=5))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        with pytest.raises(ValueError, match='busy'):
            await resume_retrieval(adapter.value, [case()], run_sync=inline, checkpoint=path,
                                   max_attempts=2, deadline_seconds=5)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert json.loads(path.read_bytes())


async def test_failed_reservation_write_prevents_provider_call(adapter, tmp_path, monkeypatch):
    import rag_release.eval_resume as resume_module

    def fail(*args):
        raise OSError('simulated fsync failure')

    monkeypatch.setattr(resume_module, '_save', fail)
    with pytest.raises(OSError):
        await resume_retrieval(adapter.value, [case()], run_sync=inline,
                               checkpoint=tmp_path / 'checkpoint.json', max_attempts=1, deadline_seconds=5)
    assert not adapter.calls


async def test_changed_sparse_dependency_refuses_resume_before_provider(adapter, tmp_path, monkeypatch):
    import rag_release.eval_runner as runner
    from pathlib import Path

    path = tmp_path / 'checkpoint.json'
    await resume_retrieval(adapter.value, [case()], run_sync=inline, checkpoint=path,
                           max_attempts=1, deadline_seconds=5)
    calls = len(adapter.calls)
    original = runner.file_sha256
    monkeypatch.setattr(runner, 'file_sha256', lambda p: '0' * 64
                        if Path(p).name == 'sparse.py' else original(p))
    with pytest.raises(ValueError, match='binding'):
        await resume_retrieval(adapter.value, [case()], run_sync=inline, checkpoint=path,
                               max_attempts=1, deadline_seconds=5)
    assert len(adapter.calls) == calls


async def test_degraded_case_is_reused_without_an_automatic_retry(adapter, tmp_path):
    adapter.client.fail = True
    path = tmp_path / 'checkpoint.json'
    first = await resume_retrieval(adapter.value, [case()], run_sync=inline, checkpoint=path,
                                   max_attempts=2, deadline_seconds=5)
    adapter.client.fail = False
    second = await resume_retrieval(adapter.value, [case()], run_sync=inline, checkpoint=path,
                                    max_attempts=2, deadline_seconds=5)
    assert first == second
    assert not second['gate_eligible'] and second['attempts_reserved'] == 1
    assert not adapter.calls
