"""Retention orchestration uses real transactions and defaults to read-only previews."""
from datetime import timedelta
import asyncio

import pytest

from db.models import ChatMessage, ChatSession
from services.retention_job import run_retention
from tests.integration.test_history_ownership import history_db as history_db, MESSAGE_A, MESSAGE_B, SESSION_A, EMPTY_A, SESSION_B
from tests.integration.test_retention import NOW


async def test_job_defaults_dry_run_and_applies_explicitly(history_db):
    async with history_db.factory() as session:
        row = await session.get(ChatMessage, MESSAGE_A)
        row.created_at = NOW-timedelta(days=31)
        await session.commit()
    preview = await run_retention(history_db.factory, now=NOW)
    assert preview['dry_run'] and preview['batches'] == 1
    async with history_db.factory() as session:
        assert await session.get(ChatMessage, MESSAGE_A) is not None
        assert await session.get(ChatSession, EMPTY_A) is not None
    applied = await run_retention(history_db.factory, now=NOW, apply=True, batch_size=1, max_batches=10)
    assert applied == {'dry_run':False, 'batches':3, 'messages':1, 'questions':2, 'sessions':2}
    async with history_db.factory() as session:
        assert await session.get(ChatMessage, MESSAGE_A) is None
        assert await session.get(ChatSession, EMPTY_A) is None


async def test_job_failure_rolls_back_current_batch(history_db, monkeypatch):
    from services import retention_job
    async def fail(*_, **__):
        raise RuntimeError('Injected cleanup failure')
    monkeypatch.setattr(retention_job, 'prune_empty_sessions', fail)
    with pytest.raises(RuntimeError, match='Injected'):
        await run_retention(history_db.factory, now=NOW, apply=True)
    async with history_db.factory() as session:
        assert (await session.get(ChatSession, SESSION_A)).first_question is not None


async def test_job_deadline_rolls_back_completed_steps_of_current_batch(history_db, monkeypatch):
    from services import retention_job
    entered = asyncio.Event()
    async def block(*_, **__):
        entered.set()
        await asyncio.Event().wait()
    monkeypatch.setattr(retention_job, 'prune_empty_sessions', block)
    task = asyncio.create_task(run_retention(history_db.factory, now=NOW, apply=True, timeout_seconds=1))
    await asyncio.wait_for(entered.wait(), 1)
    with pytest.raises(TimeoutError):
        await task
    async with history_db.factory() as session:
        assert (await session.get(ChatSession, SESSION_A)).first_question is not None


@pytest.mark.parametrize('overrides', [{'batch_size':0}, {'max_batches':0}, {'max_batches':True},
                                     {'timeout_seconds':float('nan')}, {'apply':'yes'},
                                     {'batch_size':1001}, {'batch_size':True}, {'batch_size':1.5},
                                     {'max_batches':1001}, {'max_batches':1.5},
                                     {'timeout_seconds':0}, {'timeout_seconds':301},
                                     {'timeout_seconds':True}, {'timeout_seconds':float('inf')},
                                     {'timeout_seconds':'30'}, {'apply':1}])
async def test_job_invalid_bounds_precede_database(overrides):
    def forbidden():
        pytest.fail('Database must not open')
    with pytest.raises(ValueError):
        await run_retention(forbidden, **overrides)


async def test_job_accepts_upper_bounds_without_repeating_dry_run(history_db):
    result = await run_retention(history_db.factory, now=NOW, batch_size=1000,
                                 max_batches=1000, timeout_seconds=300)
    assert result['dry_run'] and result['batches'] == 1


async def test_cycles_use_fresh_sessions_and_one_fixed_cutoff(history_db, monkeypatch):
    from services import retention_job
    calls = []
    for name in ('expire_messages', 'clear_session_questions', 'prune_empty_sessions'):
        original = getattr(retention_job, name)
        async def observe(session, *, now, limit, dry_run, operation=original):
            calls.append((session, now))
            return await operation(session, now=now, limit=limit, dry_run=dry_run)
        monkeypatch.setattr(retention_job, name, observe)
    result = await run_retention(history_db.factory, now=NOW, apply=True, batch_size=1, max_batches=3)
    assert result['batches'] == 3 and len(calls) == 9
    assert all(now == NOW for _, now in calls)
    assert all(calls[start][0] is calls[start+1][0] is calls[start+2][0] for start in (0,3,6))
    assert len({id(calls[start][0]) for start in (0,3,6)}) == 3


async def test_job_stops_at_batch_limit_without_claiming_global_exhaustion(history_db):
    result = await run_retention(history_db.factory, now=NOW, apply=True, batch_size=1, max_batches=1)
    assert result['batches'] == 1 and result['questions'] == 1
    async with history_db.factory() as session:
        assert (await session.get(ChatSession, SESSION_B)).first_question is not None


async def test_later_failure_preserves_first_commit_and_rolls_back_second_cycle(history_db, monkeypatch):
    from services import retention_job
    async with history_db.factory() as session:
        for key in (MESSAGE_A, MESSAGE_B):
            row = await session.get(ChatMessage, key)
            row.created_at = NOW-timedelta(days=31)
        await session.commit()
    original = retention_job.prune_empty_sessions
    calls = []
    async def fail_second(*args, **kwargs):
        calls.append(kwargs['now'])
        if len(calls) == 2:
            raise RuntimeError('Second cycle failure')
        return await original(*args, **kwargs)
    monkeypatch.setattr(retention_job, 'prune_empty_sessions', fail_second)
    with pytest.raises(RuntimeError, match='Second cycle'):
        await run_retention(history_db.factory, now=NOW, apply=True, batch_size=1)
    assert calls == [NOW, NOW]
    async with history_db.factory() as session:
        assert await session.get(ChatMessage, MESSAGE_A) is None
        assert await session.get(ChatSession, SESSION_A) is None
        assert await session.get(ChatMessage, MESSAGE_B) is not None
        assert (await session.get(ChatSession, SESSION_B)).first_question is not None
