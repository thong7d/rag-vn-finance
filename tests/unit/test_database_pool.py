"""Runtime pool ownership, bounded connections and sanitized initialization."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import db.engine as database


@pytest.fixture
def pool_case(monkeypatch):
    monkeypatch.setattr(database, 'engine', None)
    monkeypatch.setattr(database, 'AsyncSessionLocal', None)
    monkeypatch.setattr(database, '_retiring_pools', {})
    monkeypatch.setattr(database, 'get_settings', lambda: SimpleNamespace(
        async_database_url='postgresql+asyncpg://user:private-password@db.invalid/test', database_ssl=False))
    calls = []
    engine = SimpleNamespace(dispose=AsyncMock())
    def create(*args, **kwargs):
        calls.append(kwargs)
        return engine
    monkeypatch.setattr(database, 'create_async_engine', create)
    monkeypatch.setattr(database, 'async_sessionmaker', lambda **_: object())
    return SimpleNamespace(calls=calls, engine=engine)


def test_pool_is_bounded_and_initialization_reuses_owned_engine(pool_case):
    assert database.init_db() and database.init_db()
    assert len(pool_case.calls) == 1
    assert pool_case.calls[0]['pool_size'] == 5 and pool_case.calls[0]['max_overflow'] == 0
    assert pool_case.calls[0]['pool_timeout'] == 3 and pool_case.calls[0]['hide_parameters']


def test_initialization_failure_redacts_database_details(pool_case, monkeypatch, caplog):
    def fail(*_, **__):
        raise ValueError('postgresql://user:private-password@db.invalid/test')
    monkeypatch.setattr(database, 'create_async_engine', fail)
    assert not database.init_db()
    assert 'private-password' not in caplog.text and 'db.invalid' not in caplog.text
    assert 'ValueError' in caplog.text


async def test_disposal_detaches_old_factory_before_waiting(pool_case):
    assert database.init_db()
    entered, release = asyncio.Event(), asyncio.Event()
    async def dispose():
        entered.set()
        await release.wait()
    pool_case.engine.dispose = dispose
    task = asyncio.create_task(database.dispose_db())
    try:
        await asyncio.wait_for(entered.wait(), 1)
        assert not database.is_db_enabled()
        assert database.engine is None and database.AsyncSessionLocal is None
    finally:
        release.set()
        await task


async def test_failed_disposal_can_retry_retired_pool(pool_case):
    pool_case.engine.dispose.side_effect = [RuntimeError('Close failure'), None]
    assert database.init_db()
    with pytest.raises(RuntimeError):
        await database.dispose_db()
    await database.dispose_db()
    assert pool_case.engine.dispose.await_count == 2


async def test_cancelled_disposal_retains_cleanup_until_it_finishes(pool_case):
    assert database.init_db()
    entered, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def dispose():
        entered.set()
        await release.wait()
        closed.set()
    pool_case.engine.dispose = dispose
    task = asyncio.create_task(database.dispose_db())
    try:
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        outcomes = await asyncio.gather(task, return_exceptions=True)
    assert closed.is_set()
    assert isinstance(outcomes[0], asyncio.CancelledError)


async def test_concurrent_disposal_retries_each_retired_pool_once(pool_case):
    release = asyncio.Event()
    first = SimpleNamespace(dispose=AsyncMock())
    second = SimpleNamespace(dispose=AsyncMock())
    async def first_close():
        await release.wait()
    async def failed_close():
        raise RuntimeError('Initial close failed')
    first_task = asyncio.create_task(first_close())
    failed_task = asyncio.create_task(failed_close())
    await asyncio.gather(failed_task, return_exceptions=True)
    database._retiring_pools.update({id(first):(first, first_task), id(second):(second, failed_task)})
    callers = [asyncio.create_task(database.dispose_db()) for _ in range(2)]
    try:
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(*callers)
        assert second.dispose.await_count == 1
        assert database._retiring_pools == {}
    finally:
        release.set()
        await asyncio.gather(first_task, *callers, return_exceptions=True)


async def test_old_disposal_preserves_replacement_and_yields_no_retired_session(pool_case, monkeypatch):
    assert database.init_db()
    entered, release = asyncio.Event(), asyncio.Event()
    async def dispose():
        entered.set()
        await release.wait()
    pool_case.engine.dispose = dispose
    task = asyncio.create_task(database.dispose_db())
    replacement = SimpleNamespace(dispose=AsyncMock())
    try:
        await asyncio.wait_for(entered.wait(), 1)
        iterator = database.get_db()
        assert await anext(iterator) is None
        await iterator.aclose()
        monkeypatch.setattr(database, 'create_async_engine', lambda *_, **__: replacement)
        assert database.init_db()
        factory = database.AsyncSessionLocal
        release.set()
        await task
        assert database.engine is replacement and database.AsyncSessionLocal is factory
        replacement.dispose.assert_not_awaited()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await database.dispose_db()
