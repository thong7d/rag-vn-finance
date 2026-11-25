"""Runtime pool capacity and physical disposal on isolated PostgreSQL."""
import asyncio
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.exc import TimeoutError as PoolTimeout

import db.engine as database
from tests.integration.test_history_ownership import history_db as history_db


async def test_runtime_pool_capacity_and_disposal_close_real_connections(history_db, monkeypatch):
    assert history_db.engine.dialect.name == 'postgresql'
    assert history_db.engine.url.database == 'finance_test'
    monkeypatch.setattr(database, 'engine', None)
    monkeypatch.setattr(database, 'AsyncSessionLocal', None)
    monkeypatch.setattr(database, 'get_settings', lambda: SimpleNamespace(
        async_database_url=history_db.engine.url, database_ssl=False))
    connections, pids = [], []
    try:
        assert database.init_db()
        owned = database.engine
        assert database.init_db() and database.engine is owned
        for _ in range(5):
            connection = await owned.connect()
            connections.append(connection)
            pids.append(await connection.scalar(text('SELECT pg_backend_pid()')))
        assert len(set(pids)) == 5
        with pytest.raises(PoolTimeout):
            await asyncio.wait_for(owned.connect(), 5)
        for connection in connections:
            await connection.close()
        connections.clear()
        await database.dispose_db()
        assert not database.is_db_enabled()
        assert all(type(pid) is int for pid in pids)
        async with history_db.engine.connect() as observer:
            remaining = await observer.scalar(text(
                'SELECT count(*) FROM pg_stat_activity WHERE pid IN (' + ','.join(map(str,pids)) + ')'))
            assert remaining == 0
    finally:
        for connection in connections:
            await connection.close()
        await database.dispose_db()
