"""Explicit isolated PostgreSQL concurrency check; never uses production storage."""
import asyncio
from datetime import timedelta

from db.models import ChatMessage, ChatSession
from services.retention import expire_messages, clear_session_questions, prune_empty_sessions
from tests.integration.test_history_ownership import history_db as history_db, MESSAGE_A, MESSAGE_B, SESSION_A, SESSION_B, EMPTY_A
from tests.integration.test_retention import NOW


async def test_concurrent_expiry_skips_locked_batch_and_preserves_both_transactions(history_db):
    assert history_db.engine.dialect.name == 'postgresql', 'Requires isolated HISTORY_TEST_DATABASE_URL'
    async with history_db.factory() as session:
        for key in (MESSAGE_A, MESSAGE_B):
            row = await session.get(ChatMessage, key)
            row.created_at = NOW - timedelta(days=31)
        await session.commit()
    async with history_db.factory() as first, history_db.factory() as second:
        assert await expire_messages(first, now=NOW, limit=1, dry_run=False) == 1
        # First transaction still holds its delete/row lock. Second must skip it.
        assert await asyncio.wait_for(expire_messages(second, now=NOW, limit=1, dry_run=False), 5) == 1
        await second.commit()
        await first.commit()
    async with history_db.factory() as session:
        assert await session.get(ChatMessage, MESSAGE_A) is None
        assert await session.get(ChatMessage, MESSAGE_B) is None
        assert await expire_messages(session, now=NOW, dry_run=False) == 0


async def test_concurrent_question_cleanup_skips_locked_sessions(history_db):
    assert history_db.engine.dialect.name == 'postgresql', 'Requires isolated HISTORY_TEST_DATABASE_URL'
    async with history_db.factory() as first, history_db.factory() as second:
        assert await clear_session_questions(first, now=NOW, limit=1, dry_run=False) == 1
        assert await asyncio.wait_for(clear_session_questions(second, now=NOW, limit=1, dry_run=False), 5) == 1
        await second.commit()
        await first.commit()
    async with history_db.factory() as session:
        assert (await session.get(ChatSession, SESSION_A)).first_question is None
        assert (await session.get(ChatSession, SESSION_B)).first_question is None
        assert (await session.get(ChatSession, EMPTY_A)).first_question is not None


async def test_empty_cleanup_skips_session_with_concurrent_uncommitted_message(history_db):
    assert history_db.engine.dialect.name == 'postgresql', 'Requires isolated HISTORY_TEST_DATABASE_URL'
    async with history_db.factory() as writer, history_db.factory() as cleaner:
        writer.add(ChatMessage(id='retention-concurrent-insert', session_id=EMPTY_A,
                               question='Concurrent request', answer='', status='pending', created_at=NOW))
        await writer.flush()  # FK check holds a key-share lock on the parent session.
        assert await asyncio.wait_for(prune_empty_sessions(cleaner, now=NOW, dry_run=False), 5) == 0
        await cleaner.rollback()
        await writer.commit()
    async with history_db.factory() as session:
        assert await session.get(ChatSession, EMPTY_A) is not None
        assert await session.get(ChatMessage, 'retention-concurrent-insert') is not None
        assert await prune_empty_sessions(session, now=NOW, dry_run=False) == 0


async def test_insertion_finishes_after_empty_cleanup_rolls_back(history_db):
    assert history_db.engine.dialect.name == 'postgresql', 'Requires isolated HISTORY_TEST_DATABASE_URL'
    async with history_db.factory() as cleaner, history_db.factory() as writer:
        assert await prune_empty_sessions(cleaner, now=NOW, dry_run=False) == 1
        writer.add(ChatMessage(id='retention-insert-after-rollback', session_id=EMPTY_A,
                               question='New request', answer='', status='pending', created_at=NOW))
        insertion = asyncio.create_task(writer.flush())
        try:
            done, _ = await asyncio.wait([insertion], timeout=0.1)
            assert not done
            await cleaner.rollback()
            await asyncio.wait_for(insertion, 5)
            await writer.commit()
        finally:
            await cleaner.rollback()
            if not insertion.done():
                insertion.cancel()
            await asyncio.gather(insertion, return_exceptions=True)
    async with history_db.factory() as session:
        assert await session.get(ChatSession, EMPTY_A) is not None
        assert await session.get(ChatMessage, 'retention-insert-after-rollback') is not None
