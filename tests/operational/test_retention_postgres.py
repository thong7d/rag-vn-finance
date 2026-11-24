"""Explicit isolated PostgreSQL concurrency check; never uses production storage."""
import asyncio
from datetime import timedelta

from db.models import ChatMessage, ChatSession
from services.retention import expire_messages, clear_session_questions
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
