"""Retention predicates use real SQL/FK transactions and protect legacy history."""
from datetime import datetime, timedelta, timezone
import pytest

from sqlalchemy import select

from db.models import ChatMessage, ChatSession, UserFeedback
from services.retention import expire_messages, clear_session_questions, prune_empty_sessions
from tests.integration.test_history_ownership import (
    history_db as history_db, MESSAGE_A, MESSAGE_B, LEGACY_MESSAGE_A, OWNER_A,
    SESSION_A, SESSION_B, EMPTY_A, LEGACY_A,
)

NOW = datetime(2026, 11, 24, tzinfo=timezone.utc)


async def test_empty_session_cleanup_drains_bounded_batches(history_db):
    async with history_db.factory() as session:
        for key in ('empty-batch-one', 'empty-batch-two'):
            session.add(ChatSession(id=key, user_id=OWNER_A, owner_verified=True,
                                    created_at=NOW-timedelta(days=31), updated_at=NOW-timedelta(days=31)))
        await session.commit()
    for expected in (1, 1, 1, 0):
        async with history_db.factory() as session:
            assert await prune_empty_sessions(session, now=NOW, limit=1, dry_run=False) == expected
            await session.commit()


async def test_only_inactive_verified_empty_sessions_are_pruned(history_db):
    async with history_db.factory() as session:
        legacy = await session.get(ChatSession, LEGACY_A)
        session.add(ChatSession(id='empty-legacy-retention', user_id=OWNER_A, owner_verified=False,
                               created_at=legacy.created_at, updated_at=legacy.updated_at))
        session.add(ChatSession(id='empty-recent-retention', user_id=OWNER_A, owner_verified=True,
                               created_at=NOW, updated_at=NOW-timedelta(days=30)))
        await session.commit()
    async with history_db.factory() as session:
        assert await prune_empty_sessions(session, now=NOW) == 1
        assert await session.get(ChatSession, EMPTY_A) is not None
        assert await prune_empty_sessions(session, now=NOW, dry_run=False) == 1
        await session.rollback()
    async with history_db.factory() as session:
        assert await session.get(ChatSession, EMPTY_A) is not None
        assert await prune_empty_sessions(session, now=NOW, dry_run=False) == 1
        await session.commit()
    async with history_db.factory() as session:
        assert await session.get(ChatSession, EMPTY_A) is None
        for key in (SESSION_A, LEGACY_A, 'empty-legacy-retention', 'empty-recent-retention'):
            assert await session.get(ChatSession, key) is not None
        assert await prune_empty_sessions(session, now=NOW, dry_run=False) == 0


async def test_expired_first_questions_clear_without_refreshing_session_or_legacy(history_db):
    async with history_db.factory() as session:
        recent = await session.get(ChatSession, SESSION_B)
        recent.created_at = NOW - timedelta(days=30)
        await session.commit()
        updated = (await session.get(ChatSession, SESSION_A)).updated_at
        legacy = (await session.get(ChatSession, LEGACY_A)).first_question
    async with history_db.factory() as session:
        assert await clear_session_questions(session, now=NOW) == 2
        assert (await session.get(ChatSession, SESSION_A)).first_question is not None
        await session.rollback()
    async with history_db.factory() as session:
        assert await clear_session_questions(session, now=NOW, limit=1, dry_run=False) == 1
        await session.rollback()
    async with history_db.factory() as session:
        assert (await session.get(ChatSession, SESSION_A)).first_question is not None
    for expected in (1, 1, 0):
        async with history_db.factory() as session:
            assert await clear_session_questions(session, now=NOW, limit=1, dry_run=False) == expected
            await session.commit()
    async with history_db.factory() as session:
        row = await session.get(ChatSession, SESSION_A)
        assert row.first_question is None and row.updated_at == updated
        assert (await session.get(ChatSession, EMPTY_A)).first_question is None
        assert (await session.get(ChatSession, LEGACY_A)).first_question == legacy
        assert (await session.get(ChatSession, SESSION_B)).first_question is not None
        assert await session.get(ChatMessage, MESSAGE_A) is not None


@pytest.mark.parametrize('operation', [expire_messages, clear_session_questions, prune_empty_sessions])
async def test_dry_run_does_not_autoflush_pending_changes(history_db, operation):
    from sqlalchemy import event
    writes = []
    def record(_conn, _cursor, statement, *_):
        if statement.lstrip().upper().startswith(('INSERT', 'UPDATE', 'DELETE')):
            writes.append(statement)
    event.listen(history_db.engine.sync_engine, 'before_cursor_execute', record)
    try:
        async with history_db.factory() as session:
            row = await session.get(ChatMessage, MESSAGE_A)
            row.answer = 'Pending uncommitted replacement'
            await operation(session, now=NOW)
            assert writes == []
            await session.rollback()
    finally:
        event.remove(history_db.engine.sync_engine, 'before_cursor_execute', record)


@pytest.mark.parametrize('overrides', [
    {'now': NOW.replace(tzinfo=None)}, {'limit': 0}, {'limit': 1001},
    {'limit': True}, {'limit': 1.5}, {'dry_run': 'false'},
])
@pytest.mark.parametrize('operation', [expire_messages, clear_session_questions, prune_empty_sessions])
async def test_invalid_retention_arguments_cannot_issue_sql(history_db, overrides, operation):
    from sqlalchemy import event
    statements = []
    def record(*args):
        statements.append(args[2])
    event.listen(history_db.engine.sync_engine, 'before_cursor_execute', record)
    try:
        async with history_db.factory() as session:
            with pytest.raises(ValueError):
                await operation(session, **{'now': NOW, **overrides})
        assert statements == []
    finally:
        event.remove(history_db.engine.sync_engine, 'before_cursor_execute', record)


async def test_message_expiration_is_bounded_and_repeatable(history_db):
    async with history_db.factory() as session:
        for key in (MESSAGE_A, MESSAGE_B):
            row = await session.get(ChatMessage, key)
            row.created_at = NOW - timedelta(days=31)
        await session.commit()
    for expected in (1, 1, 0):
        async with history_db.factory() as session:
            assert await expire_messages(session, now=NOW, limit=1, dry_run=False) == expected
            await session.commit()


@pytest.mark.parametrize('status,created_days,completed_days,eligible', [
    ('pending', 40, None, False), ('succeeded', 30, None, False),
    ('succeeded', 31, 30, False), ('succeeded', 40, 1, False),
    ('failed', 31, 31, True), ('cancelled', 31, None, True),
])
async def test_terminal_and_cutoff_boundaries(history_db, status, created_days, completed_days, eligible):
    async with history_db.factory() as session:
        row = await session.get(ChatMessage, MESSAGE_A)
        row.status = status
        row.created_at = NOW - timedelta(days=created_days)
        row.completed_at = NOW - timedelta(days=completed_days) if completed_days else None
        await session.commit()
    async with history_db.factory() as session:
        assert await expire_messages(session, now=NOW, dry_run=False) == int(eligible)
        await session.commit()
    async with history_db.factory() as session:
        assert (await session.get(ChatMessage, MESSAGE_A) is None) == eligible


async def test_expiration_dry_run_and_rollback_preserve_data(history_db):
    async with history_db.factory() as session:
        for key in (MESSAGE_A, LEGACY_MESSAGE_A):
            row = await session.get(ChatMessage, key)
            row.created_at = NOW - timedelta(days=31)
        session.add(UserFeedback(id='retention-feedback', message_id=MESSAGE_A, user_id=OWNER_A, vote='up'))
        await session.commit()
    async with history_db.factory() as session:
        assert await expire_messages(session, now=NOW) == 1
        assert await session.get(ChatMessage, MESSAGE_A) is not None
        assert await expire_messages(session, now=NOW, dry_run=False) == 1
        await session.rollback()
    async with history_db.factory() as session:
        assert await session.get(ChatMessage, MESSAGE_A) is not None
        assert await expire_messages(session, now=NOW, dry_run=False) == 1
        await session.commit()
    async with history_db.factory() as session:
        assert await session.get(ChatMessage, MESSAGE_A) is None
        assert await session.get(ChatMessage, LEGACY_MESSAGE_A) is not None
        assert (await session.execute(select(UserFeedback))).scalars().all() == []
        assert await expire_messages(session, now=NOW, dry_run=False) == 0
