"""Bounded terminal-message expiry; caller owns commit/rollback and scheduling."""
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, or_, select, update

from db.models import ChatMessage, ChatSession


def _cutoff(now, limit, dry_run):
    if (not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None
            or type(limit) is not int or not 1 <= limit <= 1000 or type(dry_run) is not bool):
        raise ValueError('Retention requires aware time, bounded batch and explicit dry-run flag')
    return now.astimezone(timezone.utc) - timedelta(days=30)


async def expire_messages(session, *, now: datetime, limit: int = 500, dry_run: bool = True) -> int:
    cutoff = _cutoff(now, limit, dry_run)
    owned = select(ChatSession.id).where(ChatSession.owner_verified.is_(True))
    eligible = (
        ChatMessage.session_id.in_(owned),
        ChatMessage.status.in_(('succeeded', 'failed', 'cancelled')),
        ChatMessage.created_at < cutoff,
        or_(ChatMessage.completed_at.is_(None), ChatMessage.completed_at < cutoff),
    )
    query = select(ChatMessage.id).where(*eligible).order_by(ChatMessage.created_at, ChatMessage.id).limit(limit)
    if not dry_run:
        query = query.with_for_update(skip_locked=True)
    with session.no_autoflush:
        ids = (await session.execute(query)).scalars().all()
    if dry_run or not ids:
        return len(ids)
    result = await session.execute(delete(ChatMessage).where(ChatMessage.id.in_(ids), *eligible))
    return result.rowcount


async def clear_session_questions(session, *, now: datetime, limit: int = 500, dry_run: bool = True) -> int:
    cutoff = _cutoff(now, limit, dry_run)
    eligible = (ChatSession.owner_verified.is_(True), ChatSession.created_at < cutoff,
                ChatSession.first_question.is_not(None))
    query = select(ChatSession.id).where(*eligible).order_by(ChatSession.created_at, ChatSession.id).limit(limit)
    if not dry_run:
        query = query.with_for_update(skip_locked=True)
    with session.no_autoflush:
        ids = (await session.execute(query)).scalars().all()
    if dry_run or not ids:
        return len(ids)
    result = await session.execute(update(ChatSession).where(ChatSession.id.in_(ids), *eligible).values(
        first_question=None, updated_at=ChatSession.updated_at,
    ))
    return result.rowcount


async def prune_empty_sessions(session, *, now: datetime, limit: int = 500, dry_run: bool = True) -> int:
    cutoff = _cutoff(now, limit, dry_run)
    empty = ~select(ChatMessage.id).where(ChatMessage.session_id == ChatSession.id).exists()
    eligible = (ChatSession.owner_verified.is_(True), ChatSession.updated_at < cutoff, empty)
    query = select(ChatSession.id).where(*eligible).order_by(ChatSession.updated_at, ChatSession.id).limit(limit)
    if not dry_run:
        query = query.with_for_update(skip_locked=True)
    with session.no_autoflush:
        ids = (await session.execute(query)).scalars().all()
    if dry_run or not ids:
        return len(ids)
    result = await session.execute(delete(ChatSession).where(ChatSession.id.in_(ids), *eligible))
    return result.rowcount
