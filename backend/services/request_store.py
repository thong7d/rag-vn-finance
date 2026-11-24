"""Durable request state transitions. No successful terminal event precedes commit."""
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException
from sqlalchemy import update

import db.engine as db_engine
from db.models import ChatMessage, ChatSession
from services.audit_logger import _owned_session


def _storage_unavailable() -> HTTPException:
    return HTTPException(503, detail={
        "code": "STORAGE_UNAVAILABLE", "message": "Conversation storage is unavailable.",
    })


async def begin_request(
    *, session_id: str, user_id: str, message_id: str, request_id: str,
    question: str, decompose: bool, release_id: str | None = None,
    token_reservation: int | None = None,
) -> None:
    if token_reservation is not None and (type(token_reservation) is not int or token_reservation < 1):
        raise ValueError("Token reservation must be a positive integer")
    if not db_engine.is_db_enabled():
        raise _storage_unavailable()
    try:
        async with db_engine.AsyncSessionLocal() as session:
            from core.budgets import request_token_reservation, reserve_tokens
            reservation = (token_reservation if token_reservation is not None
                           else request_token_reservation(decompose=decompose))
            await reserve_tokens(session, guest=user_id, amount=reservation)
            # The insert is race-safe for simultaneous first messages in a session.
            dialect = session.bind.dialect.name
            if dialect == "postgresql":
                from sqlalchemy.dialects.postgresql import insert
            else:
                from sqlalchemy.dialects.sqlite import insert
            await session.execute(insert(ChatSession).values(
                id=session_id, user_id=user_id, owner_verified=True,
                first_question=question[:500],
            ).on_conflict_do_nothing(index_elements=["id"]))
            await _owned_session(session, session_id, user_id)
            await session.execute(update(ChatSession).where(ChatSession.id == session_id).values(
                updated_at=datetime.now(timezone.utc),
            ))
            session.add(ChatMessage(
                id=message_id, session_id=session_id, question=question, answer="",
                request_id=request_id, release_id=release_id, status="pending",
                reserved_tokens=reservation,
                decompose_enabled=decompose, source_count=0,
            ))
            await session.commit()
    except HTTPException:
        raise
    except Exception:
        raise _storage_unavailable() from None


async def complete_request(
    *, message_id: str, answer: str, model: str | None, latency_ms: int,
    sources: list[dict], sub_queries: list[str] | None,
) -> None:
    if not db_engine.is_db_enabled():
        raise _storage_unavailable()
    try:
        async with db_engine.AsyncSessionLocal() as session:
            changed = await session.execute(update(ChatMessage).where(
                ChatMessage.id == message_id, ChatMessage.status == "pending",
            ).values(
                status="succeeded", answer=answer, model_used=model, latency_ms=latency_ms,
                sub_queries=sub_queries, source_count=len(sources),
                source_ids=[source["chunk_id"] for source in sources],
                source_scores={source["chunk_id"]: source.get("score", 0) for source in sources},
                completed_at=datetime.now(timezone.utc), error_code=None,
            ))
            if changed.rowcount != 1:
                raise RuntimeError("Request is missing or already terminal")
            await session.commit()
    except Exception:
        raise _storage_unavailable() from None


async def fail_request(
    *, message_id: str, status: str = "failed", error_code: str, latency_ms: int,
) -> None:
    if status not in {"failed", "cancelled"}:
        raise ValueError("Invalid failure status")
    if not db_engine.is_db_enabled():
        raise _storage_unavailable()
    try:
        async with db_engine.AsyncSessionLocal() as session:
            await session.execute(update(ChatMessage).where(
                ChatMessage.id == message_id, ChatMessage.status == "pending",
            ).values(
                status=status, error_code=error_code, latency_ms=latency_ms,
                completed_at=datetime.now(timezone.utc),
            ))
            await session.commit()
    except Exception:
        raise _storage_unavailable() from None


async def recover_pending_requests() -> int:
    """Recover only stale requests; a rolling restart may overlap live requests."""
    if not db_engine.is_db_enabled():
        return 0
    async with db_engine.AsyncSessionLocal() as session:
        result = await session.execute(update(ChatMessage).where(
            ChatMessage.status == "pending",
            ChatMessage.created_at < datetime.now(timezone.utc) - timedelta(seconds=70),
        ).values(
            status="failed", error_code="PROCESS_RESTARTED",
            completed_at=datetime.now(timezone.utc),
        ))
        await session.commit()
        return result.rowcount
