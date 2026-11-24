"""Database transitions use real constraints on SQLite and optional PostgreSQL."""
import asyncio
from datetime import datetime, timedelta, timezone
import uuid

from fastapi import HTTPException
import pytest
from sqlalchemy import delete, func, select

from db.models import ChatMessage, ChatSession, TokenBudget, UserFeedback
from services.audit_logger import save_feedback
from services.request_store import begin_request, complete_request, fail_request, recover_pending_requests
from tests.integration.test_history_ownership import (
    history_db as history_db, OWNER_A, OWNER_B, SESSION_A, LEGACY_A, MESSAGE_A,
)


async def begin(message_id, **overrides):
    args = dict(session_id=SESSION_A, user_id=OWNER_A, message_id=message_id,
                request_id=str(uuid.uuid4()), question="Financial evidence?", decompose=False,
                release_id="candidate-test")
    args.update(overrides)
    await begin_request(**args)


async def test_explicit_reservation_is_persisted_and_charged_atomically(history_db, monkeypatch):
    from core import budgets
    monkeypatch.setattr(budgets, "request_token_reservation",
                        lambda **_: pytest.fail("Legacy reservation consulted"))
    message_id = str(uuid.uuid4())
    await begin(message_id, token_reservation=1234)
    async with history_db.factory() as db:
        assert (await db.get(ChatMessage, message_id)).reserved_tokens == 1234
        reservations = (await db.execute(select(TokenBudget.reserved_tokens))).scalars().all()
        assert reservations == [1234, 1234]


@pytest.mark.parametrize("amount", [True, False, 0, -1, 1.5, "1234"])
async def test_invalid_explicit_reservation_cannot_create_rows(history_db, amount):
    message_id = str(uuid.uuid4())
    with pytest.raises(ValueError):
        await begin(message_id, token_reservation=amount)
    async with history_db.factory() as db:
        assert await db.get(ChatMessage, message_id) is None
        assert await db.scalar(select(func.count()).select_from(TokenBudget)) == 0


async def test_explicit_reservation_over_budget_cannot_create_rows(history_db):
    message_id = str(uuid.uuid4())
    with pytest.raises(HTTPException) as denied:
        await begin(message_id, token_reservation=10**12)
    assert denied.value.status_code == 429
    async with history_db.factory() as db:
        assert await db.get(ChatMessage, message_id) is None
        assert await db.scalar(select(func.count()).select_from(TokenBudget)) == 0


async def test_explicit_guest_rejection_rolls_back_first_global_write(history_db, monkeypatch):
    from core.config import get_settings
    monkeypatch.setenv("DAILY_TOKEN_BUDGET", "10000")
    monkeypatch.setenv("GUEST_DAILY_TOKEN_BUDGET", "100")
    get_settings.cache_clear()
    message_id = str(uuid.uuid4())
    with pytest.raises(HTTPException) as denied:
        await begin(message_id, token_reservation=1234)
    assert denied.value.status_code == 429
    async with history_db.factory() as db:
        assert await db.get(ChatMessage, message_id) is None
        assert await db.scalar(select(func.count()).select_from(TokenBudget)) == 0


@pytest.mark.asyncio
async def test_request_is_pending_then_successful_and_late_failure_cannot_overwrite(history_db):
    message_id = str(uuid.uuid4())
    await begin(message_id)
    async with history_db.factory() as db:
        row = await db.get(ChatMessage, message_id)
        assert row.status == "pending" and row.answer == ""
        assert row.release_id == "candidate-test"
    await complete_request(message_id=message_id, answer="Committed answer", model="test",
                           latency_ms=12, sources=[{"chunk_id": "chunk-a", "score": .5}], sub_queries=None)
    await fail_request(message_id=message_id, error_code="LATE_FAILURE", latency_ms=13)
    async with history_db.factory() as db:
        row = await db.get(ChatMessage, message_id)
        assert row.status == "succeeded" and row.answer == "Committed answer"
        assert row.error_code is None and row.completed_at is not None
        assert row.source_ids == ["chunk-a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("overrides", [{"user_id": OWNER_B}, {"session_id": LEGACY_A}])
async def test_begin_cannot_claim_foreign_or_legacy_history(history_db, overrides):
    message_id = str(uuid.uuid4())
    with pytest.raises(HTTPException) as denied:
        await begin(message_id, **overrides)
    assert denied.value.status_code == 404
    async with history_db.factory() as db:
        assert await db.get(ChatMessage, message_id) is None


@pytest.mark.asyncio
async def test_recovery_marks_stale_pending_but_preserves_in_flight_and_terminal(history_db):
    stale_id, live_id = str(uuid.uuid4()), str(uuid.uuid4())
    await begin(stale_id)
    await begin(live_id)
    async with history_db.factory() as db:
        row = await db.get(ChatMessage, stale_id)
        row.created_at = datetime.now(timezone.utc) - timedelta(minutes=5)
        await db.commit()
    assert await recover_pending_requests() == 1
    async with history_db.factory() as db:
        stale, live = await db.get(ChatMessage, stale_id), await db.get(ChatMessage, live_id)
        assert stale.status == "failed" and stale.error_code == "PROCESS_RESTARTED"
        assert stale.completed_at is not None
        assert live.status == "pending"
        assert (await db.get(ChatMessage, MESSAGE_A)).status == "succeeded"


@pytest.mark.asyncio
async def test_concurrent_first_messages_and_votes_preserve_unique_rows(history_db):
    session_id = str(uuid.uuid4())
    message_ids = [str(uuid.uuid4()) for _ in range(4)]
    await asyncio.gather(*(begin(message_id, session_id=session_id) for message_id in message_ids))
    await asyncio.gather(*(save_feedback(MESSAGE_A, OWNER_A, vote) for vote in ["up", "down"] * 4))
    async with history_db.factory() as db:
        assert await db.scalar(select(func.count()).select_from(ChatMessage).where(
            ChatMessage.session_id == session_id,
        )) == 4
        votes = (await db.execute(select(UserFeedback).where(
            UserFeedback.message_id == MESSAGE_A,
        ))).scalars().all()
        assert len(votes) == 1 and votes[0].vote in {"up", "down"}


@pytest.mark.asyncio
async def test_feedback_rejects_pending_and_cascades_with_owned_session(history_db):
    message_id = str(uuid.uuid4())
    await begin(message_id)
    with pytest.raises(HTTPException) as incomplete:
        await save_feedback(message_id, OWNER_A, "up")
    assert incomplete.value.status_code == 409
    await save_feedback(MESSAGE_A, OWNER_A, "up")
    await save_feedback(MESSAGE_A, OWNER_A, "down")
    async with history_db.factory() as db:
        assert await db.scalar(select(func.count()).select_from(UserFeedback)) == 1
        await db.execute(delete(ChatSession).where(ChatSession.id == SESSION_A))
        await db.commit()
    async with history_db.factory() as db:
        assert await db.scalar(select(func.count()).select_from(UserFeedback)) == 0
        assert await db.get(ChatMessage, MESSAGE_A) is None
        assert await db.get(ChatMessage, message_id) is None
