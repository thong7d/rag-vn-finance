"""Persistent daily ceilings remain atomic under concurrent reservations."""
import asyncio

from fastapi import HTTPException
import pytest
from sqlalchemy import select

from core.config import get_settings
from core.budgets import reserve_tokens
from db.models import TokenBudget
from tests.integration.test_history_ownership import history_db as history_db


async def reserve(factory, guest, amount):
    try:
        async with factory() as session:
            async with session.begin():
                await reserve_tokens(session, guest=guest, amount=amount)
        return True
    except HTTPException as exc:
        assert exc.status_code == 429 and exc.headers["Retry-After"]
        return False


@pytest.mark.asyncio
async def test_global_budget_is_atomic_under_concurrent_guests(history_db, monkeypatch):
    monkeypatch.setenv("DAILY_TOKEN_BUDGET", "150")
    monkeypatch.setenv("GUEST_DAILY_TOKEN_BUDGET", "150")
    get_settings.cache_clear()
    outcomes = await asyncio.gather(*(
        reserve(history_db.factory, f"guest:{i}", 60) for i in range(4)
    ))
    assert outcomes.count(True) == 2 and outcomes.count(False) == 2
    async with history_db.factory() as db:
        rows = (await db.execute(select(TokenBudget))).scalars().all()
        global_row = next(row for row in rows if row.scope == "global")
        assert global_row.reserved_tokens == 120
        assert sum(row.reserved_tokens for row in rows if row.scope != "global") == 120


@pytest.mark.asyncio
async def test_guest_failure_rolls_back_the_global_reservation(history_db, monkeypatch):
    monkeypatch.setenv("DAILY_TOKEN_BUDGET", "500")
    monkeypatch.setenv("GUEST_DAILY_TOKEN_BUDGET", "60")
    get_settings.cache_clear()
    assert await reserve(history_db.factory, "guest:a", 50)
    assert not await reserve(history_db.factory, "guest:a", 50)
    async with history_db.factory() as db:
        totals = {row.scope: row.reserved_tokens for row in
                  (await db.execute(select(TokenBudget))).scalars().all()}
        assert totals == {"global": 50, "guest:a": 50}
