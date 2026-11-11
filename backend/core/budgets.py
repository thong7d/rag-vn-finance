"""Persistent pessimistic token reservations; usage/cost measurements are separate."""
from datetime import datetime, timezone

from fastapi import HTTPException

from core.config import get_settings
from db.models import TokenBudget

MAX_GENERATION_ATTEMPTS = 5


def request_token_reservation(*, decompose: bool) -> int:
    settings = get_settings()
    # Charge a byte-based input allowance plus protocol overhead and all possible
    # output tokens for every configured fallback slot, including failed attempts.
    allowance = (settings.max_input_bytes + 1024 + settings.generation_max_tokens)
    total = MAX_GENERATION_ATTEMPTS * allowance
    if decompose:
        total += settings.max_input_bytes + 2048
    return total


async def reserve_tokens(session, *, guest: str, amount: int) -> None:
    settings = get_settings()
    today = datetime.now(timezone.utc).date()
    seconds = int((datetime.combine(today, datetime.min.time(), tzinfo=timezone.utc)
                   - datetime.now(timezone.utc)).total_seconds()) + 86400
    if session.bind.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    else:
        from sqlalchemy.dialects.sqlite import insert
    for scope, limit in [("global", settings.daily_token_budget),
                         (guest, settings.guest_daily_token_budget)]:
        if amount > limit:
            changed = None
        else:
            statement = insert(TokenBudget).values(day=today, scope=scope, reserved_tokens=amount)
            statement = statement.on_conflict_do_update(
                index_elements=["day", "scope"],
                set_={"reserved_tokens": TokenBudget.reserved_tokens + amount},
                where=TokenBudget.reserved_tokens + amount <= limit,
            ).returning(TokenBudget.reserved_tokens)
            changed = (await session.execute(statement)).scalar_one_or_none()
        if changed is None:
            raise HTTPException(429, detail={
                "code": "DAILY_TOKEN_BUDGET", "message": "The daily inference budget is exhausted.",
            }, headers={"Retry-After": str(max(1, seconds))})
