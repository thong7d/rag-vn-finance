"""Bounded retention orchestration; production scheduling is an external concern."""
import asyncio
import math
from datetime import datetime, timezone

from services.retention import _cutoff, expire_messages, clear_session_questions, prune_empty_sessions


async def run_retention(factory, *, now: datetime | None = None, apply: bool = False,
                        batch_size: int = 500, max_batches: int = 10, timeout_seconds: float = 30) -> dict:
    now = now if now is not None else datetime.now(timezone.utc)
    _cutoff(now, batch_size, not apply)
    if (type(apply) is not bool or type(max_batches) is not int or not 1 <= max_batches <= 1000
            or type(timeout_seconds) not in (float, int) or not math.isfinite(timeout_seconds)
            or not 0 < timeout_seconds <= 300):
        raise ValueError('Invalid retention job bounds')
    result = {'dry_run':not apply, 'batches':0, 'messages':0, 'questions':0, 'sessions':0}
    operations = {'messages':expire_messages, 'questions':clear_session_questions, 'sessions':prune_empty_sessions}
    async with asyncio.timeout(timeout_seconds):
        for _ in range(max_batches if apply else 1):
            async with factory() as session:
                async with session.begin():
                    counts = {name:await operation(session, now=now, limit=batch_size, dry_run=not apply)
                              for name, operation in operations.items()}
            # Publish only counts from the completed transaction. Dry-run operations
            # issue no writes and run only once, so previews cannot be double-counted.
            result['batches'] += 1
            for name, count in counts.items():
                result[name] += count
            if all(count < batch_size for count in counts.values()):
                break
    return result
