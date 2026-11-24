"""Control expiry after a scenario reaches its target; keep real asyncio cancellation.

These are functional cancellation tests. Actual elapsed-deadline behavior is covered
separately; executor/disk speed must not decide whether a provider/worker was reached.
"""
import asyncio
import importlib
from contextlib import asynccontextmanager
from types import SimpleNamespace


class RequestDeadlines:
    def __init__(self, monkeypatch, *, seconds):
        self.scopes = []
        self.active = []
        original = asyncio.timeout

        @asynccontextmanager
        async def captured():
            deadline = original(None)
            async with deadline:
                self.scopes.append(deadline)
                self.active.append(deadline)
                try:
                    yield deadline
                finally:
                    self.active.remove(deadline)

        def timeout(delay):
            return captured() if delay == seconds else original(delay)

        # Patch only the router's module reference, not global asyncio or DB timers.
        router = importlib.import_module("routers.ask")
        monkeypatch.setattr(router, "asyncio", SimpleNamespace(**{**vars(asyncio), "timeout": timeout}))

    def expire(self):
        for deadline in tuple(self.active):
            deadline.reschedule(asyncio.get_running_loop().time())
