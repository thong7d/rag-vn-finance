"""Shutdown retains cleanup ownership until blocking request workers have drained."""
import asyncio
from unittest.mock import AsyncMock

import main


async def test_shutdown_does_not_cancel_worker_drain_before_closing_clients(monkeypatch):
    drain_entered, release = asyncio.Event(), asyncio.Event()
    class Proxy:
        def __getattr__(self, name):
            return getattr(asyncio, name)
        async def wait(self, tasks, *, timeout):
            # Force the old grace-period expiry without depending on machine speed.
            return set(), set(tasks)
        async def gather(self, *tasks, **kwargs):
            drain_entered.set()
            return await asyncio.gather(*tasks, **kwargs)
    monkeypatch.setattr(main, "asyncio", Proxy())
    monkeypatch.setattr(main, "initialize_dependencies", AsyncMock())
    close, dispose = AsyncMock(), AsyncMock()
    monkeypatch.setattr(main, "close_retrieval", close)
    monkeypatch.setattr(main, "dispose_db", dispose)
    app = main.create_app()
    context = main.lifespan(app)
    await context.__aenter__()
    await app.state.startup_task
    driver = asyncio.create_task(release.wait())
    app.state.cleanup_tasks.add(driver)
    exiting = asyncio.create_task(context.__aexit__(None, None, None))
    try:
        await asyncio.wait_for(drain_entered.wait(), 20)
        assert not driver.cancelling() and not driver.done()
        assert not exiting.done()
        close.assert_not_awaited()
    finally:
        release.set()
        await asyncio.wait_for(exiting, 20)
    close.assert_awaited_once()
    dispose.assert_awaited_once()
