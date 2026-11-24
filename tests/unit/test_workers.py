"""Cancelled requests must retain capacity while synchronous work is still running."""
import asyncio
import threading

import pytest

from core.workers import WorkTracker


@pytest.mark.asyncio
async def test_cancellation_does_not_lose_track_of_running_blocking_work():
    tracker = WorkTracker()
    started, release = threading.Event(), threading.Event()

    def work():
        started.set()
        assert release.wait(timeout=5)
        return "finished"

    task = asyncio.create_task(tracker.call(work))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert tracker.pending
        drained = asyncio.create_task(tracker.wait())
        await asyncio.sleep(0)
        assert not drained.done()
        release.set()
        await asyncio.wait_for(drained, 2)
        assert not tracker.pending
    finally:
        release.set()
        await tracker.wait()


@pytest.mark.asyncio
async def test_response_can_close_a_generator_from_a_different_task(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from routers import ask

    monkeypatch.setattr(ask, "get_settings", lambda: SimpleNamespace(request_deadline_seconds=60))
    fail = AsyncMock()
    monkeypatch.setattr(ask, "fail_request", fail)
    pipeline = ask._run_pipeline("question", False, "session", "guest", "message")
    first = await asyncio.create_task(anext(pipeline))
    assert first.startswith("event: meta")
    await pipeline.aclose()
    assert fail.await_count >= 1


async def test_cancelled_drain_retains_thread_until_it_finishes():
    tracker = WorkTracker()
    entered, release = threading.Event(), threading.Event()
    def work():
        entered.set()
        assert release.wait(timeout=5)
    call = asyncio.create_task(tracker.call(work))
    drain = None
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        drain = asyncio.create_task(tracker.wait())
        await asyncio.sleep(0)
        drain.cancel()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert tracker.pending and not drain.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(drain, 2)
        assert not tracker.pending
    finally:
        release.set()
        await tracker.wait()
        if drain is not None:
            await asyncio.gather(drain, return_exceptions=True)
