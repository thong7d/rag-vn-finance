"""Timed-out synchronous calls keep their slots until actual work has drained."""
import asyncio
import importlib
import threading

import pytest

from tests.integration.test_request_lifecycle import request_app as request_app
from tests.integration.test_request_limits import configure_limits, client_for, bootstrap, post_question
from tests.support.deadlines import RequestDeadlines


@pytest.mark.asyncio
async def test_deadline_does_not_admit_more_than_four_running_blocking_calls(request_app, monkeypatch):
    configure_limits(request_app, monkeypatch, REQUEST_DEADLINE_SECONDS=0.1)
    deadlines = RequestDeadlines(monkeypatch, seconds=0.1)
    release = threading.Event()
    worker_started = asyncio.Queue()
    loop = asyncio.get_running_loop()
    started = []
    lock = threading.Lock()

    def blocking_retrieval(*_):
        with lock:
            started.append(True)
            loop.call_soon_threadsafe(worker_started.put_nowait, len(started))
        assert release.wait(timeout=10), "Test must release its blocking work"
        return [("fixture-chunk", 1.0)]

    retrieval = importlib.import_module("services.retrieval")
    monkeypatch.setattr(retrieval, "dense_retrieve", blocking_retrieval)
    async with client_for(request_app.app) as client:
        await bootstrap(client)
        requests = []
        try:
            # Admit one request at a time so this worker-capacity scenario does
            # not depend on concurrent SQLite writer scheduling. All four actual
            # worker calls remain blocked together until their deadlines expire.
            for expected in range(1, 5):
                requests.append(asyncio.create_task(post_question(client)))
                assert await asyncio.wait_for(worker_started.get(), timeout=5) == expected
            assert len(started) == 4
            assert len(deadlines.scopes) == len(deadlines.active) == 4
            deadlines.expire()
            responses = await asyncio.gather(*requests)
            assert all(response.status_code == 200 and "DEADLINE_EXCEEDED" in response.text
                       for response in responses)
            assert len(started) == 4
            rejected = await post_question(client)
            assert rejected.status_code == 503
            assert rejected.json()["detail"]["code"] == "INFERENCE_BUSY"
        finally:
            release.set()
            deadlines.expire()
            await asyncio.gather(*requests, return_exceptions=True)
            tasks = tuple(request_app.app.state.cleanup_tasks)
            if tasks:
                await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)
        resumed = await post_question(client)
        assert resumed.status_code == 200
        assert "event: done" in resumed.text
