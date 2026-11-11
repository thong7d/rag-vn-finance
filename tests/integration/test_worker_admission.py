"""Timed-out synchronous calls keep their slots until actual work has drained."""
import asyncio
import importlib
import threading

import pytest

from tests.integration.test_request_lifecycle import request_app as request_app
from tests.integration.test_request_limits import configure_limits, client_for, bootstrap, post_question


@pytest.mark.asyncio
async def test_deadline_does_not_admit_more_than_four_running_blocking_calls(request_app, monkeypatch):
    configure_limits(request_app, monkeypatch, REQUEST_DEADLINE_SECONDS=0.1)
    release = threading.Event()
    started = []
    lock = threading.Lock()

    def blocking_retrieval(*_):
        with lock:
            started.append(True)
        assert release.wait(timeout=10), "Test must release its blocking work"
        return [("fixture-chunk", 1.0)]

    retrieval = importlib.import_module("services.retrieval")
    monkeypatch.setattr(retrieval, "dense_retrieve", blocking_retrieval)
    async with client_for(request_app.app) as client:
        await bootstrap(client)
        try:
            responses = await asyncio.gather(*(post_question(client) for _ in range(4)))
            assert all(response.status_code == 200 and "DEADLINE_EXCEEDED" in response.text
                       for response in responses)
            assert len(started) == 4
            rejected = await post_question(client)
            assert rejected.status_code == 503
            assert rejected.json()["detail"]["code"] == "INFERENCE_BUSY"
        finally:
            release.set()
            tasks = tuple(request_app.app.state.cleanup_tasks)
            if tasks:
                await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)
        assert (await post_question(client)).status_code == 200
