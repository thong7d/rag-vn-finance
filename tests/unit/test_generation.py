"""Provider-boundary regressions for the generation SSE contract.

Provider traffic is replaced with in-memory streams. A partial failed answer must
be discarded before the client displays text from the fallback attempt.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from services import generation


class FakeStream:
    """Small OpenAI-compatible stream with observable resource ownership."""

    def __init__(self, steps):
        self.steps = iter(steps)
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            step = next(self.steps)
        except StopIteration:
            raise StopAsyncIteration from None
        if isinstance(step, BaseException):
            raise step
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=step))]
        )

    async def close(self):
        self.closed = True

    async def aclose(self):
        await self.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.close()


class FakeClient:
    def __init__(self, outcome):
        self.outcome = outcome
        self.closed = False
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **_):
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome

    async def close(self):
        self.closed = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.close()


class FakeClientFactory:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.clients = []

    def __call__(self, **_):
        try:
            outcome = next(self.outcomes)
        except StopIteration:
            pytest.fail("Generation tried an unexpected additional provider")
        client = FakeClient(outcome)
        self.clients.append(client)
        return client


@pytest.fixture
def configure_generation(monkeypatch):
    """Stub configuration without loading settings or calling a real API."""
    settings = SimpleNamespace(
        gemini_api_key="test-gemini-key",
        gemini_api_key_2=None,
        mistral_api_key="test-mistral-key",
        generation_temperature=0.0,
        generation_max_tokens=64, max_input_bytes=24_000, provider_timeout_seconds=8,
    )
    monkeypatch.setattr(generation, "get_settings", lambda: settings)

    async def no_retry_delay(_):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_retry_delay)

    def configure(outcomes):
        factory = FakeClientFactory(outcomes)
        monkeypatch.setattr(generation, "AsyncOpenAI", factory)
        return factory

    return configure


def decode_event(frame):
    event = None
    data_lines = []
    for line in frame.splitlines():
        if line.startswith("event:"):
            event = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            data_lines.append(line.removeprefix("data:").lstrip())
    assert event is not None, "Every generation frame must identify its event"
    return event, json.loads("\n".join(data_lines))


async def collect_events(**kwargs):
    return [decode_event(frame) async for frame in generation.stream_answer(**kwargs)]


@pytest.mark.asyncio
async def test_sources_are_emitted_before_opening_a_provider(configure_generation):
    factory = configure_generation([FakeStream(["answer"])])
    sources = [{"chunk_id": "chunk-1", "text": "Quarterly revenue increased."}]
    answer = generation.stream_answer("What changed?", sources)
    try:
        first = decode_event(await anext(answer))
        assert first == ("sources", {"sources": sources})
        assert factory.clients == []
    finally:
        await answer.aclose()


@pytest.mark.asyncio
async def test_success_tags_every_token_and_done_with_its_started_attempt(
    configure_generation,
):
    configure_generation([FakeStream(["Final ", "answer"])])

    events = await collect_events(question="Question?", sources=[], message_id="msg-1")

    assert [kind for kind, _ in events] == [
        "sources", "generation_start", "token", "token", "done"
    ]
    start = events[1][1]
    attempt_id = start.get("attempt_id")
    assert isinstance(attempt_id, str) and attempt_id
    for kind, payload in events[2:]:
        assert payload.get("attempt_id") == attempt_id, kind
        assert payload["model"] == start["model"]
    assert events[-1][1]["full_answer"] == "Final answer"
    assert events[-1][1]["message_id"] == "msg-1"


@pytest.mark.asyncio
async def test_partial_provider_failure_starts_a_new_attempt_before_fallback_tokens(
    configure_generation,
):
    configure_generation([
        FakeStream(["FIRST_PART", RuntimeError("provider disconnected")]),
        FakeStream(["FINAL"]),
    ])

    events = await collect_events(question="Question?", sources=[], message_id="msg-2")

    starts = [payload for kind, payload in events if kind == "generation_start"]
    assert len(starts) == 2, "Both failed and successful attempts need reset events"
    assert all(isinstance(start.get("attempt_id"), str) for start in starts)
    assert all(start["attempt_id"] for start in starts)
    assert starts[0]["attempt_id"] != starts[1]["attempt_id"]

    # Model the frontend's reset contract rather than merely inspecting events.
    active_attempt = None
    visible_answer = ""
    completed = []
    for kind, payload in events:
        if kind == "generation_start":
            active_attempt = payload["attempt_id"]
            visible_answer = ""
        elif kind == "token":
            assert payload.get("attempt_id") == active_attempt
            visible_answer += payload["token"]
        elif kind == "done":
            assert payload.get("attempt_id") == active_attempt
            assert visible_answer == payload["full_answer"]
            completed.append(payload)

    assert visible_answer == "FINAL", "The abandoned provider's text must be discarded"
    assert len(completed) == 1
    assert completed[0]["full_answer"] == "FINAL"
    assert completed[0]["attempt_id"] == starts[1]["attempt_id"]
    assert events[-1][0] == "done"
    assert not any(kind == "error" for kind, _ in events)


@pytest.mark.asyncio
async def test_all_provider_failures_emit_one_terminal_error_without_done(
    configure_generation,
):
    # No secondary key: three Google candidates and one Mistral candidate.
    configure_generation([
        FakeStream([RuntimeError("provider unavailable")]) for _ in range(4)
    ])

    events = await collect_events(question="Question?", sources=[])

    errors = [payload for kind, payload in events if kind == "error"]
    assert len(errors) == 1
    assert errors[0].get("message")
    assert events[-1][0] == "error"
    assert not any(kind == "done" for kind, _ in events)


@pytest.mark.asyncio
async def test_stream_and_clients_are_closed_after_failure_then_success(
    configure_generation,
):
    failed_stream = FakeStream(["partial", RuntimeError("stream failed")])
    successful_stream = FakeStream(["answer"])
    factory = configure_generation([failed_stream, successful_stream])

    await collect_events(question="Question?", sources=[])

    assert failed_stream.closed, "The abandoned stream must release its connection"
    assert successful_stream.closed, "A completed stream must release its connection"
    assert len(factory.clients) == 2
    assert all(client.closed for client in factory.clients)


@pytest.mark.asyncio
async def test_client_is_closed_when_creating_a_stream_fails(configure_generation):
    factory = configure_generation([
        RuntimeError("failed before stream opened"),
        FakeStream(["answer"]),
    ])

    await collect_events(question="Question?", sources=[])

    assert factory.clients[0].closed


@pytest.mark.asyncio
async def test_cancellation_propagates_without_fallback_and_releases_resources(
    configure_generation,
):
    cancelled_stream = FakeStream(["partial", asyncio.CancelledError()])
    factory = configure_generation([cancelled_stream])
    observed = []

    with pytest.raises(asyncio.CancelledError):
        async for frame in generation.stream_answer("Question?", []):
            observed.append(decode_event(frame))

    assert len(factory.clients) == 1, "Cancellation must not start another provider"
    assert not any(kind in {"done", "error"} for kind, _ in observed)
    assert cancelled_stream.closed
    assert factory.clients[0].closed


@pytest.mark.asyncio
async def test_consumer_disconnect_closes_the_active_provider(configure_generation):
    active_stream = FakeStream(["partial", "more"])
    factory = configure_generation([active_stream])
    answer = generation.stream_answer("Question?", [])
    try:
        async for frame in answer:
            kind, _ = decode_event(frame)
            if kind == "token":
                break
    finally:
        await answer.aclose()

    assert len(factory.clients) == 1
    assert active_stream.closed
    assert factory.clients[0].closed
