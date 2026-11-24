"""Production SSE orchestration preserves independent retrieval rankings and fallback."""
import asyncio
import importlib
import json
import threading
from types import SimpleNamespace

import pytest

from core import config
from core.workers import WorkTracker
from rag_release.ranking import reciprocal_rank_fusion


QUESTION = "Compare the two financial developments"
QUERIES = ["revenue development", "profit development"]
PRIVATE_FAILURE = "private provider outage api_key=not-a-real-secret"
DENSE = {
    QUERIES[0]: [("dense-q1", 0.95), ("shared", 0.8)],
    QUERIES[1]: [("shared", 0.7), ("dense-q2", 0.6)],
}
SPARSE = {
    QUERIES[0]: [("sparse-q1", 25.0), ("shared", 15.0)],
    QUERIES[1]: [("sparse-q2", 90.0), ("shared", 20.0)],
}


def parse_frame(frame):
    lines = frame.splitlines()
    kind = next(line.removeprefix("event: ") for line in lines if line.startswith("event: "))
    payload = json.loads(next(line.removeprefix("data: ") for line in lines
                              if line.startswith("data: ")))
    return kind, payload


@pytest.fixture
def pipeline(monkeypatch):
    # Explicit settings avoid .env, network credentials, and database initialization.
    settings = config.Settings(
        _env_file=None, environment="test", database_url=None,
        gemini_api_key="fixture-gemini", gemini_api_key_2="", mistral_api_key="",
        cohere_api_key="fixture-cohere", top_k_hybrid=30, top_k_rerank=30, rrf_k=60,
    )
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    ask = importlib.import_module("routers.ask")
    retrieval = importlib.import_module("services.retrieval")
    generation = importlib.import_module("services.generation")
    for module in (ask, retrieval, generation):
        monkeypatch.setattr(module, "get_settings", lambda: settings)

    state = SimpleNamespace(
        queries=list(QUERIES), dense=dict(DENSE), sparse=dict(SPARSE),
        retrieval_calls=[], provider_calls=[], provider_streams=[], rerank_calls=[],
    )

    def retrieve(modality, query, _top_k):
        state.retrieval_calls.append((modality, query))
        result = getattr(state, modality).get(query, [])
        if isinstance(result, Exception):
            raise result
        return list(result)

    monkeypatch.setattr(retrieval, "dense_retrieve", lambda q, k: retrieve("dense", q, k))
    monkeypatch.setattr(retrieval, "sparse_retrieve", lambda q, k: retrieve("sparse", q, k))
    monkeypatch.setattr(ask, "decompose_query", lambda _: list(state.queries))
    chunk_ids = {cid for lists in (DENSE, SPARSE) for ranking in lists.values() for cid, _ in ranking}
    chunk_ids.update({"a", "b", "z", "single"})
    monkeypatch.setattr(retrieval, "_chunk_cache", {
        cid: {"text": f"Financial evidence for {cid}", "title": cid,
              "url": f"https://evidence.invalid/{cid}"}
        for cid in chunk_ids
    })

    class UnavailableCohere:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def rerank(self, **kwargs):
            state.rerank_calls.append(kwargs)
            raise RuntimeError(PRIVATE_FAILURE)

    class ProviderStream:
        def __init__(self):
            self.sent = False
            self.closed = False
            state.provider_streams.append(self)

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.sent:
                raise StopAsyncIteration
            self.sent = True
            return SimpleNamespace(choices=[SimpleNamespace(
                delta=SimpleNamespace(content="Fixture answer"),
            )])

        async def close(self):
            self.closed = True

    class ProviderClient:
        def __init__(self, **_):
            self.chat = SimpleNamespace(completions=self)

        async def create(self, **kwargs):
            state.provider_calls.append(kwargs)
            return ProviderStream()

        async def close(self):
            return None

    monkeypatch.setattr(retrieval.cohere, "Client", UnavailableCohere)
    monkeypatch.setattr(generation, "AsyncOpenAI", ProviderClient)
    return SimpleNamespace(ask=ask, retrieval=retrieval, settings=settings, state=state)


async def collect_events(pipeline, *, decompose=True, tracker=None, cancelled=None):
    tracker = tracker or WorkTracker()
    stream = pipeline.ask._pipeline_events(
        QUESTION, decompose, "fixture-session", "fixture-guest", "fixture-message", tracker,
    )
    try:
        async with asyncio.timeout(5):
            return [parse_frame(frame) async for frame in stream]
    except asyncio.CancelledError:
        if cancelled is not None:
            cancelled.set()
        raise
    finally:
        await stream.aclose()
        await asyncio.wait_for(tracker.wait(), timeout=5)


def source_ranking(events):
    sources = [data["sources"] for kind, data in events if kind == "sources"]
    assert len(sources) == 1, f"Expected sources, received {events}"
    return [(source["chunk_id"], source["score"]) for source in sources[0]]


def expected_ranking(pipeline, rank_lists):
    # Sources expose four decimal places as their public score precision.
    fused = reciprocal_rank_fusion(rank_lists, k=pipeline.settings.rrf_k,
                                   limit=pipeline.settings.top_k_hybrid)
    return [(cid, round(score, 4)) for cid, score in fused[:pipeline.settings.top_k_rerank]]


@pytest.mark.asyncio
async def test_multisubquery_sources_equal_fusion_of_every_independent_ranking(pipeline):
    events = await collect_events(pipeline)
    expected = expected_ranking(pipeline, [DENSE[QUERIES[0]], SPARSE[QUERIES[0]],
                                           DENSE[QUERIES[1]], SPARSE[QUERIES[1]]])

    assert source_ranking(events) == expected
    assert expected[0][0] == "shared"
    assert events[-1][0] == "done"
    assert pipeline.state.rerank_calls, "Exercise the real reranker degradation path"
    assert len(pipeline.state.provider_calls) == 1
    assert all(stream.closed for stream in pipeline.state.provider_streams)


@pytest.mark.asyncio
async def test_reordering_subqueries_does_not_change_source_order_or_scores(pipeline):
    forward = source_ranking(await collect_events(pipeline))
    pipeline.state.queries.reverse()
    backward = source_ranking(await collect_events(pipeline))

    assert backward == forward


@pytest.mark.asyncio
async def test_single_query_ties_follow_chunk_id_order(pipeline):
    pipeline.state.dense = {QUESTION: [("z", 0.9), ("a", 0.1)]}
    pipeline.state.sparse = {QUESTION: [("a", 9.0), ("z", 1.0)]}

    events = await collect_events(pipeline, decompose=False)

    assert source_ranking(events) == expected_ranking(
        pipeline, [pipeline.state.dense[QUESTION], pipeline.state.sparse[QUESTION]],
    )
    assert source_ranking(events)[0][0] == "a"
    assert events[-1][0] == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable", ["dense", "sparse"])
async def test_one_failed_modality_still_generates_from_the_other(pipeline, unavailable):
    setattr(pipeline.state, unavailable, {query: RuntimeError(PRIVATE_FAILURE) for query in QUERIES})
    available = "sparse" if unavailable == "dense" else "dense"
    expected_lists = [getattr(pipeline.state, available)[query] for query in QUERIES]

    events = await collect_events(pipeline)

    assert source_ranking(events) == expected_ranking(pipeline, expected_lists)
    assert events[-1][0] == "done"
    assert not any(kind == "error" for kind, _ in events)
    assert len(pipeline.state.provider_calls) == 1
    assert all((available, query) in pipeline.state.retrieval_calls for query in QUERIES)


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_instead_of_error", [False, True])
async def test_no_available_retrieval_stops_before_sources_and_generation(
    pipeline, empty_instead_of_error,
):
    for modality in ("dense", "sparse"):
        setattr(pipeline.state, modality, {
            query: [] if empty_instead_of_error else RuntimeError(PRIVATE_FAILURE)
            for query in QUERIES
        })

    events = await collect_events(pipeline)

    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == "RETRIEVAL_UNAVAILABLE"
    assert not any(kind in {"sources", "generation_start", "token", "done"} for kind, _ in events)
    assert not pipeline.state.provider_calls
    assert not pipeline.state.rerank_calls
    assert PRIVATE_FAILURE not in json.dumps(events)


@pytest.mark.asyncio
async def test_retrieval_runs_two_subqueries_at_a_time_and_drains_workers(pipeline, monkeypatch):
    pipeline.state.queries.append("third development")
    release = threading.Event()
    two_started = threading.Event()
    lock = threading.Lock()
    active = set()
    observed = {"peak": 0}
    tracker = WorkTracker()

    def dense(query, _top_k):
        with lock:
            active.add(query)
            observed["peak"] = max(observed["peak"], len(active))
            if len(active) >= 2:
                two_started.set()
        assert release.wait(timeout=5), "Test must release blocked retrieval workers"
        return [("single", 1.0)]

    def sparse(query, _top_k):
        with lock:
            active.remove(query)
        return []

    monkeypatch.setattr(pipeline.retrieval, "dense_retrieve", dense)
    monkeypatch.setattr(pipeline.retrieval, "sparse_retrieve", sparse)
    task = asyncio.create_task(collect_events(pipeline, tracker=tracker))
    try:
        assert await asyncio.to_thread(two_started.wait, 2), "Two subqueries should overlap"
        assert tracker.pending
    finally:
        release.set()
        events = await asyncio.wait_for(task, timeout=5)

    assert observed["peak"] == 2
    assert not active
    assert not tracker.pending
    assert events[-1][0] == "done"


@pytest.mark.asyncio
async def test_cancelled_retrieval_keeps_workers_tracked_until_they_really_finish(
    pipeline, monkeypatch,
):
    release = threading.Event()
    started = threading.Event()
    tracker = WorkTracker()
    initial_tasks = set(asyncio.all_tasks())
    cancelled = asyncio.Event()
    finished = []

    def dense(query, _top_k):
        started.set()
        try:
            assert release.wait(timeout=5), "Test must release cancelled retrieval workers"
            return [("single", 1.0)]
        finally:
            finished.append(query)

    monkeypatch.setattr(pipeline.retrieval, "dense_retrieve", dense)
    task = asyncio.create_task(collect_events(pipeline, tracker=tracker, cancelled=cancelled))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.wait_for(cancelled.wait(), timeout=2)
        # Cancellation has reached orchestration while the synchronous worker remains blocked.
        assert tracker.pending
        assert not task.done()
        assert finished == []
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        await asyncio.wait_for(tracker.wait(), timeout=5)
        assert finished
        assert not tracker.pending
        assert not pipeline.state.provider_calls
        leftovers = [pending for pending in asyncio.all_tasks()
                     if pending not in initial_tasks and pending is not asyncio.current_task()
                     and not pending.done()]
        assert leftovers == []
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await asyncio.wait_for(tracker.wait(), timeout=5)
