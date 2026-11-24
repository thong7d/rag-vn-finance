"""On-demand hydration stays complete even when its bounded cache evicts entries."""
from types import SimpleNamespace

from services import retrieval


def test_close_clears_the_metadata_cache(monkeypatch):
    monkeypatch.setattr(retrieval, "_chunk_cache", {"old": {"text": "old corpus"}})
    monkeypatch.setattr(retrieval, "_qdrant_client", None)
    monkeypatch.setattr(retrieval, "_embedding_model", None)
    retrieval.close_retrieval()
    assert retrieval._chunk_cache == {}


def test_nonempty_payload_can_replace_an_empty_cached_placeholder(monkeypatch):
    monkeypatch.setattr(retrieval, "_chunk_cache", {"chunk": {"text": ""}})
    retrieval._cache_chunk_payload("chunk", {"text": "available evidence"})
    assert retrieval._chunk_cache["chunk"]["text"] == "available evidence"


def test_current_hydration_is_complete_when_request_exceeds_cache_capacity(monkeypatch):
    monkeypatch.setattr(retrieval, "_MAX_CACHE_SIZE", 2)
    monkeypatch.setattr(retrieval, "_chunk_cache", {})
    monkeypatch.setattr(retrieval, "get_settings", lambda: SimpleNamespace(chunk_strategy="fixture"))
    calls = []
    def scroll(**kwargs):
        calls.append(kwargs)
        return [SimpleNamespace(payload={"chunk_id": str(i), "text": f"evidence {i}"})
                for i in range(5)], None
    monkeypatch.setattr(retrieval, "_qdrant_client", SimpleNamespace(scroll=scroll))
    result = retrieval.get_chunk_meta([str(i) for i in range(5)])
    assert all(result[str(i)]["text"] == f"evidence {i}" for i in range(5))
    assert len(retrieval._chunk_cache) <= 2
    assert len(calls) == 1 and calls[0]["with_vectors"] is False
    assert calls[0]["limit"] == 5 and calls[0]["scroll_filter"].must[0].match.any == list(result)


def test_metadata_failure_does_not_log_remote_content(monkeypatch, caplog):
    monkeypatch.setattr(retrieval, "_chunk_cache", {})
    monkeypatch.setattr(retrieval, "get_settings", lambda: SimpleNamespace(chunk_strategy="fixture"))
    def fail(**kwargs):
        raise RuntimeError("private query api_key=private-upstream-key")
    monkeypatch.setattr(retrieval, "_qdrant_client", SimpleNamespace(scroll=fail))
    assert retrieval.get_chunk_meta(["missing"]) == {"missing": {}}
    assert "private query" not in caplog.text and "private-upstream-key" not in caplog.text


def test_late_metadata_result_cannot_repopulate_cache_after_close(monkeypatch):
    monkeypatch.setattr(retrieval, "_chunk_cache", {})
    monkeypatch.setattr(retrieval, "_embedding_model", None)
    monkeypatch.setattr(retrieval, "get_settings", lambda: SimpleNamespace(chunk_strategy="fixture"))
    def scroll(**kwargs):
        retrieval.close_retrieval()
        return [SimpleNamespace(payload={"chunk_id": "late", "text": "evidence"})], None
    monkeypatch.setattr(retrieval, "_qdrant_client", SimpleNamespace(scroll=scroll, close=lambda: None))
    assert retrieval.get_chunk_meta(["late"])["late"]["text"] == "evidence"
    assert retrieval._chunk_cache == {}


def test_late_dense_result_cannot_repopulate_cache_after_close(monkeypatch):
    import numpy as np
    monkeypatch.setattr(retrieval, "_chunk_cache", {})
    monkeypatch.setattr(retrieval, "get_settings", lambda: SimpleNamespace(chunk_strategy="fixture"))
    monkeypatch.setattr(retrieval, "_embedding_model", SimpleNamespace(
        encode=lambda _: np.zeros((1, 1024)), close=lambda: None,
    ))
    def query_points(**kwargs):
        retrieval.close_retrieval()
        return SimpleNamespace(points=[SimpleNamespace(
            payload={"chunk_id": "late", "text": "evidence"}, score=0.5,
        )])
    monkeypatch.setattr(retrieval, "_qdrant_client", SimpleNamespace(
        query_points=query_points, close=lambda: None,
    ))
    assert retrieval.dense_retrieve("question", 5) == [("late", 0.5)]
    assert retrieval._chunk_cache == {}
