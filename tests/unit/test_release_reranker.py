"""The Cohere boundary honors only the captured release settings and owns its client."""

from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from rag_release.manifest import RerankerSpec
from services.release_clients import CohereReranker


@pytest.mark.parametrize("fails", [False, True])
def test_release_reranker_uses_pinned_model_timeout_no_retries_and_always_closes(
    monkeypatch, fails
):
    import services.release_clients as module

    calls = []

    class Client:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.closed = True
            calls.append({"closed": True})

        def rerank(self, **kwargs):
            calls.append(kwargs)
            if fails:
                raise RuntimeError("provider unavailable")
            return SimpleNamespace(results=[SimpleNamespace(index=1, relevance_score=0.9)])

    monkeypatch.setattr(module.cohere, "Client", Client)
    spec = RerankerSpec(provider="cohere", model="declared-model-version", timeout_seconds=3.0)
    reranker = CohereReranker(SecretStr("fake-rerank-credential"))
    assert "fake-rerank-credential" not in repr(reranker)
    if fails:
        with pytest.raises(RuntimeError):
            reranker("safe query", ["a", "b"], spec=spec, top_n=1)
    else:
        assert reranker("safe query", ["a", "b"], spec=spec, top_n=1) == [(1, 0.9)]
    assert calls[0] == {"api_key": "fake-rerank-credential", "timeout": 3.0}
    assert calls[1] == {
        "model": spec.model,
        "query": "safe query",
        "documents": ["a", "b"],
        "top_n": 1,
        "request_options": {"max_retries": 0},
    }
    assert calls[-1] == {"closed": True}


def test_empty_reranker_credential_is_refused():
    with pytest.raises(ValueError):
        CohereReranker(SecretStr(""))
