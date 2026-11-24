"""Preserve main's legacy response wrappers without losing bounded job waits."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from services import embedding


@pytest.mark.parametrize("wrapper", ["list", "nested", "data", "embedding", "result", "json"])
def test_legacy_response_shapes_remain_valid_with_one_bounded_job(monkeypatch, wrapper):
    vector = [0.125] * 1024
    raw = {"list": vector, "nested": [vector], "data": {"data": vector},
           "embedding": {"embedding": [vector]}, "result": {"result": vector},
           "json": json.dumps({"data": vector})}[wrapper]
    waits = []
    def result(*, timeout):
        waits.append(timeout)
        return raw
    client = SimpleNamespace(submit=lambda **_: SimpleNamespace(result=result, cancel=lambda: None))
    monkeypatch.setattr(embedding, "get_settings", lambda: SimpleNamespace(
        hf_embedding_space="fixture/space", hf_token="", embedding_timeout_seconds=15,
    ))
    model = embedding.OpenRouterEmbeddingAPI()
    model._client = client
    actual = model.encode("question")
    assert actual.shape == (1, 1024) and actual.dtype == np.float32
    assert np.all(actual == np.float32(0.125)) and waits == [15]


@pytest.mark.parametrize("raw", [{"error": "private upstream token"}, [], [float("nan")] * 1024,
                                  [[1.0] * 1024, [2.0] * 1024]])
def test_legacy_invalid_vectors_are_refused_without_echoing_remote_body(monkeypatch, raw):
    monkeypatch.setattr(embedding, "get_settings", lambda: SimpleNamespace(
        hf_embedding_space="fixture/space", hf_token="", embedding_timeout_seconds=15,
    ))
    model = embedding.OpenRouterEmbeddingAPI()
    model._client = SimpleNamespace(submit=lambda **_: SimpleNamespace(
        result=lambda **_: raw, cancel=lambda: None,
    ))
    with pytest.raises(ValueError) as exc:
        model.encode("question")
    assert "private upstream" not in str(exc.value)
