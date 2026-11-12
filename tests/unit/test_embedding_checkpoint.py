"""Resuming embedding must bind exact ordered inputs, encoder and completed batches."""
import json

import numpy as np
import pytest

from rag_release.cache import EmbeddingCache
from rag_release.checkpoint import encode_cached
from rag_release.manifest import EmbeddingSpec
from tests.unit.test_release_manifest import payload


def setup_run(tmp_path, **changes):
    config = payload()["embedding"]
    config.update(dimensions=3, batch_size=2, **changes)
    cache = EmbeddingCache(tmp_path / "cache", EmbeddingSpec.model_validate(config), "a" * 64)
    return cache, tmp_path / "checkpoint.json"


def test_interrupted_run_resumes_only_matching_completed_batches(tmp_path):
    cache, checkpoint = setup_run(tmp_path)
    texts = ["document a", "document b", "document c"]
    calls = []

    def fail_second(batch):
        calls.append(batch)
        if len(calls) == 2:
            raise RuntimeError("simulated provider interruption")
        return np.ones((len(batch), 3))

    with pytest.raises(RuntimeError):
        list(encode_cached(texts, encoder=fail_second, cache=cache, checkpoint_path=checkpoint))
    assert json.loads(checkpoint.read_text())["completed_rows"] == 2
    resumed_calls = []

    def encoder(batch):
        resumed_calls.append(batch)
        return np.ones((len(batch), 3))

    result = list(encode_cached(texts, encoder=encoder, cache=cache, checkpoint_path=checkpoint))
    assert resumed_calls == [["passage: document c"]]
    assert np.concatenate(result).shape == (3, 3)
    assert json.loads(checkpoint.read_text())["completed_rows"] == 3


@pytest.mark.parametrize("mutation", ["text", "order", "revision", "prefix"])
def test_checkpoint_cannot_resume_after_input_or_model_change(tmp_path, mutation):
    cache, checkpoint = setup_run(tmp_path)
    texts = ["document a", "document b"]
    list(encode_cached(texts, encoder=lambda batch: np.ones((len(batch), 3)),
                       cache=cache, checkpoint_path=checkpoint))
    if mutation == "text":
        texts[0] += " updated"
    elif mutation == "order":
        texts.reverse()
    else:
        cache, _ = setup_run(tmp_path, **({"revision": "9" * 40} if mutation == "revision"
                                         else {"passage_prefix": "different: "}))
    with pytest.raises(ValueError):
        list(encode_cached(texts, encoder=lambda _: pytest.fail("must not call encoder"),
                           cache=cache, checkpoint_path=checkpoint))


def test_checkpoint_claiming_missing_completed_batches_is_rejected(tmp_path):
    cache, checkpoint = setup_run(tmp_path)
    texts = ["document a"]
    list(encode_cached(texts, encoder=lambda batch: np.ones((len(batch), 3)),
                       cache=cache, checkpoint_path=checkpoint))
    for path in (tmp_path / "cache").glob("*/vectors.npy"):
        path.unlink()
    with pytest.raises(ValueError):
        list(encode_cached(texts, encoder=lambda _: pytest.fail("completed data must be verified"),
                           cache=cache, checkpoint_path=checkpoint))


def test_invalid_encoder_output_never_advances_checkpoint(tmp_path):
    cache, checkpoint = setup_run(tmp_path)
    with pytest.raises(ValueError):
        list(encode_cached(["document a"], encoder=lambda _: [[float("nan")] * 3],
                           cache=cache, checkpoint_path=checkpoint))
    assert not checkpoint.exists()
