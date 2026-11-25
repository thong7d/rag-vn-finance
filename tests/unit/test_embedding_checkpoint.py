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


def test_legacy_batch_replay_backfills_rows_without_encoder_before_delta(tmp_path):
    cache, checkpoint = setup_run(tmp_path)
    values = np.eye(3, dtype=np.float32)[:2]
    cache.write(['old a', 'old b'], values)
    assert cache.load(['old a']) is None
    list(encode_cached(['old a', 'old b'], cache=cache, checkpoint_path=checkpoint,
                       encoder=lambda _: pytest.fail('Base replay must not encode'), backfill_rows=True))
    np.testing.assert_array_equal(cache.load(['old a']), values[:1])
    calls = []

    def encoder(texts):
        calls.extend(texts)
        return np.eye(3, dtype=np.float32)[2:]

    result = np.concatenate(list(encode_cached(
        ['old a', 'new c'], cache=cache, checkpoint_path=tmp_path / 'delta.json', encoder=encoder)))
    assert calls == ['passage: new c']
    np.testing.assert_array_equal(result, np.eye(3, dtype=np.float32)[[0, 2]])


def test_legacy_backfill_refuses_missing_batch_before_any_encoder_or_row_write(tmp_path):
    cache, checkpoint = setup_run(tmp_path)
    cache.write(['old a', 'old b'], np.eye(3, dtype=np.float32)[:2])
    with pytest.raises(ValueError, match='complete batch cache'):
        list(encode_cached(['old a', 'old b', 'missing'], cache=cache,
                           checkpoint_path=checkpoint, backfill_rows=True,
                           encoder=lambda _: pytest.fail('Backfill must never encode')))
    assert cache.load(['old a']) is None
    assert not checkpoint.exists()


def test_backfill_refuses_batch_disappearing_after_preflight(tmp_path, monkeypatch):
    cache, checkpoint = setup_run(tmp_path)
    cache.write(['a', 'b'], np.eye(3, dtype=np.float32)[:2])
    load = cache.load
    reads = 0

    def disappearing(texts):
        nonlocal reads
        reads += 1
        return load(texts) if reads == 1 else None

    monkeypatch.setattr(cache, 'load', disappearing)
    with pytest.raises(ValueError, match='complete batch cache'):
        list(encode_cached(['a', 'b'], cache=cache, checkpoint_path=checkpoint,
                           backfill_rows=True, encoder=lambda _: pytest.fail('Must not encode')))
    assert not checkpoint.exists()


def test_backfill_rejects_conflicting_duplicate_vectors_in_legacy_batch(tmp_path):
    cache, checkpoint = setup_run(tmp_path)
    cache.write(['same', 'same'], np.eye(3, dtype=np.float32)[:2])
    with pytest.raises(ValueError, match='Conflicting legacy vectors'):
        list(encode_cached(['same', 'same'], cache=cache, checkpoint_path=checkpoint,
                           backfill_rows=True, encoder=lambda _: pytest.fail('Must not encode')))
    assert cache.load(['same']) is None
    assert not checkpoint.exists()


def test_duplicate_inputs_encode_once_and_warm_replay_does_not_write_rows(tmp_path, monkeypatch):
    cache, checkpoint = setup_run(tmp_path)
    calls = []

    def encoder(texts):
        calls.extend(texts)
        return np.array([[1, 0, 0]], dtype=np.float32)

    values = np.concatenate(list(encode_cached(
        ['same', 'same'], cache=cache, checkpoint_path=checkpoint, encoder=encoder)))
    assert calls == ['passage: same']
    np.testing.assert_array_equal(values, [[1, 0, 0], [1, 0, 0]])
    monkeypatch.setattr(cache, 'write', lambda *_: pytest.fail('Warm batch must not write row cache'))
    replay = np.concatenate(list(encode_cached(
        ['same', 'same'], cache=cache, checkpoint_path=checkpoint,
        encoder=lambda _: pytest.fail('Warm replay must not encode'))))
    np.testing.assert_array_equal(values, replay)


@pytest.mark.parametrize('change', ['revision', 'prefix', 'chunker'])
def test_row_reuse_never_crosses_encoder_or_chunker_identity(tmp_path, change):
    cache, checkpoint = setup_run(tmp_path)
    texts = ['old a', 'old b']
    list(encode_cached(texts, cache=cache, checkpoint_path=checkpoint,
                       encoder=lambda batch: np.ones((len(batch), 3))))
    settings = cache.embedding.model_dump(mode='json')
    if change == 'revision':
        settings['revision'] = '9' * 40
    elif change == 'prefix':
        settings['passage_prefix'] = 'different: '
    changed = EmbeddingCache(cache.root, EmbeddingSpec.model_validate(settings),
                             'b' * 64 if change == 'chunker' else 'a' * 64)
    calls = []

    def encoder(batch):
        calls.extend(batch)
        return np.ones((len(batch), 3))

    list(encode_cached(texts, cache=changed, checkpoint_path=tmp_path / 'new.json', encoder=encoder))
    assert calls == [changed.embedding.passage_prefix + text for text in texts]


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
