"""Embedding cache entries bind ordered source texts and immutable encoder configuration."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest

import rag_release.cache as cache_module
from rag_release.cache import EmbeddingCache
from rag_release.manifest import EmbeddingSpec
from test_release_manifest import payload


TEXTS = ["Doanh thu tăng trưởng.", "Lợi nhuận giảm."]
VECTORS = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 2.0]], dtype=np.float64)
CHUNKER_FINGERPRINT = "a" * 64


@pytest.fixture
def embedding_spec():
    data = payload()["embedding"]
    data["dimensions"] = 3
    return EmbeddingSpec.model_validate(data)


def cache_at(root: Path, embedding: EmbeddingSpec, chunker=CHUNKER_FINGERPRINT):
    return EmbeddingCache(root=root, embedding=embedding, chunker_fingerprint=chunker)


def test_same_inputs_reuse_normalized_float32_vectors(tmp_path, embedding_spec):
    cache = cache_at(tmp_path, embedding_spec)
    entry = cache.write(TEXTS, VECTORS)

    assert entry.is_dir()
    assert (entry / "vectors.npy").is_file()
    assert (entry / "metadata.json").is_file()
    loaded = cache_at(tmp_path, embedding_spec).load(list(TEXTS))
    assert loaded is not None
    assert loaded.dtype == np.float32
    np.testing.assert_allclose(loaded, [[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(np.linalg.norm(loaded, axis=1), np.ones(2))


@pytest.mark.parametrize("field,value", [
    ("model", "example/another-embedding-model"),
    ("revision", "9" * 40),
    ("query_prefix", "search: "),
    ("passage_prefix", "document: "),
    ("batch_size", 16),
    ("max_length", 256),
])
def test_encoder_configuration_changes_cannot_hit_old_vectors(tmp_path, embedding_spec, field, value):
    cache_at(tmp_path, embedding_spec).write(TEXTS, VECTORS)
    changed = embedding_spec.model_dump()
    changed[field] = value
    changed_spec = EmbeddingSpec.model_validate(changed)

    assert cache_at(tmp_path, changed_spec).load(TEXTS) is None


def test_chunker_configuration_change_cannot_hit_old_vectors(tmp_path, embedding_spec):
    cache_at(tmp_path, embedding_spec).write(TEXTS, VECTORS)

    assert cache_at(tmp_path, embedding_spec, chunker="b" * 64).load(TEXTS) is None


@pytest.mark.parametrize("changed_texts", [
    ["Doanh thu không tăng trưởng.", "Lợi nhuận giảm."],
    list(reversed(TEXTS)),
    TEXTS[:1],
    TEXTS + ["Thêm một đoạn mới."],
])
def test_source_text_or_order_change_cannot_hit_old_vectors(tmp_path, embedding_spec, changed_texts):
    cache_at(tmp_path, embedding_spec).write(TEXTS, VECTORS)

    assert cache_at(tmp_path, embedding_spec).load(changed_texts) is None


@pytest.mark.parametrize("invalid_vectors", [
    [[1.0, 2.0], [3.0, 4.0]],
    [[1.0, 2.0, 3.0]],
    [[1.0, float("nan"), 0.0], [1.0, 0.0, 0.0]],
    [[1.0, float("inf"), 0.0], [1.0, 0.0, 0.0]],
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
])
def test_invalid_vectors_are_rejected_before_publication(tmp_path, embedding_spec, invalid_vectors):
    cache = cache_at(tmp_path, embedding_spec)

    with pytest.raises(ValueError):
        cache.write(TEXTS, invalid_vectors)

    assert cache_at(tmp_path, embedding_spec).load(TEXTS) is None


def test_corrupt_vector_file_is_reported_instead_of_silently_reused(tmp_path, embedding_spec):
    cache = cache_at(tmp_path, embedding_spec)
    entry = cache.write(TEXTS, VECTORS)
    (entry / "vectors.npy").write_bytes(b"this is not a numpy array")

    with pytest.raises(ValueError):
        cache_at(tmp_path, embedding_spec).load(TEXTS)


def test_metadata_vector_hash_tampering_is_reported(tmp_path, embedding_spec):
    entry = cache_at(tmp_path, embedding_spec).write(TEXTS, VECTORS)
    metadata_path = entry / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["vectors_sha256"] == hashlib.sha256((entry / "vectors.npy").read_bytes()).hexdigest()
    metadata["vectors_sha256"] = "0" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError):
        cache_at(tmp_path, embedding_spec).load(TEXTS)


@pytest.mark.parametrize("missing_file", ["vectors.npy", "metadata.json"])
def test_incomplete_entry_is_never_reused(tmp_path, embedding_spec, missing_file):
    entry = cache_at(tmp_path, embedding_spec).write(TEXTS, VECTORS)
    (entry / missing_file).unlink()

    assert cache_at(tmp_path, embedding_spec).load(TEXTS) is None


def test_conflicting_vector_values_cannot_overwrite_a_completed_entry(tmp_path, embedding_spec):
    cache = cache_at(tmp_path, embedding_spec)
    entry = cache.write(TEXTS, VECTORS)
    original_files = {file.name: file.read_bytes() for file in entry.iterdir() if file.is_file()}

    with pytest.raises(ValueError):
        cache.write(TEXTS, [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])

    assert {file.name: file.read_bytes() for file in entry.iterdir() if file.is_file()} == original_files
    np.testing.assert_allclose(cache_at(tmp_path, embedding_spec).load(TEXTS),
                               [[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])


def test_equivalent_normalized_vectors_reuse_the_existing_entry(tmp_path, embedding_spec):
    cache = cache_at(tmp_path, embedding_spec)
    entry = cache.write(TEXTS, VECTORS)
    original_files = {file.name: file.read_bytes() for file in entry.iterdir() if file.is_file()}

    assert cache.write(list(TEXTS), VECTORS * 2) == entry
    assert {file.name: file.read_bytes() for file in entry.iterdir() if file.is_file()} == original_files


def test_numpy_cache_loading_explicitly_disables_pickle(tmp_path, embedding_spec, monkeypatch):
    cache_at(tmp_path, embedding_spec).write(TEXTS, VECTORS)
    original_load = np.load

    def require_safe_load(*args, **kwargs):
        assert kwargs.get("allow_pickle") is False, "cache must never enable numpy pickle loading"
        return original_load(*args, **kwargs)

    monkeypatch.setattr(np, "load", require_safe_load)

    loaded = cache_at(tmp_path, embedding_spec).load(TEXTS)
    assert loaded is not None
    np.testing.assert_allclose(loaded, [[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])


def test_interrupted_write_never_exposes_an_entry_to_readers(tmp_path, embedding_spec, monkeypatch):
    cache = cache_at(tmp_path, embedding_spec)
    original_save = np.save
    observed_during_write = []

    def interrupt_after_vector_write(*args, **kwargs):
        original_save(*args, **kwargs)
        observed_during_write.append(cache_at(tmp_path, embedding_spec).load(TEXTS))
        raise OSError("simulated disk failure before publication")

    monkeypatch.setattr(np, "save", interrupt_after_vector_write)
    with pytest.raises(OSError, match="simulated disk failure"):
        cache.write(TEXTS, VECTORS)

    assert observed_during_write == [None]
    assert cache_at(tmp_path, embedding_spec).load(TEXTS) is None

    monkeypatch.setattr(np, "save", original_save)
    entry = cache.write(TEXTS, VECTORS)
    assert entry.is_dir()
    assert cache_at(tmp_path, embedding_spec).load(TEXTS) is not None


@pytest.mark.parametrize("second_vectors,expected_failures", [
    (VECTORS.copy(), 0),
    (np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]), 1),
], ids=["same-values-reuse", "different-values-conflict"])
def test_concurrent_writers_publish_one_immutable_entry(
    tmp_path, embedding_spec, monkeypatch, second_vectors, expected_failures,
):
    ready_to_publish = Barrier(2)
    original_rename = cache_module.os.rename

    def publish_together(source, destination):
        # Both writers finish staging before either may publish the shared key.
        assert cache_at(tmp_path, embedding_spec).load(TEXTS) is None
        ready_to_publish.wait(timeout=10)
        return original_rename(source, destination)

    monkeypatch.setattr(cache_module.os, "rename", publish_together)
    inputs = [VECTORS, second_vectors]
    results = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        writes = [executor.submit(cache_at(tmp_path, embedding_spec).write, TEXTS, vectors)
                  for vectors in inputs]
        for write in writes:
            try:
                results.append(write.result(timeout=15))
            except ValueError:
                results.append(None)

    assert results.count(None) == expected_failures
    completed_entries = {entry for entry in results if entry is not None}
    assert len(completed_entries) == 1
    entry = completed_entries.pop()
    assert entry.is_dir()
    assert (entry / "vectors.npy").is_file()
    assert (entry / "metadata.json").is_file()
    loaded = cache_at(tmp_path, embedding_spec).load(TEXTS)
    assert loaded is not None
    winner = next(index for index, result in enumerate(results) if result is not None)
    expected = inputs[winner] / np.linalg.norm(inputs[winner], axis=1, keepdims=True)
    np.testing.assert_allclose(loaded, expected.astype(np.float32))


def test_writing_loaded_float32_vectors_is_idempotent(tmp_path, embedding_spec):
    # This direction changes by one float32 ULP if blindly normalized a second time.
    vectors = [[0.989583934594853, -1.1783036231148656, 0.7823503424176613],
               [0.0, 0.0, 1.0]]
    cache = cache_at(tmp_path, embedding_spec)
    entry = cache.write(TEXTS, vectors)
    original_files = {file.name: file.read_bytes() for file in entry.iterdir() if file.is_file()}
    loaded = cache_at(tmp_path, embedding_spec).load(TEXTS)
    assert loaded is not None
    assert loaded.dtype == np.float32

    assert cache.write(TEXTS, loaded) == entry
    assert {file.name: file.read_bytes() for file in entry.iterdir() if file.is_file()} == original_files
    np.testing.assert_array_equal(cache_at(tmp_path, embedding_spec).load(TEXTS), loaded)
