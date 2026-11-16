"""Real Qdrant candidates are isolated, verified and immutable after completion."""
import json
import os
from uuid import uuid4

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from rag_release.chunk_config import ChunkBuildConfig
from rag_release.chunking import chunk_documents
from rag_release.corpus import validate_records
from rag_release.dense import build_dense, point_id
from rag_release.embedding import embed_chunks
from rag_release.io import write_chunks
from rag_release.manifest import canonical_bytes, canonical_hash, file_sha256
from tests.unit.test_chunk_pipeline import WordTokenizer, configuration
from tests.unit.test_corpus_pipeline import article


@pytest.fixture
def candidate(tmp_path):
    spec, embedding = configuration()
    config = ChunkBuildConfig(chunker=spec, embedding=embedding.model_copy(update={"dimensions": 4, "batch_size": 2}))
    docs = validate_records([article("doc-" + uuid4().hex, content=" ".join(
        f"Historical evidence number {index} remained intact." for index in range(60)
    ))])
    chunks = tmp_path / "chunks"
    write_chunks(chunk_documents(docs.documents, spec=spec, embedding=config.embedding, tokenizer=WordTokenizer()),
                 chunks, {"operation": "chunk", "corpus_sha256": docs.fingerprint,
                          "config_sha256": canonical_hash(config.model_dump(mode="json")),
                          "implementation_sha256": "a" * 64})
    vectors = tmp_path / "vectors"
    embed_chunks(chunks, config=config, cache_directory=tmp_path / "cache",
                 checkpoint_path=tmp_path / "checkpoint.json", output=vectors,
                 encoder=lambda texts: np.array([[1, len(text), 3, 4] for text in texts], dtype=np.float32))
    url = os.environ.get("QDRANT_TEST_URL")
    if url:
        assert url.startswith("http://127.0.0.1:") or url.startswith("http://localhost:")
    client = QdrantClient(url=url, timeout=10, check_compatibility=False) if url else QdrantClient(":memory:")
    try:
        yield client, chunks, vectors, config, tmp_path
    finally:
        for item in client.get_collections().collections:
            # Every test uses a fresh content fingerprint and only removes its own candidate.
            if item.name in getattr(client, "_test_owned_candidates", set()):
                client.delete_collection(item.name)
        client.close()


def build(candidate):
    client, chunks, vectors, config, root = candidate
    report = build_dense(client, chunks, vectors, config=config, output=root / "dense", batch_size=4)
    client._test_owned_candidates = {report["collection"]}
    return report


def test_candidate_matches_every_chunk_and_vector_and_identical_build_reuses_it(candidate):
    client, chunks, vectors, config, root = candidate
    report = build(candidate)
    assert report == build(candidate)
    state = client.get_collection(report["collection"])
    assert state.points_count == report["point_count"] > 4
    assert state.config.params.vectors.distance == models.Distance.DOT
    assert state.config.metadata["state"] == "complete"
    ids = [json.loads(line) for line in (vectors / "chunk_ids.jsonl").read_text().splitlines()]
    matrix = np.load(vectors / "vectors.npy", allow_pickle=False)
    points = client.retrieve(report["collection"], [point_id(identifier) for identifier in ids], with_vectors=True)
    by_id = {p.payload["chunk_id"]: p for p in points}
    assert set(by_id) == set(ids)
    for index, identifier in enumerate(ids):
        assert np.array_equal(np.asarray(by_id[identifier].vector, dtype=np.float32), matrix[index])
        assert set(by_id[identifier].payload) == {"chunk_id", "doc_id"}
    assert report["chunk_ids_sha256"] == canonical_hash(sorted(ids))


@pytest.mark.parametrize("corruption", ["vector", "missing_point", "payload"])
def test_completed_candidates_are_never_silently_repaired(candidate, corruption):
    client, chunks, vectors, config, root = candidate
    report = build(candidate)
    points, _ = client.scroll(report["collection"], limit=1, with_vectors=True)
    first = points[0]
    if corruption == "vector":
        client.upsert(report["collection"], [models.PointStruct(id=first.id, vector=[1, 0, 0, 0], payload=first.payload)], wait=True)
    elif corruption == "missing_point":
        client.delete(report["collection"], models.PointIdsList(points=[first.id]), wait=True)
    else:
        client.set_payload(report["collection"], {"doc_id": "wrong-document"}, points=[first.id], wait=True)
    with pytest.raises(ValueError):
        build_dense(client, chunks, vectors, config=config, output=root / "second")
    assert not (root / "second").exists()


def test_corrupt_embedding_file_is_refused_before_collection_creation(candidate):
    client, chunks, vectors, config, root = candidate
    path = vectors / "vectors.npy"
    with path.open("r+b") as stream:
        stream.seek(-4, 2)
        stream.write(b"bad!")
    with pytest.raises(ValueError):
        build(candidate)
    assert not client.get_collections().collections
    assert not (root / "dense").exists()


def test_nonfinite_vectors_are_refused_even_if_outer_file_checksum_was_recomputed(candidate):
    client, chunks, vectors, config, root = candidate
    path = vectors / "vectors.npy"
    values = np.load(path, allow_pickle=False)
    values[-1, 0] = np.nan
    np.save(path, values, allow_pickle=False)
    report = json.loads((vectors / "report.json").read_bytes())
    report["vectors_sha256"] = file_sha256(path)
    (vectors / "report.json").write_bytes(canonical_bytes(report))
    with pytest.raises(ValueError):
        build(candidate)
    assert not client.get_collections().collections


def test_interrupted_build_keeps_only_unpublished_candidate_and_resumes_identical_input(candidate, monkeypatch):
    client, chunks, vectors, config, root = candidate
    original = client.upsert
    def interrupted(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("injected upload interruption")
    with monkeypatch.context() as patch:
        patch.setattr(client, "upsert", interrupted)
        with pytest.raises(RuntimeError):
            build(candidate)
    collection = client.get_collections().collections[0].name
    client._test_owned_candidates = {collection}
    state = client.get_collection(collection)
    assert state.points_count == 4 and state.config.metadata["state"] == "building"
    assert not (root / "dense").exists()
    assert build(candidate)["collection"] == collection
    assert client.get_collection(collection).config.metadata["state"] == "complete"

def test_candidate_uses_exact_count_when_collection_statistics_are_stale(candidate, monkeypatch):
    client, *_ = candidate
    expected = build(candidate)
    original = client.get_collection
    def stale_statistics(*args, **kwargs):
        return original(*args, **kwargs).model_copy(update={"points_count": 0})
    monkeypatch.setattr(client, "get_collection", stale_statistics)
    assert build(candidate) == expected
