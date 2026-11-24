"""Release-bound retrieval keeps ranking, hydration and degradation together."""

import asyncio
import sqlite3
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from rag_release.dense import point_id
from rag_release.dense_resource import VerifiedDenseCollection
from tests.integration.test_dense_resource import MetadataClient
from rag_release.manifest import ReleaseManifest
from rag_release.serving_retrieval import ReleaseRetriever
from rag_release.sparse import VerifiedSparseArtifact
from tests.integration.test_verified_sparse_resource import resource_source as resource_source


@pytest.fixture
def adapter(resource_source):
    path, manifest, _ = resource_source
    resource = VerifiedSparseArtifact(path, manifest=manifest)
    data = manifest.model_dump(exclude={"release_id"})
    data["qdrant"]["collection"] = MetadataClient(resource).name
    manifest = ReleaseManifest.create(**data)
    resource = VerifiedSparseArtifact(path, manifest=manifest)
    with sqlite3.connect(path) as connection:
        ids = [
            r[0]
            for r in connection.execute("SELECT chunk_id FROM chunks ORDER BY chunk_id LIMIT 2")
        ]
    documents = resource.hydrate(ids)
    calls = []
    points = [
        SimpleNamespace(
            id=point_id(cid),
            score=0.9 - i * 0.1,
            payload={"chunk_id": cid, "doc_id": documents[cid]["doc_id"]},
        )
        for i, cid in enumerate(ids)
    ]

    class Client(MetadataClient):
        fail = False

        def query_points(self, **kwargs):
            if self.fail:
                raise RuntimeError("dense unavailable")
            calls.append(kwargs)
            return SimpleNamespace(points=points)

    def encode(query, *, spec):
        assert spec == manifest.embedding and query.strip()
        result = np.zeros(spec.dimensions, dtype=np.float32)
        result[0] = 1
        return result

    def rerank(query, texts, *, spec, top_n):
        assert spec == manifest.reranker
        assert texts and query.strip()
        return [(i, 0.8 - i * 0.1) for i in reversed(range(min(top_n, len(texts))))]

    client = Client(resource)
    verified = VerifiedDenseCollection(client, sparse=resource)
    value = ReleaseRetriever(
        manifest=manifest, sparse=resource, qdrant=verified, encode_query=encode, rerank=rerank
    )
    return SimpleNamespace(
        value=value, manifest=manifest, ids=ids, points=points, calls=calls, client=client
    )


def test_dense_uses_the_physical_release_and_checks_payload_against_sqlite(adapter):
    hits = adapter.value.dense_retrieve("HPG", 2)
    assert [r[0] for r in hits] == adapter.ids
    assert adapter.calls[0]["collection_name"] == adapter.manifest.qdrant.collection
    assert adapter.calls[0]["limit"] == 2
    assert adapter.calls[0]["with_vectors"] is False
    with pytest.raises((AttributeError, TypeError)):
        adapter.value.manifest = None


@pytest.mark.parametrize("kind", ["wrong_shape", "nan", "zero", "unnormalized"])
def test_invalid_query_vector_is_refused_before_qdrant(adapter, kind):
    vector = np.zeros(adapter.manifest.embedding.dimensions, dtype=np.float32)
    vector[0] = 1
    if kind == "wrong_shape":
        vector = vector[:-1]
    if kind == "nan":
        vector[0] = np.nan
    if kind == "zero":
        vector[0] = 0
    if kind == "unnormalized":
        vector[0] = 2
    value = replace(adapter.value, encode_query=lambda *_args, **_kwargs: vector)
    with pytest.raises(ValueError):
        value.dense_retrieve("HPG", 2)
    assert adapter.calls == []


@pytest.mark.parametrize(
    "kind", ["wrong_doc", "unknown_chunk", "wrong_point_id", "duplicate", "nonfinite"]
)
def test_dense_corruption_is_refused(adapter, kind):
    first = adapter.points[0]
    if kind == "wrong_doc":
        first.payload["doc_id"] = "other-doc"
    if kind == "unknown_chunk":
        first.payload["chunk_id"] = "f" * 64
    if kind == "wrong_point_id":
        first.id = point_id("f" * 64)
    if kind == "duplicate":
        adapter.points[1] = first
    if kind == "nonfinite":
        first.score = float("nan")
    with pytest.raises(ValueError):
        adapter.value.dense_retrieve("HPG", 2)


def test_fusion_hydrates_original_sources_with_score_kind_and_release(adapter):
    result = adapter.value.fuse_and_rerank("HPG", [[(cid, 1.0) for cid in adapter.ids]])
    assert result.degraded == ()
    assert [s.chunk_id for s in result.sources] == list(reversed(adapter.ids))
    assert all(
        s.score_kind == "cohere"
        and s.release_id == adapter.manifest.release_id
        and s.doc_id
        and s.text
        and s.published_at
        and s.year <= 2024
        for s in result.sources
    )


@pytest.mark.parametrize(
    "output", ["failure", [(999, 0.5)], [(0, float("nan"))], [(0, 0.5), (0, 0.4)], [(0, 1.1)]]
)
def test_reranker_failure_or_invalid_response_preserves_rrf(adapter, output):
    def rerank(*_args, **_kwargs):
        if output == "failure":
            raise RuntimeError("unavailable")
        return output

    value = replace(adapter.value, rerank=rerank)
    result = value.fuse_and_rerank("HPG", [[(cid, 1.0) for cid in adapter.ids]])
    assert result.degraded == ("rerank",)
    assert [s.chunk_id for s in result.sources] == adapter.ids
    assert all(s.score_kind == "rrf" for s in result.sources)
    assert result.sources[0].score == pytest.approx(1 / 61)


def test_missing_metadata_and_mixed_release_are_refused(adapter):
    with pytest.raises(ValueError):
        adapter.value.fuse_and_rerank("HPG", [[("f" * 64, 1.0)]])
    data = adapter.manifest.model_dump(exclude={"release_id"})
    data["retrieval"]["rrf_k"] += 1
    with pytest.raises(ValueError):
        replace(adapter.value, manifest=ReleaseManifest.create(**data))


def test_empty_rankings_skip_reranker_and_cancellation_is_not_degradation(adapter):
    def cancelled(*_args, **_kwargs):
        raise asyncio.CancelledError()

    value = replace(adapter.value, rerank=cancelled)
    assert value.fuse_and_rerank("HPG", [[]]).sources == ()
    with pytest.raises(asyncio.CancelledError):
        value.fuse_and_rerank("HPG", [[(adapter.ids[0], 1.0)]])


@pytest.mark.asyncio
async def test_shared_orchestration_reports_dense_degradation_without_mixing_settings(adapter):
    adapter.client.fail = True
    value = adapter.value
    result = await value.retrieve("HPG", ["HPG", "HPG"], run_sync=asyncio.to_thread)
    assert "dense" in result.degraded
    assert result.sources and all(
        s.release_id == adapter.manifest.release_id for s in result.sources
    )


def test_unverified_dense_client_cannot_enter_release_retriever(adapter):
    with pytest.raises(ValueError):
        replace(adapter.value, qdrant=object())
