"""Startup verifies dense membership using only bounded ID/doc metadata."""

import copy
import sqlite3
import threading
from types import SimpleNamespace

import pytest
from qdrant_client import models

from rag_release.dense import point_id
from rag_release.dense_resource import VerifiedDenseCollection
from rag_release.manifest import ReleaseManifest, canonical_hash
from rag_release.sparse import VerifiedSparseArtifact
from tests.integration.test_verified_sparse_resource import resource_source as resource_source


class MetadataClient:
    def __init__(self, sparse):
        manifest = sparse.manifest
        report = sparse.chunk_report
        fingerprint = canonical_hash(
            {
                "schema_version": 1,
                "config_sha256": report.config_sha256,
                "chunks_sha256": report.chunks_sha256,
                "vectors_sha256": manifest.qdrant.vectors_sha256,
                "distance": "Dot",
            }
        )
        self.name = "vn_finance_release_" + fingerprint[:32]
        self.metadata = {
            "schema_version": 1,
            "artifact_fingerprint": fingerprint,
            "state": "complete",
            "chunks_sha256": report.chunks_sha256,
            "vectors_sha256": manifest.qdrant.vectors_sha256,
            "chunk_ids_sha256": report.chunk_ids_sha256,
            "config_sha256": report.config_sha256,
        }
        self.dimension = manifest.embedding.dimensions
        self.distance = models.Distance.DOT
        self.datatype = None
        self.status = models.CollectionStatus.GREEN
        self.points = []
        self.calls = []
        self.physical = True
        self.approximate_count = 999999
        self.repeat_cursor = False
        self.after_scroll = lambda: None
        # This fixture reads only test-owned metadata.
        with sqlite3.connect(sparse._path) as connection:
            for cid, doc in connection.execute(
                "SELECT chunk_id, doc_id FROM chunks ORDER BY chunk_id"
            ):
                self.points.append(
                    SimpleNamespace(id=point_id(cid), payload={"chunk_id": cid, "doc_id": doc})
                )

    def get_collections(self):
        return SimpleNamespace(
            collections=[SimpleNamespace(name=self.name)] if self.physical else []
        )

    def get_collection(self, _name):
        return SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=models.VectorParams(
                        size=self.dimension, distance=self.distance, datatype=self.datatype
                    )
                ),
                metadata=copy.deepcopy(self.metadata),
            ),
            status=self.status,
            points_count=self.approximate_count,
        )

    def count(self, _name, *, exact):
        assert exact is True
        return SimpleNamespace(count=len(self.points))

    def scroll(self, _name, *, limit, offset, with_payload, with_vectors):
        assert with_vectors is False and with_payload == ["chunk_id", "doc_id"]
        self.calls.append(limit)
        start = offset or 0
        batch = self.points[start : start + limit]
        next_offset = start + len(batch) if start + len(batch) < len(self.points) else None
        self.after_scroll()
        return batch, 1 if self.repeat_cursor else next_offset

    def query_points(self, **kwargs):
        return kwargs


@pytest.fixture
def dense_source(resource_source):
    path, manifest, _ = resource_source
    sparse = VerifiedSparseArtifact(path, manifest=manifest)
    client = MetadataClient(sparse)
    data = manifest.model_dump(exclude={"release_id"})
    data["qdrant"]["collection"] = client.name
    manifest = ReleaseManifest.create(**data)
    sparse = VerifiedSparseArtifact(path, manifest=manifest)
    return sparse, client


def test_verifier_ignores_approximate_count_and_never_hydrates_text(dense_source, monkeypatch):
    sparse, client = dense_source
    monkeypatch.setattr(
        VerifiedSparseArtifact, "hydrate", lambda *_: pytest.fail("No text preload")
    )
    verified = VerifiedDenseCollection(client, sparse=sparse, batch_size=3)
    assert len(client.calls) > 1 and set(client.calls) == {3}
    assert verified.manifest == sparse.manifest
    assert verified.point_count == sparse.manifest.chunk_count
    assert (
        verified.query_points(collection_name=client.name, query=[1])["collection_name"]
        == client.name
    )
    with pytest.raises(ValueError):
        verified.query_points(collection_name="alias", query=[1])
    with pytest.raises((AttributeError, TypeError)):
        verified.point_count = 0


@pytest.mark.parametrize(
    "kind",
    [
        "alias",
        "dimension",
        "distance",
        "datatype",
        "state",
        "fingerprint",
        "doc_id",
        "point_id",
        "unknown_id",
        "duplicate",
        "missing",
        "cursor",
        "not_green",
    ],
)
def test_invalid_or_incomplete_dense_resources_are_refused(dense_source, kind):
    sparse, client = dense_source
    if kind == "alias":
        client.physical = False
    elif kind == "dimension":
        client.dimension += 1
    elif kind == "datatype":
        client.datatype = models.Datatype.FLOAT16
    elif kind == "distance":
        client.distance = models.Distance.COSINE
    elif kind == "state":
        client.metadata["state"] = "building"
    elif kind == "fingerprint":
        client.metadata["artifact_fingerprint"] = "f" * 64
    elif kind == "doc_id":
        client.points[0].payload["doc_id"] = "wrong"
    elif kind == "point_id":
        client.points[0].id = "wrong"
    elif kind == "unknown_id":
        client.points[0].payload["chunk_id"] = "f" * 64
    elif kind == "duplicate":
        client.points[1] = client.points[0]
    elif kind == "missing":
        client.points.pop()
    elif kind == "cursor":
        client.repeat_cursor = True
    elif kind == "not_green":
        client.status = models.CollectionStatus.RED
    with pytest.raises(ValueError):
        VerifiedDenseCollection(client, sparse=sparse, batch_size=3)


def test_metadata_change_during_scan_is_refused(dense_source):
    sparse, client = dense_source
    client.after_scroll = lambda: client.metadata.update(state="building")
    with pytest.raises(ValueError):
        VerifiedDenseCollection(client, sparse=sparse, batch_size=3)


def test_cancelled_initialization_stops_before_remote_io(dense_source):
    sparse, client = dense_source
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(InterruptedError):
        VerifiedDenseCollection(client, sparse=sparse, cancelled=cancelled)
    assert client.calls == []


def test_initialization_deadline_stops_before_scanning(dense_source, monkeypatch):
    import rag_release.dense_resource as module

    sparse, client = dense_source
    clock = iter([0.0, 2.0])
    original_clock = module.time.monotonic
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    import time
    assert time.monotonic is original_clock
    with pytest.raises(TimeoutError):
        VerifiedDenseCollection(client, sparse=sparse, max_seconds=1)
    assert client.calls == []


def test_cancellation_after_a_page_never_publishes_a_resource(dense_source):
    sparse, client = dense_source
    cancelled = threading.Event()
    client.after_scroll = cancelled.set
    with pytest.raises(InterruptedError):
        VerifiedDenseCollection(client, sparse=sparse, batch_size=3, cancelled=cancelled)
    assert len(client.calls) == 1


def test_empty_nonterminal_page_is_refused(dense_source):
    sparse, client = dense_source
    client.scroll = lambda *_args, **_kwargs: ([], "again")
    with pytest.raises(ValueError):
        VerifiedDenseCollection(client, sparse=sparse)
