"""Read-only startup attestation of physical Qdrant configuration and ID/doc membership."""
import math
import time
from dataclasses import dataclass, field

from qdrant_client import models

from rag_release.dense import point_id
from rag_release.manifest import ReleaseManifest, canonical_hash
from rag_release.sparse import VerifiedSparseArtifact


@dataclass(frozen=True, init=False)
class VerifiedDenseCollection:
    manifest: ReleaseManifest
    point_count: int
    chunk_ids_sha256: str
    artifact_fingerprint: str
    _client: object = field(repr=False, compare=False)

    def __init__(self, client, *, sparse: VerifiedSparseArtifact, batch_size=500,
                 max_seconds=120.0, cancelled=None):
        if type(batch_size) is not int or not 1 <= batch_size <= 500:
            raise ValueError("Dense verification batch size must be between 1 and 500")
        if (isinstance(max_seconds, bool) or not isinstance(max_seconds, (int, float))
                or not math.isfinite(max_seconds) or not 0 < max_seconds <= 300):
            raise ValueError("Dense verification deadline must be within 300 seconds")
        deadline = time.monotonic() + max_seconds

        def checkpoint():
            if cancelled is not None and cancelled.is_set():
                raise InterruptedError("Dense initialization cancelled")
            if time.monotonic() >= deadline:
                raise TimeoutError("Dense verification deadline exceeded")

        manifest, source = sparse.manifest, sparse.chunk_report
        fingerprint = canonical_hash({
            "schema_version": 1, "config_sha256": source.config_sha256,
            "chunks_sha256": source.chunks_sha256, "vectors_sha256": manifest.qdrant.vectors_sha256,
            "distance": "Dot",
        })
        name = manifest.qdrant.collection
        if name != "vn_finance_release_" + fingerprint[:32]:
            raise ValueError("Dense physical collection identity mismatch")
        metadata = {
            "schema_version": 1, "artifact_fingerprint": fingerprint, "state": "complete",
            "chunks_sha256": source.chunks_sha256, "vectors_sha256": manifest.qdrant.vectors_sha256,
            "chunk_ids_sha256": manifest.qdrant.chunk_ids_sha256, "config_sha256": source.config_sha256,
        }

        def verify_state():
            checkpoint()
            if name not in {item.name for item in client.get_collections().collections}:
                raise ValueError("Dense release must be a physical collection, not an alias")
            checkpoint()
            state = client.get_collection(name)
            checkpoint()
            params = state.config.params.vectors
            actual = state.config.metadata or {}
            if (not isinstance(params, models.VectorParams)
                    or params.size != manifest.embedding.dimensions or params.distance != models.Distance.DOT
                    or params.datatype not in {None, models.Datatype.FLOAT32}
                    or state.status != models.CollectionStatus.GREEN
                    or canonical_hash({key: actual.get(key) for key in metadata}) != canonical_hash(metadata)):
                raise ValueError("Dense release configuration or completed provenance mismatch")
            count = client.count(name, exact=True).count
            checkpoint()
            if type(count) is not int or count != manifest.chunk_count:
                raise ValueError("Dense exact count differs from manifest")

        verify_state()
        seen, cursors, offset = set(), set(), None
        while True:
            checkpoint()
            points, next_offset = client.scroll(
                name, limit=batch_size, offset=offset,
                with_vectors=False, with_payload=["chunk_id", "doc_id"],
            )
            checkpoint()
            if len(points) > batch_size or (not points and next_offset is not None):
                raise ValueError("Dense pagination made no bounded progress")
            identifiers = []
            payloads = []
            for point in points:
                payload = point.payload
                if not isinstance(payload, dict) or set(payload) != {"chunk_id", "doc_id"}:
                    raise ValueError("Invalid dense membership payload")
                identifier = payload["chunk_id"]
                if (not isinstance(identifier, str) or identifier in seen
                        or str(point.id) != point_id(identifier)):
                    raise ValueError("Unexpected or duplicate dense point identity")
                seen.add(identifier)
                if len(seen) > manifest.chunk_count:
                    raise ValueError("Dense scan exceeds the manifest count")
                identifiers.append(identifier)
                payloads.append(payload)
            for start in range(0, len(identifiers), 100):
                checkpoint()
                part = identifiers[start:start+100]
                expected = sparse.document_ids(part)
                if (set(expected) != set(part) or any(
                    expected[payload["chunk_id"]] != payload["doc_id"]
                    for payload in payloads[start:start+100]
                )):
                    raise ValueError("Dense membership differs from SQLite")
            if next_offset is None:
                break
            marker = str(next_offset)
            if marker in cursors:
                raise ValueError("Dense pagination cursor repeated")
            cursors.add(marker)
            offset = next_offset
        identity = canonical_hash(sorted(seen))
        if len(seen) != manifest.chunk_count or identity != manifest.qdrant.chunk_ids_sha256:
            raise ValueError("Dense ID set differs from manifest")
        verify_state()
        for key, value in (
            ("manifest", manifest), ("point_count", len(seen)), ("chunk_ids_sha256", identity),
            ("artifact_fingerprint", fingerprint), ("_client", client),
        ):
            object.__setattr__(self, key, value)

    def query_points(self, *, collection_name, **kwargs):
        if collection_name != self.manifest.qdrant.collection:
            raise ValueError("Cannot query a different release collection")
        return self._client.query_points(collection_name=collection_name, **kwargs)
