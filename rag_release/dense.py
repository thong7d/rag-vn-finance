"""Build and fully verify isolated Qdrant candidates; never mutate completed releases."""
import os
import tempfile
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import models

from rag_release.io import publish_directory
from rag_release.manifest import canonical_bytes, canonical_hash, file_sha256
from rag_release.vector_source import read_vectors


def point_id(chunk_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, "urn:vn-finance:chunk:" + chunk_id))


def _verify_collection(client, name, chunks, values, fingerprint):
    state = client.get_collection(name)
    params = state.config.params.vectors
    if (not isinstance(params, models.VectorParams) or params.size != values.shape[1]
            or params.distance != models.Distance.DOT or client.count(name, exact=True).count != len(chunks)
            or (state.config.metadata or {}).get("artifact_fingerprint") != fingerprint):
        raise ValueError("Qdrant candidate configuration, count or identity mismatch")
    expected = {identifier: (index, document) for index, (identifier, document) in enumerate(chunks)}
    seen, offset = set(), None
    while True:
        points, offset = client.scroll(name, limit=128, offset=offset, with_payload=True, with_vectors=True)
        for point in points:
            payload = point.payload or {}
            identifier = payload.get("chunk_id")
            if identifier not in expected or identifier in seen:
                raise ValueError("Qdrant candidate has unexpected or duplicate chunk IDs")
            index, document = expected[identifier]
            if (str(point.id) != point_id(identifier)
                    or payload != {"chunk_id": identifier, "doc_id": document}
                    or not np.array_equal(np.asarray(point.vector, dtype=np.float32), values[index])):
                raise ValueError("Qdrant candidate payload or vector mismatch")
            seen.add(identifier)
        if offset is None:
            break
    if len(seen) != len(chunks):
        raise ValueError("Qdrant candidate is incomplete")


def build_dense(client, chunks_directory, vectors_directory, *, config, output, batch_size=64):
    if type(batch_size) is not int or not 1 <= batch_size <= 256:
        raise ValueError("Upload batch size must be between 1 and 256")
    source, vectors, chunks, values = read_vectors(chunks_directory, vectors_directory, config=config)
    fingerprint = canonical_hash({
        "schema_version": 1, "config_sha256": source.config_sha256, "chunks_sha256": source.chunks_sha256,
        "vectors_sha256": vectors.vectors_sha256, "distance": "Dot",
    })
    name = "vn_finance_release_" + fingerprint[:32]
    metadata = {"schema_version": 1, "artifact_fingerprint": fingerprint, "state": "building",
                "chunks_sha256": source.chunks_sha256, "vectors_sha256": vectors.vectors_sha256,
                "chunk_ids_sha256": source.chunk_ids_sha256, "config_sha256": source.config_sha256}
    if len({point_id(identifier) for identifier, _ in chunks}) != len(chunks):
        raise ValueError("Qdrant point ID collision")
    if client.collection_exists(name):
        current = client.get_collection(name).config.metadata or {}
        if current != metadata and current != {**metadata, "state": "complete"}:
            raise ValueError("An existing collection has different provenance")
        complete = current["state"] == "complete"
    else:
        client.create_collection(name, vectors_config=models.VectorParams(
            size=config.embedding.dimensions, distance=models.Distance.DOT,
        ), on_disk_payload=True, metadata=metadata)
        complete = False
    if not complete:
        for start in range(0, len(chunks), batch_size):
            points = [models.PointStruct(
                id=point_id(identifier), vector=values[index].tolist(),
                payload={"chunk_id": identifier, "doc_id": document},
            ) for index, (identifier, document) in enumerate(chunks[start:start + batch_size], start=start)]
            client.upsert(name, points, wait=True)
    _verify_collection(client, name, chunks, values, fingerprint)
    if file_sha256(Path(vectors_directory) / "vectors.npy") != vectors.vectors_sha256:
        raise ValueError("Embedding matrix changed during upload")
    if not complete:
        client.update_collection(name, metadata={**metadata, "state": "complete"})
    report = {
        "schema_version": 1, "operation": "build-dense", "collection": name,
        "artifact_fingerprint": fingerprint, "point_count": len(chunks),
        "chunk_ids_sha256": source.chunk_ids_sha256, "vectors_sha256": vectors.vectors_sha256,
        "corpus_sha256": source.corpus_sha256, "chunks_sha256": source.chunks_sha256,
        "config_sha256": source.config_sha256, "dimensions": vectors.dimensions, "distance": "Dot",
        "implementation_sha256": canonical_hash({
            item: file_sha256(Path(__file__).parent / item)
            for item in ["dense.py", "vector_source.py", "chunk_source.py", "manifest.py"]
        }),
    }
    output = Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dense-", dir=output.parent) as temporary:
        staging = Path(temporary)
        with (staging / "report.json").open("wb") as stream:
            stream.write(canonical_bytes(report))
            stream.flush()
            os.fsync(stream.fileno())
        publish_directory(staging, output)
    return report
