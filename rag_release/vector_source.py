"""Verify ordered embedding artifacts before touching any vector database."""
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field

from rag_release.chunk_source import iter_verified_chunks, read_chunk_report
from rag_release.manifest import FrozenModel, Sha256, canonical_hash, file_sha256


class VectorReport(FrozenModel):
    schema_version: Literal[1]
    operation: Literal["embed"]
    chunk_count: int = Field(gt=0)
    dimensions: int = Field(gt=0)
    dtype: Literal["float32"]
    corpus_sha256: Sha256
    chunks_sha256: Sha256
    chunk_ids_sha256: Sha256
    ordered_ids_sha256: Sha256
    ids_file_sha256: Sha256
    config_sha256: Sha256
    encoder_fingerprint: Sha256
    vectors_sha256: Sha256
    implementation_sha256: Sha256


def read_vectors(chunks_directory, vectors_directory, *, config):
    source = read_chunk_report(chunks_directory, config)
    directory = Path(vectors_directory)
    report_path = directory / "report.json"
    if report_path.is_symlink() or report_path.stat().st_size > 65536:
        raise ValueError("Invalid embedding report")
    report = VectorReport.model_validate_json(report_path.read_bytes())
    chunks = list((chunk.chunk_id, chunk.doc_id, chunk.chunker_fingerprint)
                  for chunk in iter_verified_chunks(chunks_directory, config, source))
    identifiers = [chunk[0] for chunk in chunks]
    identity = canonical_hash({"embedding": config.embedding.model_dump(mode="json"), "chunker": chunks[0][2]})
    if (report.chunk_count != source.chunk_count or report.dimensions != config.embedding.dimensions
            or report.encoder_fingerprint != identity or report.config_sha256 != source.config_sha256
            or report.corpus_sha256 != source.corpus_sha256 or report.chunks_sha256 != source.chunks_sha256
            or report.chunk_ids_sha256 != source.chunk_ids_sha256
            or report.ordered_ids_sha256 != canonical_hash(identifiers)):
        raise ValueError("Embedding artifact belongs to a different release")
    ids_path, path = directory / "chunk_ids.jsonl", directory / "vectors.npy"
    if (ids_path.is_symlink() or path.is_symlink() or file_sha256(ids_path) != report.ids_file_sha256
            or file_sha256(path) != report.vectors_sha256):
        raise ValueError("Embedding artifact checksum mismatch")
    with ids_path.open(encoding="utf-8") as stream:
        stored_ids = [json.loads(line) for line in stream]
    if stored_ids != identifiers:
        raise ValueError("Embedding rows have a different chunk order")
    values = np.load(path, allow_pickle=False, mmap_mode="r")
    if values.shape != (report.chunk_count, report.dimensions) or values.dtype != np.float32:
        raise ValueError("Embedding matrix shape or dtype mismatch")
    for start in range(0, len(values), 256):
        batch = values[start:start + 256].astype(np.float64)
        if not np.isfinite(batch).all() or not np.allclose(np.linalg.norm(batch, axis=1), 1, rtol=0, atol=1e-5):
            raise ValueError("Embedding matrix contains nonfinite or nonunit rows")
    if file_sha256(path) != report.vectors_sha256:
        raise ValueError("Embedding matrix changed during verification")
    return source, report, [(identifier, document) for identifier, document, _ in chunks], values
