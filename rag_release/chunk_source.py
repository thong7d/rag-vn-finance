"""Verify complete chunk artifacts before publishing any derived release."""
from pathlib import Path
from typing import Literal

from pydantic import Field

from rag_release.chunk_config import ChunkBuildConfig
from rag_release.chunking import Chunk
from rag_release.manifest import FrozenModel, Sha256, canonical_hash, file_sha256


class ChunkReport(FrozenModel):
    schema_version: Literal[1]
    chunk_count: int = Field(gt=0)
    documents_indexed: int = Field(gt=0)
    chunks_sha256: Sha256
    chunk_ids_sha256: Sha256
    operation: Literal["chunk"]
    corpus_sha256: Sha256
    config_sha256: Sha256
    implementation_sha256: Sha256


def read_chunk_report(directory: Path, config: ChunkBuildConfig) -> ChunkReport:
    directory = Path(directory)
    path = directory / "report.json"
    if path.is_symlink() or path.stat().st_size > 65536:
        raise ValueError("Invalid chunk report")
    report = ChunkReport.model_validate_json(path.read_bytes())
    if canonical_hash(config.model_dump(mode="json")) != report.config_sha256:
        raise ValueError("Chunk configuration mismatch")
    path = directory / "chunks.jsonl"
    if path.is_symlink() or file_sha256(path) != report.chunks_sha256:
        raise ValueError("Chunk file checksum mismatch")
    return report


def iter_verified_chunks(directory: Path, config: ChunkBuildConfig, report: ChunkReport):
    path = Path(directory) / "chunks.jsonl"
    fingerprint = canonical_hash({
        "chunker": config.chunker.model_dump(mode="json"), "max_length": config.embedding.max_length,
        "passage_prefix": config.embedding.passage_prefix,
    })
    identifiers, documents = set(), set()
    previous_key = None
    previous_doc_hash = None
    next_index = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            chunk = Chunk.model_validate_json(line)
            if canonical_hash(chunk.model_dump(mode="json", exclude={"chunk_id"})) != chunk.chunk_id:
                raise ValueError("Chunk content ID mismatch")
            if chunk.chunker_fingerprint != fingerprint or chunk.token_count > config.chunker.max_tokens:
                raise ValueError("Chunk encoder identity or token budget mismatch")
            key = (chunk.doc_id, chunk.chunk_index)
            if previous_key is not None and key <= previous_key:
                raise ValueError("Chunks must have a unique canonical order")
            if previous_key is None or previous_key[0] != chunk.doc_id:
                next_index = 0
                previous_doc_hash = chunk.doc_sha256
            if chunk.chunk_index != next_index or chunk.doc_sha256 != previous_doc_hash:
                raise ValueError("Document chunks are incomplete or inconsistent")
            if chunk.end_offset <= chunk.start_offset or len(chunk.body) != chunk.end_offset - chunk.start_offset:
                raise ValueError("Invalid original source span")
            previous_key, next_index = key, next_index + 1
            identifiers.add(chunk.chunk_id)
            documents.add(chunk.doc_id)
            yield chunk
    if (len(identifiers) != report.chunk_count or len(documents) != report.documents_indexed
            or canonical_hash(sorted(identifiers)) != report.chunk_ids_sha256
            or file_sha256(path) != report.chunks_sha256):
        raise ValueError("Chunk count, identity set or checksum mismatch")
