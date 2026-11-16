"""Package fully verified local artifacts; packaging never publishes or promotes."""
import hashlib
import json
import os
import sqlite3
import tempfile
from itertools import zip_longest
from pathlib import Path
from typing import Literal

from pydantic import Field

from rag_release.chunk_config import ChunkBuildConfig
from rag_release.chunk_source import ChunkReport
from rag_release.chunking import Chunk
from rag_release.io import publish_directory
from rag_release.manifest import (
    BuildSpec, DecompositionSpec, FrozenModel, PromptSpec, ProviderSpec, QdrantSpec, ReleaseManifest,
    RerankerSpec, RetrievalSpec, Sha256, SparseSpec, canonical_bytes, canonical_hash,
    file_sha256,
)
from rag_release.publication import PublicationReceipt, SparseBuildReport, _verify_sqlite
from rag_release.sparse import SparseIndex, tokenize_vi
from rag_release.vector_source import VectorReport, read_vectors


class ServingConfig(FrozenModel):
    sparse: SparseSpec
    prompts: PromptSpec
    decomposition: DecompositionSpec
    providers: tuple[ProviderSpec, ...] = Field(min_length=1, max_length=5)
    reranker: RerankerSpec
    retrieval: RetrievalSpec
    build: BuildSpec


class DenseBuildReport(QdrantSpec):
    schema_version: Literal[1]
    operation: Literal["build-dense"]
    artifact_fingerprint: Sha256
    corpus_sha256: Sha256
    chunks_sha256: Sha256
    config_sha256: Sha256
    dimensions: int = Field(ge=1, le=8192)
    implementation_sha256: Sha256


def _read_report(path, model):
    if path.is_symlink() or path.stat().st_size > 65536:
        raise ValueError("Invalid package source report")
    raw = path.read_bytes()
    return model.model_validate_json(raw), hashlib.sha256(raw).hexdigest()


def _verify_sparse_contents(directory, source, sparse):
    _verify_sqlite(
        directory / "index.sqlite", sha256=sparse.sqlite_sha256,
        size_bytes=sparse.size_bytes, source=sparse,
    )
    with SparseIndex(directory / "index.sqlite", expected_sha256=sparse.sqlite_sha256,
                     expected_count=source.chunk_count,
                     expected_ids_sha256=source.chunk_ids_sha256) as index:
        rows = index.connection.execute("SELECT chunk_id, doc_id, payload FROM chunks ORDER BY chunk_id")
        tokens = index.connection.execute("SELECT chunk_id, tokens FROM search ORDER BY chunk_id")
        # Sorted streaming avoids a full FTS scan for every chunk or preloading article text.
        # The verified ID set and each content hash bind payloads to the source chunks.
        for row, token_row in zip_longest(rows, tokens):
            if row is None or token_row is None:
                raise ValueError("SQLite search rows are incomplete")
            identifier, document, raw = row
            chunk = Chunk.model_validate_json(raw)
            if (chunk.chunk_id != identifier or chunk.doc_id != document
                    or canonical_hash(chunk.model_dump(mode="json", exclude={"chunk_id"})) != identifier
                    or token_row != (identifier, " ".join(tokenize_vi(chunk.text)))):
                raise ValueError("SQLite rows do not match the verified chunks")


def package_release(chunks_directory, vectors_directory, sparse_directory, dense_directory,
                    publication_directory, *, config: ChunkBuildConfig, serving: ServingConfig,
                    lock_file: Path, output: Path) -> ReleaseManifest:
    if (serving.build.lock_sha256 != file_sha256(lock_file)
            or serving.sparse.tokenizer != "whitespace_vi_v1"):
        raise ValueError("Serving lock or sparse tokenizer mismatch")
    directories = dict(zip(
        ("chunks", "vectors", "sparse", "dense", "publication"),
        map(Path, (chunks_directory, vectors_directory, sparse_directory,
                   dense_directory, publication_directory)),
    ))
    models = (ChunkReport, VectorReport, SparseBuildReport, DenseBuildReport, PublicationReceipt)
    records, hashes = {}, {}
    for (name, directory), model in zip(directories.items(), models):
        records[name], hashes[name] = _read_report(directory / "report.json", model)
    source, vectors, _, values = read_vectors(
        directories["chunks"], directories["vectors"], config=config,
    )
    del values
    if source != records["chunks"] or vectors != records["vectors"]:
        raise ValueError("Validated artifact reports differ from the captured source bytes")
    sparse, dense, receipt = (records[name] for name in ("sparse", "dense", "publication"))
    for record in (sparse, dense, receipt):
        if (record.corpus_sha256 != source.corpus_sha256
                or record.config_sha256 != source.config_sha256
                or record.chunk_ids_sha256 != source.chunk_ids_sha256):
            raise ValueError("Package artifacts belong to different releases")
    fingerprint = canonical_hash({
        "schema_version": 1, "config_sha256": source.config_sha256,
        "chunks_sha256": source.chunks_sha256, "vectors_sha256": vectors.vectors_sha256,
        "distance": "Dot",
    })
    if (sparse.chunk_count != source.chunk_count or receipt.chunk_count != source.chunk_count
            or sparse.documents_indexed != source.documents_indexed
            or sparse.chunks_sha256 != source.chunks_sha256
            or dense.chunks_sha256 != source.chunks_sha256 or dense.point_count != source.chunk_count
            or dense.dimensions != config.embedding.dimensions
            or dense.vectors_sha256 != vectors.vectors_sha256
            or dense.artifact_fingerprint != fingerprint
            or dense.collection != "vn_finance_release_" + fingerprint[:32]
            or receipt.source_report_sha256 != hashes["sparse"]
            or receipt.artifact.sha256 != sparse.sqlite_sha256
            or receipt.artifact.size_bytes != sparse.size_bytes
            or receipt.artifact.filename != "sqlite/" + sparse.sqlite_sha256 + ".sqlite"):
        raise ValueError("Package artifact provenance mismatch")
    try:
        _verify_sparse_contents(directories["sparse"], source, sparse)
    except (sqlite3.Error, TypeError, KeyError, json.JSONDecodeError):
        raise ValueError("Invalid SQLite package contents") from None
    release = ReleaseManifest.create(
        schema_version=2, **serving.model_dump(),
        corpus={"sha256": source.corpus_sha256, "document_count": source.documents_indexed,
                "start_year": 2015, "end_year": 2024},
        chunker=config.chunker, embedding=config.embedding, sqlite=receipt.artifact,
        qdrant={key: getattr(dense, key) for key in QdrantSpec.model_fields},
        chunk_count=source.chunk_count,
    )
    for name, directory in directories.items():
        if file_sha256(directory / "report.json") != hashes[name]:
            raise ValueError("Package source report changed during verification")
    for path, expected in (
        (Path(lock_file), serving.build.lock_sha256),
        (directories["chunks"] / "chunks.jsonl", source.chunks_sha256),
        (directories["vectors"] / "vectors.npy", vectors.vectors_sha256),
        (directories["vectors"] / "chunk_ids.jsonl", vectors.ids_file_sha256),
        (directories["sparse"] / "index.sqlite", sparse.sqlite_sha256),
    ):
        if file_sha256(path) != expected:
            raise ValueError("Package source changed during verification")
    manifest_bytes = canonical_bytes(release.model_dump(mode="json"))
    report = {
        "schema_version": 1, "operation": "package", "release_id": release.release_id,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "source_reports_sha256": hashes,
        "implementation_sha256": canonical_hash({
            name: file_sha256(Path(__file__).parent / name)
            for name in ("package.py", "manifest.py", "vector_source.py", "chunk_source.py",
                         "sparse.py", "publication.py", "io.py")
        }),
    }
    output = Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".package-", dir=output.parent) as temporary:
        staging = Path(temporary)
        for name, raw in (("manifest.json", manifest_bytes), ("report.json", canonical_bytes(report))):
            with (staging / name).open("wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        publish_directory(staging, output)
    return release
