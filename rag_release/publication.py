"""Publish verified SQLite to a private Hub repo, pin and verify actual downloaded bytes."""
import hashlib
import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field

from rag_release.io import publish_directory
from rag_release.manifest import FrozenModel, HubArtifact, Sha256, canonical_bytes, file_sha256
from rag_release.sparse import SparseIndex


class SparseBuildReport(FrozenModel):
    schema_version: Literal[1]
    operation: Literal["build-sparse"]
    chunk_count: int = Field(gt=0)
    documents_indexed: int = Field(gt=0)
    chunk_ids_sha256: Sha256
    corpus_sha256: Sha256
    chunks_sha256: Sha256
    config_sha256: Sha256
    sqlite_sha256: Sha256
    size_bytes: int = Field(gt=0)
    sqlite_version: str
    implementation_sha256: Sha256


class PublicationReceipt(FrozenModel):
    schema_version: Literal[1]
    operation: Literal["publish-sparse"]
    artifact: HubArtifact
    source_report_sha256: Sha256
    corpus_sha256: Sha256
    chunk_count: int = Field(gt=0)
    chunk_ids_sha256: Sha256
    config_sha256: Sha256
    implementation_sha256: Sha256


def _verify_sqlite(path, *, sha256, size_bytes, source):
    path = Path(path)
    if path.stat().st_size != size_bytes:
        raise ValueError("SQLite size mismatch")
    with SparseIndex(path, expected_sha256=sha256, expected_count=source.chunk_count,
                     expected_ids_sha256=source.chunk_ids_sha256) as index:
        bound = index.chunk_report
        if (bound.corpus_sha256 != source.corpus_sha256 or bound.config_sha256 != source.config_sha256
                or bound.chunks_sha256 != source.chunks_sha256
                or bound.documents_indexed != source.documents_indexed):
            raise ValueError("SQLite contents and build report have different provenance")


def publish_sparse(directory, *, repo_id, output, api, download_file):
    from pydantic import TypeAdapter
    from rag_release.manifest import Commit

    # Reuse the manifest's public path contract, including its string constraints.
    repo_id = TypeAdapter(HubArtifact.model_fields["repo_id"].rebuild_annotation()).validate_python(repo_id)
    directory, output = Path(directory), Path(output).absolute()
    path, report_path = directory / "index.sqlite", directory / "report.json"
    if report_path.is_symlink() or report_path.stat().st_size > 65536:
        raise ValueError("Invalid SQLite build report")
    report_bytes = report_path.read_bytes()
    source_hash = hashlib.sha256(report_bytes).hexdigest()
    source = SparseBuildReport.model_validate_json(report_bytes)
    _verify_sqlite(path, sha256=source.sqlite_sha256, size_bytes=source.size_bytes, source=source)
    filename = "sqlite/" + source.sqlite_sha256 + ".sqlite"
    if file_sha256(report_path) != source_hash:
        raise ValueError("SQLite build report changed during verification")
    previous = None
    if output.exists() or output.is_symlink():
        receipt_path = output / "report.json"
        if output.is_symlink() or receipt_path.is_symlink() or receipt_path.stat().st_size > 65536:
            raise ValueError("Invalid publication receipt")
        previous = PublicationReceipt.model_validate_json(receipt_path.read_bytes())
        if (previous.source_report_sha256 != source_hash or previous.artifact.repo_id != repo_id
                or previous.artifact.filename != filename or previous.artifact.sha256 != source.sqlite_sha256
                or previous.chunk_count != source.chunk_count
                or previous.chunk_ids_sha256 != source.chunk_ids_sha256
                or previous.config_sha256 != source.config_sha256
                or previous.corpus_sha256 != source.corpus_sha256):
            raise ValueError("Publication output belongs to a different artifact")
    if previous is None and not api.repo_exists(repo_id=repo_id, repo_type="dataset"):
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=False)
    info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    if info.private is not True:
        raise ValueError("Candidate publication requires a private repository")
    if previous:
        artifact = previous.artifact
    else:
        revision = TypeAdapter(Commit).validate_python(info.sha)
        existing = api.get_paths_info(repo_id=repo_id, paths=[filename], repo_type="dataset", revision=revision)
        if not existing:
            commit = api.upload_file(
                path_or_fileobj=path, path_in_repo=filename, repo_id=repo_id, repo_type="dataset",
                parent_commit=revision, commit_message="Publish verified SQLite " + source.sqlite_sha256,
            )
            revision = TypeAdapter(Commit).validate_python(commit.oid)
        artifact = HubArtifact(repo_id=repo_id, revision=revision, filename=filename,
                               sha256=source.sqlite_sha256, size_bytes=source.size_bytes)
    downloaded = download_file(repo_id=repo_id, repo_type="dataset",
                               filename=artifact.filename, revision=artifact.revision)
    # Hub snapshot cache entries may be symlinks into immutable blobs. Verify their resolved bytes.
    _verify_sqlite(Path(downloaded).resolve(strict=True), sha256=artifact.sha256,
                   size_bytes=artifact.size_bytes, source=source)
    if file_sha256(path) != source.sqlite_sha256 or file_sha256(report_path) != source_hash:
        raise ValueError("Local publication input changed")
    if previous:
        return previous.model_dump(mode="json")
    receipt = PublicationReceipt(
        schema_version=1, operation="publish-sparse", artifact=artifact,
        source_report_sha256=source_hash, corpus_sha256=source.corpus_sha256,
        chunk_count=source.chunk_count, chunk_ids_sha256=source.chunk_ids_sha256,
        config_sha256=source.config_sha256, implementation_sha256=file_sha256(Path(__file__)),
    ).model_dump(mode="json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".publication-", dir=output.parent) as temporary:
        staging = Path(temporary)
        with (staging / "report.json").open("wb") as stream:
            stream.write(canonical_bytes(receipt))
            stream.flush()
            os.fsync(stream.fileno())
        publish_directory(staging, output)
    return receipt
