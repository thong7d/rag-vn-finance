"""A local serving release packages only fully bound, verified pipeline artifacts."""
import json
import os
import socket
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from rag_release.embedding import embed_chunks
from rag_release.manifest import ReleaseManifest, canonical_bytes, canonical_hash, file_sha256
from rag_release.package import ServingConfig, package_release
from rag_release.publication import publish_sparse
from rag_release.sparse import build_sparse
from tests.integration.test_embed_artifact import vectors as encode_vectors
from tests.integration.test_hub_publication import FakeHub
from tests.integration.test_pipeline_cli import run_cli
from tests.integration.test_sparse_artifact import chunk_source
from tests.unit.test_release_manifest import payload


SERVING_FIELDS = ("sparse", "prompts", "decomposition", "providers", "reranker", "retrieval", "build")


def read_report(directory):
    return json.loads((directory / "report.json").read_bytes())


def write_report(directory, report):
    (directory / "report.json").write_bytes(canonical_bytes(report))


def dense_report(chunks, vectors):
    chunk, vector = read_report(chunks), read_report(vectors)
    fingerprint = canonical_hash({
        "schema_version": 1, "config_sha256": chunk["config_sha256"],
        "chunks_sha256": chunk["chunks_sha256"], "vectors_sha256": vector["vectors_sha256"],
        "distance": "Dot",
    })
    return {
        "schema_version": 1, "operation": "build-dense",
        "artifact_fingerprint": fingerprint, "collection": "vn_finance_release_" + fingerprint[:32],
        "point_count": chunk["chunk_count"], "chunk_ids_sha256": chunk["chunk_ids_sha256"],
        "vectors_sha256": vector["vectors_sha256"], "corpus_sha256": chunk["corpus_sha256"],
        "chunks_sha256": chunk["chunks_sha256"], "config_sha256": chunk["config_sha256"],
        "dimensions": vector["dimensions"], "distance": "Dot", "implementation_sha256": "d" * 64,
    }


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    chunks, config = chunk_source(tmp_path)
    vectors, sparse, dense, publication = [tmp_path / name for name in
                                           ("vectors", "sparse", "dense", "publication")]
    embed_chunks(chunks, config=config, cache_directory=tmp_path / "cache",
                 checkpoint_path=tmp_path / "checkpoint.json", output=vectors, encoder=encode_vectors)
    build_sparse(chunks, config=config, output=sparse)
    dense.mkdir()
    write_report(dense, dense_report(chunks, vectors))
    hub = FakeHub(tmp_path)
    publish_sparse(sparse, repo_id="test/private-package", output=publication,
                   api=hub, download_file=hub.download)
    assert hub.private is True and hub.uploads == 1
    lock_file = tmp_path / "fixture.lock"
    lock_file.write_bytes(b"version = 1\nrevision = 1\n# deterministic test lock\n")
    settings = payload()
    serving_data = {field: settings[field] for field in SERVING_FIELDS}
    serving_data["build"]["lock_sha256"] = file_sha256(lock_file)
    serving = ServingConfig.model_validate(serving_data)

    def forbidden_network(*_args, **_kwargs):
        raise AssertionError("Packaging must be entirely local")

    monkeypatch.setattr(socket, "create_connection", forbidden_network)
    monkeypatch.setattr(socket.socket, "connect", forbidden_network)
    return SimpleNamespace(
        chunks=chunks, vectors=vectors, sparse=sparse, dense=dense, publication=publication,
        config=config, serving=serving, lock_file=lock_file, output=tmp_path / "release", hub=hub,
    )


def package(artifacts, **overrides):
    arguments = {
        "config": artifacts.config, "serving": artifacts.serving,
        "lock_file": artifacts.lock_file, "output": artifacts.output,
        **overrides,
    }
    return package_release(artifacts.chunks, artifacts.vectors, artifacts.sparse,
                           artifacts.dense, artifacts.publication, **arguments)


def snapshot(directory):
    return {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()}


def refresh_sqlite_receipt(artifacts):
    """Keep every outer digest valid so SQLite semantic corruption cannot hide behind one."""
    report = read_report(artifacts.sparse)
    database = artifacts.sparse / "index.sqlite"
    report.update(sqlite_sha256=file_sha256(database), size_bytes=database.stat().st_size)
    write_report(artifacts.sparse, report)
    receipt = read_report(artifacts.publication)
    receipt["source_report_sha256"] = file_sha256(artifacts.sparse / "report.json")
    receipt["artifact"].update(
        sha256=report["sqlite_sha256"], size_bytes=report["size_bytes"],
        filename="sqlite/" + report["sqlite_sha256"] + ".sqlite",
    )
    write_report(artifacts.publication, receipt)


def test_package_binds_real_artifacts_serving_contract_and_raw_report_bytes(artifacts):
    # Different JSON whitespace must be represented by its actual source-byte hash.
    for name in ("chunks", "vectors", "dense", "publication"):
        directory = getattr(artifacts, name)
        (directory / "report.json").write_text(json.dumps(read_report(directory), indent=2),
                                                encoding="utf-8")
    release = package(artifacts)

    assert isinstance(release, ReleaseManifest)
    assert ReleaseManifest.load(artifacts.output / "manifest.json") == release
    assert set(snapshot(artifacts.output)) == {"manifest.json", "report.json"}
    chunk, vector = read_report(artifacts.chunks), read_report(artifacts.vectors)
    receipt, dense = read_report(artifacts.publication), read_report(artifacts.dense)
    assert release.corpus.sha256 == chunk["corpus_sha256"]
    assert release.corpus.document_count == chunk["documents_indexed"] == 2
    assert (release.corpus.start_year, release.corpus.end_year) == (2015, 2024)
    assert release.chunk_count == release.qdrant.point_count == chunk["chunk_count"] > 2
    assert release.chunker == artifacts.config.chunker
    assert release.embedding == artifacts.config.embedding
    for field in SERVING_FIELDS:
        assert getattr(release, field) == getattr(artifacts.serving, field)
    assert release.sqlite.model_dump(mode="json") == receipt["artifact"]
    assert release.qdrant.collection == dense["collection"]
    assert release.qdrant.distance == "Dot"
    assert release.qdrant.chunk_ids_sha256 == chunk["chunk_ids_sha256"]
    assert release.qdrant.vectors_sha256 == vector["vectors_sha256"]
    report = read_report(artifacts.output)
    assert report["release_id"] == release.release_id
    assert report["source_reports_sha256"] == {
        name: file_sha256(getattr(artifacts, name) / "report.json")
        for name in ("chunks", "vectors", "sparse", "dense", "publication")
    }
    assert artifacts.hub.uploads == 1, "Packaging must not publish or promote anything"


def test_identical_package_reuses_immutable_files(artifacts):
    first = package(artifacts)
    before = snapshot(artifacts.output)

    assert package(artifacts) == first
    assert snapshot(artifacts.output) == before


@pytest.mark.parametrize("section,field,value", [
    ("vectors", "corpus_sha256", "f" * 64),
    ("vectors", "config_sha256", "f" * 64),
    ("vectors", "chunks_sha256", "f" * 64),
    ("vectors", "ordered_ids_sha256", "f" * 64),
    ("sparse", "documents_indexed", 999),
    ("sparse", "chunk_ids_sha256", "f" * 64),
    ("dense", "point_count", 999),
    ("dense", "dimensions", 3),
    ("dense", "chunk_ids_sha256", "f" * 64),
    ("dense", "vectors_sha256", "f" * 64),
    ("dense", "corpus_sha256", "f" * 64),
    ("dense", "config_sha256", "f" * 64),
    ("dense", "chunks_sha256", "f" * 64),
    ("dense", "distance", "Cosine"),
    ("dense", "artifact_fingerprint", "f" * 64),
    ("dense", "collection", "vn_finance_release_" + "f" * 32),
    ("publication", "source_report_sha256", "f" * 64),
    ("publication", "corpus_sha256", "f" * 64),
    ("publication", "config_sha256", "f" * 64),
    ("publication", "chunk_count", 999),
])
def test_mixed_report_bindings_are_refused_without_partial_output(artifacts, section, field, value):
    directory = getattr(artifacts, section)
    report = read_report(directory)
    report[field] = value
    write_report(directory, report)

    with pytest.raises(ValueError):
        package(artifacts)

    assert not artifacts.output.exists()


@pytest.mark.parametrize("field,value", [
    ("sha256", "f" * 64), ("size_bytes", 1), ("revision", "main"),
    ("filename", "../index.sqlite"),
])
def test_publication_artifact_must_match_local_sqlite_and_a_pinned_safe_path(artifacts, field, value):
    receipt = read_report(artifacts.publication)
    receipt["artifact"][field] = value
    write_report(artifacts.publication, receipt)

    with pytest.raises(ValueError):
        package(artifacts)

    assert not artifacts.output.exists()


@pytest.mark.parametrize("corruption", ["bytes", "payload", "missing_search_row"])
def test_sqlite_is_verified_beyond_its_outer_checksums(artifacts, corruption):
    database = artifacts.sparse / "index.sqlite"
    if corruption == "bytes":
        database.write_bytes(b"not a SQLite database")
    else:
        with sqlite3.connect(database) as connection:
            if corruption == "payload":
                identifier, raw = connection.execute("SELECT chunk_id, payload FROM chunks LIMIT 1").fetchone()
                changed = json.loads(raw)
                changed["text"] += " altered financial evidence"
                connection.execute("UPDATE chunks SET payload = ? WHERE chunk_id = ?",
                                   (json.dumps(changed), identifier))
            else:
                connection.execute("DELETE FROM search WHERE rowid = (SELECT min(rowid) FROM search)")
    refresh_sqlite_receipt(artifacts)

    with pytest.raises(ValueError):
        package(artifacts)

    assert not artifacts.output.exists()


@pytest.mark.parametrize("corruption", ["nan", "zero", "wrong_shape"])
def test_vector_matrix_is_verified_even_when_all_outer_hashes_are_rebound(artifacts, corruption):
    path = artifacts.vectors / "vectors.npy"
    values = np.load(path, allow_pickle=False)
    if corruption == "nan":
        values[-1, 0] = np.nan
    elif corruption == "zero":
        values[-1] = 0
    else:
        values = values[:, :-1]
    np.save(path, values, allow_pickle=False)
    report = read_report(artifacts.vectors)
    report["vectors_sha256"] = file_sha256(path)
    write_report(artifacts.vectors, report)
    write_report(artifacts.dense, dense_report(artifacts.chunks, artifacts.vectors))

    with pytest.raises(ValueError):
        package(artifacts)

    assert not artifacts.output.exists()


def test_whole_chunk_file_is_verified_after_recomputing_its_checksum(artifacts):
    path = artifacts.chunks / "chunks.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[-1]["body"] += " invalid content ID"
    path.write_bytes(b"".join(canonical_bytes(row) + b"\n" for row in rows))
    report = read_report(artifacts.chunks)
    report["chunks_sha256"] = file_sha256(path)
    write_report(artifacts.chunks, report)

    with pytest.raises(ValueError):
        package(artifacts)

    assert not artifacts.output.exists()


def test_build_lock_hash_binds_the_actual_file_bytes(artifacts):
    artifacts.lock_file.write_bytes(artifacts.lock_file.read_bytes() + b"# changed lock\n")

    with pytest.raises(ValueError):
        package(artifacts)

    assert not artifacts.output.exists()


def test_serving_sparse_tokenizer_must_match_the_built_index(artifacts):
    data = artifacts.serving.model_dump()
    data["sparse"]["tokenizer"] = "whitespace_vi_v2"

    with pytest.raises(ValueError):
        package(artifacts, serving=ServingConfig.model_validate(data))

    assert not artifacts.output.exists()


def test_serving_configuration_is_strict_frozen_and_secret_free(artifacts):
    with pytest.raises(ValidationError):
        artifacts.serving.retrieval.rrf_k = 10
    unknown = artifacts.serving.model_dump()
    unknown["api_key"] = "fake-not-real-secret"
    with pytest.raises(ValidationError):
        ServingConfig.model_validate(unknown)
    coerced = artifacts.serving.model_dump()
    coerced["retrieval"]["candidates"] = "30"
    with pytest.raises(ValidationError):
        ServingConfig.model_validate(coerced)


@pytest.mark.parametrize("change", ["serving", "source_receipt"])
def test_existing_package_never_overwrites_different_inputs(artifacts, change):
    package(artifacts)
    before = snapshot(artifacts.output)
    overrides = {}
    if change == "serving":
        data = artifacts.serving.model_dump()
        data["retrieval"]["rrf_k"] += 1
        overrides["serving"] = ServingConfig.model_validate(data)
    else:
        report = read_report(artifacts.dense)
        report["implementation_sha256"] = "f" * 64
        write_report(artifacts.dense, report)

    with pytest.raises(ValueError):
        package(artifacts, **overrides)

    assert snapshot(artifacts.output) == before


@pytest.mark.parametrize("filename", ["manifest.json", "report.json"])
def test_corrupt_completed_output_is_refused_without_repair(artifacts, filename):
    package(artifacts)
    (artifacts.output / filename).write_bytes(b"corrupt completed output")
    before = snapshot(artifacts.output)

    with pytest.raises(ValueError):
        package(artifacts)

    assert snapshot(artifacts.output) == before


def test_interrupted_output_write_cannot_publish_partial_release(artifacts, monkeypatch):
    def disk_failure(_descriptor):
        raise OSError("injected package disk failure")

    monkeypatch.setattr(os, "fsync", disk_failure)
    with pytest.raises(OSError, match="injected package disk failure"):
        package(artifacts)

    assert not artifacts.output.exists()


def cli_arguments(artifacts, output):
    root = artifacts.output.parent
    config_file, serving_file = root / "chunk-config.json", root / "serving-config.json"
    config_file.write_text(artifacts.config.model_dump_json(), encoding="utf-8")
    serving_file.write_text(artifacts.serving.model_dump_json(), encoding="utf-8")
    return ["package", "--chunks", artifacts.chunks, "--vectors", artifacts.vectors,
            "--sparse", artifacts.sparse, "--dense", artifacts.dense,
            "--publication", artifacts.publication, "--config", config_file,
            "--serving-config", serving_file, "--lock-file", artifacts.lock_file, "--output", output]


def test_package_cli_uses_the_verified_local_packaging_flow(artifacts):
    result = run_cli(*cli_arguments(artifacts, artifacts.output))

    assert result.returncode == 0, result.stderr
    release = ReleaseManifest.load(artifacts.output / "manifest.json")
    assert json.loads(result.stdout)["release_id"] == release.release_id
    assert release == package(artifacts, output=artifacts.output.parent / "api-release")
    assert artifacts.hub.uploads == 1


def test_package_cli_rejects_a_mismatched_lock_without_success_artifacts(artifacts):
    arguments = cli_arguments(artifacts, artifacts.output)
    artifacts.lock_file.write_bytes(b"different lock bytes")

    result = run_cli(*arguments)

    assert result.returncode != 0
    assert not artifacts.output.exists()


@pytest.mark.parametrize("section", ["chunks", "vectors"])
def test_report_swap_and_restore_cannot_attest_different_bytes_than_were_validated(artifacts, monkeypatch, section):
    import rag_release.package as package_module

    path = getattr(artifacts, section) / "report.json"
    valid_bytes = path.read_bytes()
    changed = json.loads(valid_bytes)
    changed["corpus_sha256"] = "f" * 64
    captured_bytes = canonical_bytes(changed)
    path.write_bytes(captured_bytes)
    original_read = package_module.read_vectors

    def swap_for_validation(*args, **kwargs):
        path.write_bytes(valid_bytes)
        try:
            return original_read(*args, **kwargs)
        finally:
            path.write_bytes(captured_bytes)

    monkeypatch.setattr(package_module, "read_vectors", swap_for_validation)
    with pytest.raises(ValueError):
        package(artifacts)
    assert not artifacts.output.exists()


@pytest.mark.parametrize("corruption", ["sqlite_tokenizer", "metadata_tokenizer"])
def test_package_refuses_sparse_tokenizer_drift_even_with_rebound_checksums(artifacts, corruption):
    database = artifacts.sparse / "index.sqlite"
    with sqlite3.connect(database) as connection:
        if corruption == "sqlite_tokenizer":
            rows = connection.execute("SELECT chunk_id, tokens FROM search").fetchall()
            connection.execute("DROP TABLE search")
            connection.execute("CREATE VIRTUAL TABLE search USING fts5(chunk_id UNINDEXED, tokens, tokenize='unicode61 remove_diacritics 2')")
            connection.executemany("INSERT INTO search VALUES (?, ?)", rows)
        else:
            raw = connection.execute("SELECT value FROM metadata WHERE key='release'").fetchone()[0]
            metadata = json.loads(raw)
            metadata["sparse_tokenizer"] = "whitespace_vi_v2"
            connection.execute("UPDATE metadata SET value = ? WHERE key='release'", (json.dumps(metadata),))
    refresh_sqlite_receipt(artifacts)
    with pytest.raises(ValueError):
        package(artifacts)
    assert not artifacts.output.exists()
