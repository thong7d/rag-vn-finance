"""Sparse releases keep original text and refuse corrupt/mixed chunk sources."""
import json
import sqlite3

import pytest

from rag_release.chunk_config import ChunkBuildConfig
from rag_release.chunking import chunk_documents
from rag_release.corpus import validate_records
from rag_release.io import write_chunks
from rag_release.manifest import canonical_bytes, canonical_hash, file_sha256
from rag_release.sparse import SparseIndex, build_sparse
from tests.unit.test_chunk_pipeline import WordTokenizer, configuration
from tests.unit.test_corpus_pipeline import article


def chunk_source(tmp_path):
    spec, embedding = configuration()
    config = ChunkBuildConfig(chunker=spec, embedding=embedding)
    documents = validate_records([
        article("doc-a", title="Lợi nhuận HPG năm 2024", content="Lợi nhuận HPG tăng trưởng tốt. " * 30),
        article("doc-b", title="Xuất khẩu VNM", content="Doanh thu VNM và xuất khẩu. " * 30),
    ])
    source = tmp_path / "chunks"
    write_chunks(chunk_documents(documents.documents, spec=spec, embedding=embedding, tokenizer=WordTokenizer()),
                 source, {"operation": "chunk", "corpus_sha256": documents.fingerprint,
                          "config_sha256": canonical_hash(config.model_dump(mode="json")),
                          "implementation_sha256": "a" * 64})
    return source, config


def test_sparse_build_is_reproducible_and_hydrates_original_text_without_preload(tmp_path):
    source, config = chunk_source(tmp_path)
    first, second = tmp_path / "first", tmp_path / "second"
    report = build_sparse(source, config=config, output=first)
    assert report == build_sparse(source, config=config, output=second)
    assert (first / "index.sqlite").read_bytes() == (second / "index.sqlite").read_bytes()
    assert report == build_sparse(source, config=config, output=first)
    assert report["chunk_count"] > 2 and report["documents_indexed"] == 2
    assert report["sqlite_sha256"] == file_sha256(first / "index.sqlite")
    chunks = [json.loads(line) for line in (source / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    with SparseIndex(first / "index.sqlite", expected_sha256=report["sqlite_sha256"],
                     expected_count=report["chunk_count"], expected_ids_sha256=report["chunk_ids_sha256"]) as index:
        hits = index.search('HPG " OR - * ( )', limit=5)
        assert hits and len(hits) <= 5
        hydrated = index.hydrate([hits[0][0], "missing", hits[0][0]])
        assert list(hydrated) == [hits[0][0]]
        original = next(row for row in chunks if row["chunk_id"] == hits[0][0])
        assert hydrated[hits[0][0]] == original
        assert "Lợi nhuận HPG" in original["text"]
        assert index.search("! ()", limit=5) == []
        with pytest.raises(sqlite3.OperationalError):
            index.connection.execute("DELETE FROM chunks")


@pytest.mark.parametrize("corruption", ["file", "id", "count", "config", "duplicate"])
def test_sparse_build_refuses_corruption_and_never_publishes_partial_artifacts(tmp_path, corruption):
    source, config = chunk_source(tmp_path)
    path = source / "chunks.jsonl"
    report_path = source / "report.json"
    report = json.loads(report_path.read_bytes())
    lines = path.read_bytes().splitlines(keepends=True)
    if corruption == "file":
        path.write_bytes(path.read_bytes() + b" ")
    elif corruption in {"id", "duplicate"}:
        if corruption == "id":
            row = json.loads(lines[0])
            row["text"] += " tampered"
            lines[0] = canonical_bytes(row) + b"\n"
        else:
            lines.append(lines[0])
        path.write_bytes(b"".join(lines))
        report["chunks_sha256"] = file_sha256(path)
    elif corruption == "count":
        report["chunk_count"] += 1
    else:
        report["config_sha256"] = "f" * 64
    report_path.write_bytes(canonical_bytes(report))
    output = tmp_path / "bad"
    with pytest.raises(ValueError):
        build_sparse(source, config=config, output=output)
    assert not output.exists()


@pytest.mark.parametrize("field", ["hash", "count", "ids"])
def test_reader_refuses_checksum_or_manifest_mismatch(tmp_path, field):
    source, config = chunk_source(tmp_path)
    built = tmp_path / "built"
    report = build_sparse(source, config=config, output=built)
    with pytest.raises(ValueError):
        SparseIndex(built / "index.sqlite",
                    expected_sha256="f" * 64 if field == "hash" else report["sqlite_sha256"],
                    expected_count=report["chunk_count"] + (field == "count"),
                    expected_ids_sha256="f" * 64 if field == "ids" else report["chunk_ids_sha256"])


def test_reader_never_creates_a_missing_database(tmp_path):
    missing = tmp_path / "missing.sqlite"
    with pytest.raises((OSError, ValueError)):
        SparseIndex(missing, expected_sha256="f" * 64, expected_count=1, expected_ids_sha256="a" * 64)
    assert not missing.exists()

def test_build_sparse_cli_publishes_original_metadata_and_report(tmp_path):
    from tests.integration.test_pipeline_cli import run_cli
    source, config = chunk_source(tmp_path)
    config_file = tmp_path / "config.json"
    config_file.write_text(config.model_dump_json(), encoding="utf-8")
    output = tmp_path / "sqlite"
    result = run_cli("build-sparse", "--chunks", source, "--config", config_file, "--output", output)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report == json.loads((output / "report.json").read_bytes())
    assert report["chunk_count"] > 2
    assert report["sqlite_sha256"] == file_sha256(output / "index.sqlite")
