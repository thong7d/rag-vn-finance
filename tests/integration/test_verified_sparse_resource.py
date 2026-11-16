"""Verified sparse resources share immutable configuration, never SQLite connections."""
import sqlite3
import threading
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest

from rag_release.manifest import ReleaseManifest
from rag_release.sparse import VerifiedSparseArtifact, build_sparse
from tests.integration.test_sparse_artifact import chunk_source
from tests.unit.test_release_manifest import payload


@pytest.fixture
def resource_source(tmp_path):
    chunks, config = chunk_source(tmp_path)
    folder = tmp_path / "sparse"
    report = build_sparse(chunks, config=config, output=folder)
    data = payload()
    data.update(chunker=config.chunker.model_dump(), embedding=config.embedding.model_dump(),
                chunk_count=report["chunk_count"])
    data["corpus"].update(sha256=report["corpus_sha256"], document_count=report["documents_indexed"])
    data["qdrant"].update(point_count=report["chunk_count"], chunk_ids_sha256=report["chunk_ids_sha256"])
    data["sqlite"].update(sha256=report["sqlite_sha256"], size_bytes=report["size_bytes"])
    return folder / "index.sqlite", ReleaseManifest.create(**data), report


def test_one_verified_resource_supports_parallel_threads_without_rehashing_or_preloading(resource_source, monkeypatch):
    path, manifest, _ = resource_source
    resource = VerifiedSparseArtifact(path, manifest=manifest)
    import rag_release.sparse as sparse
    monkeypatch.setattr(sparse, "file_sha256", lambda *_: pytest.fail("Query must not rehash the full artifact"))
    connect = sqlite3.connect
    opened = []
    def readonly_connection(*args, **kwargs):
        connection = connect(*args, **kwargs)
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("DELETE FROM chunks")
        opened.append((connection, threading.get_ident()))
        return connection
    monkeypatch.setattr(sparse.sqlite3, "connect", readonly_connection)
    def query(_):
        hits = resource.search("lợi nhuận HPG", limit=5)
        result = resource.hydrate([hits[0][0], hits[0][0], "missing"])
        assert len(result) == 1
        return result[hits[0][0]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(query, range(20)))
    assert all(row == results[0] for row in results)
    assert resource.chunk_report.corpus_sha256 == manifest.corpus.sha256
    assert not hasattr(resource, "connection")
    assert len(opened) == len({id(c) for c, _ in opened}) == 40
    assert len({thread for _, thread in opened}) > 1
    for connection, _ in opened:
        with pytest.raises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")
    with pytest.raises((AttributeError, TypeError)):
        resource.chunk_report = None


@pytest.mark.parametrize("section,field,value", [
    ("corpus", "sha256", "f"*64), ("corpus", "document_count", 99),
    ("chunker", "revision", "f"*40), ("sparse", "tokenizer", "unknown_v2"),
    ("sqlite", "size_bytes", 1),
])
def test_manifest_bindings_are_checked_before_resource_is_available(resource_source, section, field, value):
    path, manifest, _ = resource_source
    data = manifest.model_dump(mode="python", exclude={"release_id"})
    data[section][field] = value
    with pytest.raises(ValueError):
        VerifiedSparseArtifact(path, manifest=ReleaseManifest.create(**data))


@pytest.mark.parametrize("change", ["edit", "replace", "delete"])
def test_resource_refuses_a_changed_file_without_reusing_an_old_connection(resource_source, tmp_path, change):
    path, manifest, _ = resource_source
    resource = VerifiedSparseArtifact(path, manifest=manifest)
    if change == "edit":
        with path.open("ab") as stream:
            stream.write(b"corruption")
    elif change == "replace":
        replacement = tmp_path / "replacement"
        shutil.copyfile(path, replacement)
        os.replace(replacement, path)
    else:
        path.unlink()
    with pytest.raises(ValueError):
        resource.search("HPG", limit=5)
    with pytest.raises(ValueError):
        resource.hydrate([])


def test_missing_file_is_never_created_and_query_limits_remain_bounded(resource_source, tmp_path):
    path, manifest, _ = resource_source
    missing = tmp_path / "absent.sqlite"
    with pytest.raises((OSError, ValueError)):
        VerifiedSparseArtifact(missing, manifest=manifest)
    assert not missing.exists()
    resource = VerifiedSparseArtifact(path, manifest=manifest)
    with pytest.raises(ValueError):
        resource.search("HPG", limit=101)
    with pytest.raises(ValueError):
        resource.hydrate([str(i) for i in range(101)])
    assert resource.search("! ()", limit=5) == []
