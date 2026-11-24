"""Immutable SQLite metadata and FTS5 BM25 artifacts, with read-only ID hydration."""
import json
import os
import re
import sqlite3
import tempfile
import unicodedata
import stat
from dataclasses import dataclass
from pathlib import Path

from rag_release.chunk_config import ChunkBuildConfig
from rag_release.chunk_source import ChunkReport, iter_verified_chunks, read_chunk_report
from rag_release.io import publish_directory
from rag_release.manifest import ReleaseManifest, canonical_bytes, canonical_hash, file_sha256


_SPARSE_TOKENIZER = "whitespace_vi_v1"
_SEARCH_SCHEMA_SQL = ("CREATE VIRTUAL TABLE search USING fts5(chunk_id UNINDEXED, tokens, "
                      "tokenize='unicode61 remove_diacritics 0')")


def tokenize_vi(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).lower()
    return [word for word in re.sub(r"[^\w\s]", " ", text).split() if len(word) > 1]


def build_sparse(chunks_directory, *, config, output: Path) -> dict:
    source = read_chunk_report(chunks_directory, config)
    output = Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sparse-", dir=output.parent) as temporary:
        staging = Path(temporary)
        database = staging / "index.sqlite"
        connection = sqlite3.connect(database)
        try:
            connection.execute("PRAGMA journal_mode=DELETE")
            connection.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            connection.execute("CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, payload TEXT NOT NULL)")
            connection.execute("CREATE INDEX chunks_doc_id ON chunks(doc_id)")
            connection.execute(_SEARCH_SCHEMA_SQL)
            metadata = {"schema_version": 1, "chunk_report": source.model_dump(mode="json"),
                        "sparse_tokenizer": _SPARSE_TOKENIZER, "sqlite_version": sqlite3.sqlite_version}
            connection.execute("INSERT INTO metadata VALUES ('release', ?)", (canonical_bytes(metadata).decode(),))
            for chunk in iter_verified_chunks(chunks_directory, config, source):
                connection.execute("INSERT INTO chunks VALUES (?, ?, ?)", (
                    chunk.chunk_id, chunk.doc_id, canonical_bytes(chunk.model_dump(mode="json")).decode(),
                ))
                connection.execute("INSERT INTO search VALUES (?, ?)", (
                    chunk.chunk_id, " ".join(tokenize_vi(chunk.text)),
                ))
            connection.execute("INSERT INTO search(search) VALUES ('optimize')")
            connection.execute("INSERT INTO search(search) VALUES ('integrity-check')")
            connection.commit()
            if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("SQLite integrity check failed")
        finally:
            connection.close()
        with database.open("r+b") as stream:
            os.fsync(stream.fileno())
        report = {
            "schema_version": 1, "operation": "build-sparse",
            "chunk_count": source.chunk_count, "documents_indexed": source.documents_indexed,
            "chunk_ids_sha256": source.chunk_ids_sha256, "corpus_sha256": source.corpus_sha256,
            "chunks_sha256": source.chunks_sha256, "config_sha256": source.config_sha256,
            "sqlite_sha256": file_sha256(database), "size_bytes": database.stat().st_size,
            "sqlite_version": sqlite3.sqlite_version,
            "implementation_sha256": canonical_hash({
                name: file_sha256(Path(__file__).parent / name)
                for name in ["sparse.py", "chunk_source.py", "io.py", "manifest.py"]
            }),
        }
        with (staging / "report.json").open("wb") as stream:
            stream.write(canonical_bytes(report))
            stream.flush()
            os.fsync(stream.fileno())
        publish_directory(staging, output)
    return report


class _SparseQueries:
    def __init__(self, connection):
        self.connection = connection

    def search(self, query: str, *, limit: int) -> list[tuple[str, float]]:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Sparse search limit must be between 1 and 100")
        tokens = list(dict.fromkeys(tokenize_vi(query)))[:256]
        if not tokens:
            return []
        expression = " OR ".join('"' + token.replace('"', '""') + '"' for token in tokens)
        return self.connection.execute(
            "SELECT chunk_id, -bm25(search) FROM search WHERE search MATCH ? ORDER BY bm25(search), chunk_id LIMIT ?",
            (expression, limit),
        ).fetchall()

    def hydrate(self, chunk_ids: list[str]) -> dict[str, dict]:
        identifiers = list(dict.fromkeys(chunk_ids))
        if len(identifiers) > 100:
            raise ValueError("Hydration is limited to 100 IDs")
        if not identifiers:
            return {}
        placeholders = ",".join("?" for _ in identifiers)
        rows = self.connection.execute(f"SELECT chunk_id, payload FROM chunks WHERE chunk_id IN ({placeholders})",
                                       identifiers).fetchall()
        payloads = {identifier: json.loads(value) for identifier, value in rows}
        return {identifier: payloads[identifier] for identifier in identifiers if identifier in payloads}

    def document_ids(self, chunk_ids: list[str]) -> dict[str, str]:
        identifiers = list(dict.fromkeys(chunk_ids))
        if len(identifiers) > 100:
            raise ValueError("Membership lookup is limited to 100 IDs")
        if not identifiers:
            return {}
        placeholders = ",".join("?" for _ in identifiers)
        return dict(self.connection.execute(
            f"SELECT chunk_id, doc_id FROM chunks WHERE chunk_id IN ({placeholders})", identifiers,
        ).fetchall())

    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()



class SparseIndex(_SparseQueries):
    def __init__(self, path: Path, *, expected_sha256: str, expected_count: int, expected_ids_sha256: str):
        path = Path(path).absolute()
        if path.is_symlink() or file_sha256(path) != expected_sha256:
            raise ValueError("SQLite checksum mismatch")
        self.connection = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            metadata = json.loads(self.connection.execute("SELECT value FROM metadata WHERE key='release'").fetchone()[0])
            schema = self.connection.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='search'").fetchone()
            if (not isinstance(metadata, dict) or metadata.get("sparse_tokenizer") != _SPARSE_TOKENIZER
                    or schema != (_SEARCH_SCHEMA_SQL,)):
                raise ValueError("SQLite sparse tokenizer or schema mismatch")
            source = metadata["chunk_report"]
            self.chunk_report = ChunkReport.model_validate(source)
            count = self.connection.execute("SELECT count(*) FROM chunks").fetchone()[0]
            ids = [row[0] for row in self.connection.execute("SELECT chunk_id FROM chunks ORDER BY chunk_id")]
            if (metadata["schema_version"] != 1 or count != expected_count
                    or source["chunk_count"] != expected_count
                    or source["chunk_ids_sha256"] != expected_ids_sha256
                    or canonical_hash(ids) != expected_ids_sha256
                    or self.connection.execute("SELECT count(*) FROM search").fetchone()[0] != count
                    or self.connection.execute("PRAGMA quick_check").fetchone()[0] != "ok"):
                raise ValueError("SQLite release count or ID mismatch")
        except BaseException:
            self.connection.close()
            raise




def _file_stamp(path):
    try:
        info = path.stat(follow_symlinks=False)
    except OSError:
        raise ValueError("Verified SQLite file is unavailable") from None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Verified SQLite must remain a regular file")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_mode)


@dataclass(frozen=True, init=False)
class VerifiedSparseArtifact:
    """Verify once, then open independent read-only connections for bounded queries.

    Requires an immutable file owned by the serving deployment, with no untrusted
    filesystem writer. Stat checks detect normal replacement/modification; they
    are not a cryptographic rehash of the artifact on every request.
    """
    _path: Path
    _stamp: tuple
    manifest: ReleaseManifest
    chunk_report: ChunkReport

    def __init__(self, path: Path, *, manifest: ReleaseManifest):
        path = Path(path).absolute()
        before = _file_stamp(path)
        if before[2] != manifest.sqlite.size_bytes or manifest.sparse.tokenizer != _SPARSE_TOKENIZER:
            raise ValueError("SQLite size or tokenizer differs from manifest")
        config = ChunkBuildConfig(chunker=manifest.chunker, embedding=manifest.embedding)
        with SparseIndex(path, expected_sha256=manifest.sqlite.sha256,
                         expected_count=manifest.chunk_count,
                         expected_ids_sha256=manifest.qdrant.chunk_ids_sha256) as index:
            report = index.chunk_report
            if (report.corpus_sha256 != manifest.corpus.sha256
                    or report.documents_indexed != manifest.corpus.document_count
                    or report.config_sha256 != canonical_hash(config.model_dump(mode="json"))):
                raise ValueError("SQLite provenance differs from manifest")
        if _file_stamp(path) != before:
            raise ValueError("SQLite changed during verification")
        for name, value in (("_path", path), ("_stamp", before),
                            ("manifest", manifest), ("chunk_report", report)):
            object.__setattr__(self, name, value)

    def _read(self, operation, *args, **kwargs):
        if _file_stamp(self._path) != self._stamp:
            raise ValueError("Verified SQLite file changed")
        with _SparseQueries(sqlite3.connect(
            self._path.as_uri() + "?mode=ro&immutable=1", uri=True,
        )) as query:
            result = getattr(query, operation)(*args, **kwargs)
        if _file_stamp(self._path) != self._stamp:
            raise ValueError("Verified SQLite file changed during query")
        return result

    def search(self, query: str, *, limit: int) -> list[tuple[str, float]]:
        return self._read("search", query, limit=limit)

    def hydrate(self, chunk_ids: list[str]) -> dict[str, dict]:
        return self._read("hydrate", chunk_ids)

    def document_ids(self, chunk_ids: list[str]) -> dict[str, str]:
        return self._read("document_ids", chunk_ids)
