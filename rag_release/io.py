"""Local corpus I/O and atomic immutable artifact directories."""
import csv
import errno
import json
import os
import tempfile
from pathlib import Path

from rag_release.corpus import ValidatedCorpus
from rag_release.manifest import canonical_bytes, file_sha256


def load_rows(path: Path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        csv.field_size_limit(2_000_000)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)
    elif path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        yield {"__error__": "INVALID_JSON"}
    elif path.suffix.lower() == ".parquet":
        import pyarrow.parquet as parquet
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=256):
            yield from batch.to_pylist()
    else:
        raise ValueError("Input must be CSV, JSONL or Parquet")


def _same_directory(staging: Path, destination: Path) -> bool:
    if not destination.is_dir() or destination.is_symlink():
        return False
    expected = {item.name for item in staging.iterdir()}
    if {item.name for item in destination.iterdir()} != expected:
        return False
    return all((destination / item.name).is_file()
               and not (destination / item.name).is_symlink()
               and file_sha256(destination / item.name) == file_sha256(item)
               for item in staging.iterdir())


def publish_directory(staging: Path, destination: Path) -> None:
    try:
        os.rename(staging, destination)
    except OSError as exc:
        if destination.exists() or destination.is_symlink():
            if _same_directory(staging, destination):
                return
            raise ValueError("Output already contains a different artifact") from None
        if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
            raise
        raise ValueError("Output could not be published") from None


def write_corpus(batch: ValidatedCorpus, output: Path, provenance: dict) -> dict:
    if not batch.documents:
        raise ValueError("No valid historical documents")
    output = Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1, "corpus_sha256": batch.fingerprint,
        "document_count": len(batch.documents), "quarantine_count": len(batch.quarantine),
        **provenance,
    }
    with tempfile.TemporaryDirectory(prefix=".corpus-", dir=output.parent) as temporary:
        staging = Path(temporary)
        for name, rows in [("documents.jsonl", batch.documents), ("quarantine.jsonl", batch.quarantine)]:
            with (staging / name).open("wb") as stream:
                for row in rows:
                    stream.write(canonical_bytes(row.model_dump(mode="json")) + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
        if file_sha256(staging / "documents.jsonl") != batch.fingerprint:
            raise ValueError("Corpus checksum verification failed")
        with (staging / "report.json").open("wb") as stream:
            stream.write(canonical_bytes(report))
            stream.flush()
            os.fsync(stream.fileno())
        publish_directory(staging, output)
    return report

def write_chunks(chunks, output: Path, provenance: dict) -> dict:
    """Publish complete ordered chunks; no reader can observe a partial file."""
    from rag_release.manifest import canonical_hash
    output = Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    identifiers, documents = set(), set()
    with tempfile.TemporaryDirectory(prefix=".chunks-", dir=output.parent) as temporary:
        staging = Path(temporary)
        with (staging / "chunks.jsonl").open("wb") as stream:
            for chunk in chunks:
                if chunk.chunk_id in identifiers:
                    raise ValueError("Duplicate chunk content ID")
                identifiers.add(chunk.chunk_id)
                documents.add(chunk.doc_id)
                stream.write(canonical_bytes(chunk.model_dump(mode="json")) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        if not identifiers:
            raise ValueError("No chunks were produced")
        report = {
            "schema_version": 1, "chunk_count": len(identifiers), "documents_indexed": len(documents),
            "chunks_sha256": file_sha256(staging / "chunks.jsonl"),
            "chunk_ids_sha256": canonical_hash(sorted(identifiers)), **provenance,
        }
        with (staging / "report.json").open("wb") as stream:
            stream.write(canonical_bytes(report))
            stream.flush()
            os.fsync(stream.fileno())
        publish_directory(staging, output)
    return report
