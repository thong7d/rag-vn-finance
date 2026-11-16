"""Prepare a deterministic, secret-free private GPU input using an explicit file allowlist."""
import gzip
import shutil
import tempfile
import zipfile
from pathlib import Path

from pydantic import TypeAdapter

from rag_release.chunk_source import iter_verified_chunks, read_chunk_report
from rag_release.io import publish_directory
from rag_release.manifest import Commit, canonical_bytes, file_sha256


def prepare_gpu_bundle(chunks_directory, *, config, repository, requirements, git_commit, output):
    TypeAdapter(Commit).validate_python(git_commit)
    source = read_chunk_report(chunks_directory, config)
    for _ in iter_verified_chunks(chunks_directory, config, source):
        pass
    repository, output = Path(repository), Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gpu-input-", dir=output.parent) as temporary:
        staging = Path(temporary)
        paths = sorted((repository / "rag_release").glob("*.py"))
        paths.append(repository / "scripts" / "run_gpu_embeddings.py")
        with zipfile.ZipFile(staging / "source.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in paths:
                if path.is_symlink():
                    raise ValueError("Worker source must not be a symbolic link")
                item = zipfile.ZipInfo(path.relative_to(repository).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
                item.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(item, path.read_bytes())
        with (staging / "chunks.jsonl.gz").open("wb") as target:
            with gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0) as compressed:
                with (Path(chunks_directory) / "chunks.jsonl").open("rb") as stream:
                    shutil.copyfileobj(stream, compressed)
        if file_sha256(Path(chunks_directory) / "chunks.jsonl") != source.chunks_sha256:
            raise ValueError("Chunk source changed while bundling")
        (staging / "config.json").write_bytes(canonical_bytes(config.model_dump(mode="json")))
        (staging / "report.json").write_bytes(canonical_bytes(source.model_dump(mode="json")))
        shutil.copyfile(requirements, staging / "requirements.txt")
        report = {
            "schema_version": 1, "operation": "gpu-embedding-input",
            "git_commit": git_commit, "uv_lock_sha256": file_sha256(repository / "uv.lock"),
            "chunk_count": source.chunk_count, "chunks_sha256": source.chunks_sha256,
            "files": {path.name: file_sha256(path) for path in sorted(staging.iterdir())},
        }
        (staging / "job.json").write_bytes(canonical_bytes(report))
        publish_directory(staging, output)
    return report
