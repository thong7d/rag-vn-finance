"""Private Kaggle bootstrap, supporting Kaggle's automatic archive expansion."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import venv
import zipfile

# Substitute reviewed hashes in the submitted notebook; never substitute credentials.
DATASET_SLUG = "finance-news-e5-input-01"
JOB_SHA256 = "REPLACE_WITH_VERIFIED_JOB_SHA256"
EXPANDED_SOURCE_SHA256 = {}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def stage_input(source, work, *, expected_job, expanded_source):
    if digest(source / "job.json") != expected_job:
        raise ValueError("Remote input job checksum mismatch")
    job = json.loads((source / "job.json").read_bytes())
    expected = {"source.zip", "chunks.jsonl.gz", "report.json", "config.json", "requirements.txt"}
    if set(job["files"]) != expected:
        raise ValueError("Unexpected input bundle members")
    for name in ["report.json", "config.json", "requirements.txt"]:
        if digest(source / name) != job["files"][name]:
            raise ValueError("Remote input bundle checksum mismatch")
    work.mkdir(parents=True, exist_ok=True)
    archive_path = source / "source.zip"
    if archive_path.is_file():
        if digest(archive_path) != job["files"]["source.zip"]:
            raise ValueError("Worker archive checksum mismatch")
        with zipfile.ZipFile(archive_path) as archive:
            for item in archive.infolist():
                target = (work / item.filename).resolve()
                if not target.is_relative_to(work.resolve()) or item.filename.startswith("/"):
                    raise ValueError("Unsafe worker source path")
            archive.extractall(work)
    else:
        # Kaggle expands .zip to source/ and .gz to the original filename.
        # Hashes here are derived from the reviewed local archive and pinned in notebook source.
        expanded = source / "source"
        actual = {path.relative_to(expanded).as_posix() for path in expanded.rglob("*") if path.is_file()}
        if not expanded_source or actual != set(expanded_source):
            raise ValueError("Expanded worker membership mismatch")
        for name, checksum in expanded_source.items():
            original, target = expanded / name, work / name
            if (not original.resolve().is_relative_to(expanded.resolve())
                    or not target.resolve().is_relative_to(work.resolve())
                    or original.is_symlink() or digest(original) != checksum):
                raise ValueError("Expanded worker path or checksum mismatch")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
    data = work / "input"
    data.mkdir(exist_ok=True)
    compressed = source / "chunks.jsonl.gz"
    if compressed.is_file():
        if digest(compressed) != job["files"]["chunks.jsonl.gz"]:
            raise ValueError("Compressed chunk checksum mismatch")
        with gzip.open(compressed, "rb") as stream:
            with (data / "chunks.jsonl").open("wb") as destination:
                shutil.copyfileobj(stream, destination)
    else:
        shutil.copyfile(source / "chunks.jsonl", data / "chunks.jsonl")
    if digest(data / "chunks.jsonl") != job["chunks_sha256"]:
        raise ValueError("Unpacked chunk file checksum mismatch")
    for name in ["report.json", "config.json", "job.json"]:
        shutil.copyfile(source / name, data / name)
    return data


def main():
    source = Path("/kaggle/input") / DATASET_SLUG
    if not source.is_dir():
        matches = list(Path("/kaggle/input").rglob("job.json"))
        if len(matches) != 1:
            raise ValueError("Expected exactly one private embedding input")
        source = matches[0].parent
    work = Path("/tmp/finance-embedding-source")
    data = stage_input(source, work, expected_job=JOB_SHA256, expanded_source=EXPANDED_SOURCE_SHA256)
    environment = Path("/tmp/finance-embedding-env")
    venv.EnvBuilder(with_pip=True).create(environment)
    python = str(environment / "bin" / "python")
    subprocess.run([python, "-m", "pip", "install", "--quiet", "--require-hashes", "--only-binary=:all:",
                    "-r", str(source / "requirements.txt")], check=True, timeout=2400)
    task_env = os.environ.copy()
    task_env.update(HF_HOME="/tmp/finance-embedding-hf", TOKENIZERS_PARALLELISM="false",
                    PYTHONUNBUFFERED="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    subprocess.run([python, str(work / "scripts" / "run_gpu_embeddings.py"),
                    "--input", str(data), "--output", "/kaggle/working/embedding-run", "--max-seconds", "10800"],
                   env=task_env, check=True, timeout=11000)
    print("Verified GPU job completed; inspect embedding-run/execution.json and vectors/report.json.")


if __name__ == "__main__":
    main()
