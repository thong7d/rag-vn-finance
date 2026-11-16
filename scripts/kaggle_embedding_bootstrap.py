"""Run this source as a private Kaggle notebook, with JOB_SHA256 pinned by the caller."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import venv
import zipfile

# Replace these two values in the private notebook submission, never with credentials.
DATASET_SLUG = "finance-news-e5-input-01"
JOB_SHA256 = "REPLACE_WITH_VERIFIED_JOB_SHA256"


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


source = Path("/kaggle/input") / DATASET_SLUG
if not source.is_dir():
    matches = list(Path("/kaggle/input").rglob("job.json"))
    if len(matches) != 1:
        raise ValueError("Expected exactly one private embedding input")
    source = matches[0].parent
if digest(source / "job.json") != JOB_SHA256:
    raise ValueError("Remote input job checksum mismatch")
job = json.loads((source / "job.json").read_bytes())
expected = {"source.zip", "chunks.jsonl.gz", "report.json", "config.json", "requirements.txt"}
if set(job["files"]) != expected:
    raise ValueError("Unexpected input bundle members")
for name, checksum in job["files"].items():
    if digest(source / name) != checksum:
        raise ValueError("Remote input bundle checksum mismatch")

work = Path("/tmp/finance-embedding-source")
work.mkdir(exist_ok=True)
with zipfile.ZipFile(source / "source.zip") as archive:
    for item in archive.infolist():
        target = (work / item.filename).resolve()
        if not target.is_relative_to(work.resolve()) or item.filename.startswith("/"):
            raise ValueError("Unsafe worker source path")
    archive.extractall(work)
data = work / "input"
data.mkdir(exist_ok=True)
with gzip.open(source / "chunks.jsonl.gz", "rb") as stream:
    with (data / "chunks.jsonl").open("wb") as destination:
        shutil.copyfileobj(stream, destination)
for name in ["report.json", "config.json", "job.json"]:
    shutil.copyfile(source / name, data / name)
if digest(data / "chunks.jsonl") != job["chunks_sha256"]:
    raise ValueError("Unpacked chunk file checksum mismatch")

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
