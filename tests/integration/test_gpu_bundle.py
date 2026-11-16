"""The remote worker input includes only reviewed allowlisted files and exact bytes."""
import gzip
import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from rag_release.gpu_bundle import prepare_gpu_bundle
from rag_release.manifest import file_sha256
from tests.integration.test_sparse_artifact import chunk_source


def test_bundle_is_deterministic_and_excludes_secrets_and_unrelated_workspace_files(tmp_path):
    source, config = chunk_source(tmp_path)
    repository = tmp_path / "repo"
    (repository / "rag_release").mkdir(parents=True)
    (repository / "scripts").mkdir()
    (repository / "rag_release" / "__init__.py").write_text("# reviewed code", encoding="utf-8")
    (repository / "scripts" / "run_gpu_embeddings.py").write_text("# worker", encoding="utf-8")
    (repository / ".env").write_text("fake=secret", encoding="utf-8")
    (repository / "rag_release" / ".env").write_text("fake=secret", encoding="utf-8")
    (repository / "uv.lock").write_text("test lock", encoding="utf-8")
    requirements = tmp_path / "gpu.txt"
    requirements.write_text("numpy==2.4.4 --hash=sha256:" + "a" * 64 + "\n", encoding="utf-8")
    outputs = [tmp_path / "one", tmp_path / "two"]
    reports = [prepare_gpu_bundle(source, config=config, repository=repository,
                                  requirements=requirements, git_commit="b" * 40, output=output)
               for output in outputs]
    assert reports[0] == reports[1]
    assert {p.name for p in outputs[0].iterdir()} == {
        "source.zip", "chunks.jsonl.gz", "report.json", "config.json", "requirements.txt", "job.json",
    }
    for path in outputs[0].iterdir():
        assert path.read_bytes() == (outputs[1] / path.name).read_bytes()
    with zipfile.ZipFile(outputs[0] / "source.zip") as archive:
        assert archive.namelist() == ["rag_release/__init__.py", "scripts/run_gpu_embeddings.py"]
    assert gzip.decompress((outputs[0] / "chunks.jsonl.gz").read_bytes()) == (source / "chunks.jsonl").read_bytes()
    report = reports[0]
    assert report["chunk_count"] > 0 and report["git_commit"] == "b" * 40
    assert report["uv_lock_sha256"] == hashlib.sha256(b"test lock").hexdigest()
    for name, digest in report["files"].items():
        assert digest == file_sha256(outputs[0] / name)
    assert json.loads((outputs[0] / "job.json").read_bytes()) == report


def test_bundle_rejects_corrupt_source_before_publication(tmp_path):
    source, config = chunk_source(tmp_path)
    with (source / "chunks.jsonl").open("a") as stream:
        stream.write("corrupt")
    with pytest.raises(ValueError):
        prepare_gpu_bundle(source, config=config, repository=Path("."), requirements=Path("uv.lock"),
                           git_commit="b" * 40, output=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
