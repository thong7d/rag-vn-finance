"""Kaggle expands .zip/.gz uploads; bootstrap must still verify every source byte."""
import gzip
import hashlib
import importlib
import json
import shutil
import zipfile

import pytest


def expanded_input(tmp_path, expand=True):
    root = tmp_path / "dataset"
    root.mkdir()
    files = {"rag_release/__init__.py": b"# source\n", "scripts/run_gpu_embeddings.py": b"# runner\n"}
    with zipfile.ZipFile(root / "source.zip", "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    (root / "chunks.jsonl.gz").write_bytes(gzip.compress(b"original chunks\n", mtime=0))
    (root / "config.json").write_text("{}")
    (root / "report.json").write_text("{}")
    (root / "requirements.txt").write_text("locked")
    def digest(value):
        return hashlib.sha256(value).hexdigest()
    job = {"files": {p.name: digest(p.read_bytes()) for p in root.iterdir()},
           "chunks_sha256": digest(b"original chunks\n")}
    (root / "job.json").write_text(json.dumps(job))
    expected_job = digest((root / "job.json").read_bytes())
    expected_source = {name: digest(content) for name, content in files.items()}
    if not expand:
        return root, expected_job, expected_source
    with zipfile.ZipFile(root / "source.zip") as archive:
        archive.extractall(root / "source")
    (root / "source.zip").unlink()
    (root / "chunks.jsonl").write_bytes(gzip.decompress((root / "chunks.jsonl.gz").read_bytes()))
    (root / "chunks.jsonl.gz").unlink()
    return root, expected_job, expected_source


@pytest.mark.parametrize("expand", [True, False])
def test_bootstrap_verifies_autoexpanded_source_and_chunks(tmp_path, expand):
    module = importlib.import_module("scripts.kaggle_embedding_bootstrap")
    root, expected_job, expected_source = expanded_input(tmp_path, expand=expand)
    work = tmp_path / "work"
    data = module.stage_input(root, work, expected_job=expected_job, expanded_source=expected_source)
    assert (data / "chunks.jsonl").read_bytes() == b"original chunks\n"
    assert (work / "scripts/run_gpu_embeddings.py").read_bytes() == b"# runner\n"
    assert (data / "job.json").read_bytes() == (root / "job.json").read_bytes()


@pytest.mark.parametrize("corruption", ["source", "chunks", "extra", "job"])
def test_expanded_files_are_never_trusted_from_mount_paths_alone(tmp_path, corruption):
    module = importlib.import_module("scripts.kaggle_embedding_bootstrap")
    root, expected_job, expected_source = expanded_input(tmp_path)
    if corruption == "source":
        (root / "source/rag_release/__init__.py").write_bytes(b"changed source")
    elif corruption == "chunks":
        (root / "chunks.jsonl").write_bytes(b"changed chunks")
    elif corruption == "extra":
        shutil.copyfile(root / "source/rag_release/__init__.py", root / "source/extra.py")
    else:
        (root / "job.json").write_text("{}")
    with pytest.raises(ValueError):
        module.stage_input(root, tmp_path / "work", expected_job=expected_job, expanded_source=expected_source)
