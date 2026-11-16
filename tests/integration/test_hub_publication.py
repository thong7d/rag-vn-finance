"""Publication pins a verified commit and refuses public repos, corruption and overwrites."""
import shutil
from types import SimpleNamespace

import pytest

from rag_release.publication import publish_sparse
from rag_release.sparse import build_sparse
from tests.integration.test_sparse_artifact import chunk_source


class FakeHub:
    def __init__(self, root):
        self.root, self.exists, self.private, self.uploads = root, False, True, 0
        self.sha = "1" * 40
        self.files = {}

    def repo_exists(self, **_):
        return self.exists

    def create_repo(self, **kwargs):
        assert kwargs["private"] is True and kwargs["exist_ok"] is False
        self.exists = True

    def repo_info(self, **_):
        return SimpleNamespace(private=self.private, sha=self.sha)

    def get_paths_info(self, *, paths, **_):
        return [path for path in paths if path in self.files]

    def upload_file(self, *, path_or_fileobj, path_in_repo, parent_commit, **_):
        assert parent_commit == self.sha and path_in_repo not in self.files
        target = self.root / "remote.sqlite"
        shutil.copyfile(path_or_fileobj, target)
        self.files[path_in_repo] = target
        self.uploads += 1
        self.sha = "2" * 40
        return SimpleNamespace(oid=self.sha)

    def download(self, *, filename, revision, **_):
        assert revision == self.sha
        return self.files[filename]


def sparse_source(tmp_path):
    source, config = chunk_source(tmp_path)
    output = tmp_path / "sparse"
    report = build_sparse(source, config=config, output=output)
    return output, report


def test_private_publication_checks_actual_download_and_reuses_pinned_receipt(tmp_path):
    source, report = sparse_source(tmp_path)
    api = FakeHub(tmp_path)
    output = tmp_path / "published"
    receipt = publish_sparse(source, repo_id="test/private-releases", output=output,
                             api=api, download_file=api.download)
    artifact = receipt["artifact"]
    assert artifact["revision"] == "2" * 40
    assert artifact["sha256"] == report["sqlite_sha256"]
    assert artifact["size_bytes"] == (source / "index.sqlite").stat().st_size
    assert artifact["filename"] == "sqlite/" + report["sqlite_sha256"] + ".sqlite"
    assert api.uploads == 1
    assert receipt == publish_sparse(source, repo_id="test/private-releases", output=output,
                                     api=api, download_file=api.download)
    assert api.uploads == 1
    assert receipt["chunk_count"] == report["chunk_count"]
    # A content-addressed path already present in the repo is reused, never overwritten.
    assert receipt["artifact"] == publish_sparse(
        source, repo_id="test/private-releases", output=tmp_path / "again",
        api=api, download_file=api.download,
    )["artifact"]
    assert api.uploads == 1


def test_public_repository_is_refused_without_upload_or_visibility_change(tmp_path):
    source, _ = sparse_source(tmp_path)
    api = FakeHub(tmp_path)
    api.exists, api.private = True, False
    with pytest.raises(ValueError):
        publish_sparse(source, repo_id="test/public-releases", output=tmp_path / "out",
                       api=api, download_file=api.download)
    assert api.uploads == 0 and api.private is False


def test_remote_corruption_blocks_local_receipt(tmp_path):
    source, _ = sparse_source(tmp_path)
    api = FakeHub(tmp_path)
    corrupt = tmp_path / "corrupt.sqlite"
    corrupt.write_bytes(b"wrong content")
    with pytest.raises(ValueError):
        publish_sparse(source, repo_id="test/private-releases", output=tmp_path / "out",
                       api=api, download_file=lambda **_: corrupt)
    assert not (tmp_path / "out").exists()


def test_local_corruption_is_refused_before_any_remote_mutation(tmp_path):
    source, _ = sparse_source(tmp_path)
    with (source / "index.sqlite").open("ab") as stream:
        stream.write(b"bad")
    api = FakeHub(tmp_path)
    with pytest.raises(ValueError):
        publish_sparse(source, repo_id="test/private-releases", output=tmp_path / "out",
                       api=api, download_file=api.download)
    assert not api.exists and api.uploads == 0

@pytest.mark.parametrize("field,value", [
    ("corpus_sha256", "f" * 64), ("config_sha256", "f" * 64),
    ("chunks_sha256", "f" * 64), ("documents_indexed", 999),
])
def test_publication_refuses_report_metadata_that_disagrees_with_the_sqlite_content(tmp_path, field, value):
    import json
    from rag_release.manifest import canonical_bytes
    source, _ = sparse_source(tmp_path)
    path = source / "report.json"
    report = json.loads(path.read_bytes())
    report[field] = value
    path.write_bytes(canonical_bytes(report))
    api = FakeHub(tmp_path)
    with pytest.raises(ValueError):
        publish_sparse(source, repo_id="test/private-releases", output=tmp_path / "out",
                       api=api, download_file=api.download)
    assert not api.exists and api.uploads == 0

def test_publish_sparse_cli_uses_the_verified_publication_flow(tmp_path, monkeypatch, capsys):
    import json
    import huggingface_hub
    from rag_release.__main__ import main
    source, report = sparse_source(tmp_path)
    api = FakeHub(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "fake-test-token")
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **_: api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", api.download)
    output = tmp_path / "publication"
    assert main(["publish-sparse", "--input", str(source), "--repo-id", "test/private-releases",
                 "--output", str(output), "--cache-dir", str(tmp_path / "download-cache")]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["artifact"]["sha256"] == report["sqlite_sha256"]
    assert result["artifact"]["revision"] == "2" * 40

def test_source_report_changed_after_read_is_refused_even_if_a_later_hash_matches_new_bytes(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from rag_release.manifest import canonical_bytes
    source, _ = sparse_source(tmp_path)
    report_path = source / "report.json"
    original_read = Path.read_bytes
    changed = False
    def mutate_after_read(path):
        nonlocal changed
        raw = original_read(path)
        if path == report_path and not changed:
            changed = True
            altered = json.loads(raw)
            altered["corpus_sha256"] = "f" * 64
            path.write_bytes(canonical_bytes(altered))
        return raw
    monkeypatch.setattr(Path, "read_bytes", mutate_after_read)
    api = FakeHub(tmp_path)
    with pytest.raises(ValueError):
        publish_sparse(source, repo_id="test/private-releases", output=tmp_path / "out",
                       api=api, download_file=api.download)
    assert not (tmp_path / "out").exists()
