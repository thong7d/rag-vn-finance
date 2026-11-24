"""Only committed source enters a directory context where Docker applies ignore rules."""
import io
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

from scripts import build_runtime_image as builder
from scripts.build_runtime_image import extract_context, docker_build_command


def archive(path, entries):
    with tarfile.open(path, "w") as target:
        for name, kind in entries:
            item = tarfile.TarInfo(name)
            item.type = kind
            if kind == tarfile.REGTYPE:
                item.size = 7
                target.addfile(item, io.BytesIO(b"content"))
            else:
                item.linkname = "outside"
                target.addfile(item)


def test_directory_context_preserves_committed_ignore_rules_and_source_bytes(tmp_path):
    source = tmp_path / "source.tar"
    archive(source, [(".dockerignore", tarfile.REGTYPE), ("backend/main.py", tarfile.REGTYPE)])
    context = tmp_path / "context"
    extract_context(source, context)
    assert (context / ".dockerignore").read_bytes() == b"content"
    assert (context / "backend/main.py").read_bytes() == b"content"
    iidfile = tmp_path / "image-id.txt"
    command = docker_build_command(context, commit="a" * 40, image="finance-news-runtime:test", iidfile=iidfile)
    assert command[-1] == str(context.resolve()) and command[-1] != "-"
    assert Path(command[command.index("--file") + 1]) == context.resolve() / "backend/Dockerfile"
    assert command[command.index("--build-arg") + 1] == "VCS_REF=" + "a" * 40
    assert command[command.index("--iidfile") + 1] == str(iidfile)


def test_build_loads_result_into_local_image_store_for_any_driver(tmp_path):
    command = docker_build_command(tmp_path, commit='a' * 40, image='finance-news-runtime:test',
                                   iidfile=tmp_path / 'iid')
    assert '--load' in command
    assert '--push' not in command


@pytest.mark.parametrize("name,kind", [
    ("../outside", tarfile.REGTYPE), ("/outside", tarfile.REGTYPE),
    ("C:/outside", tarfile.REGTYPE), ("..\\outside", tarfile.REGTYPE),
    ("link", tarfile.SYMTYPE), ("hardlink", tarfile.LNKTYPE), ("device", tarfile.CHRTYPE),
])
def test_context_refuses_escaping_paths_links_and_devices(tmp_path, name, kind):
    source = tmp_path / "source.tar"
    archive(source, [(name, kind)])
    with pytest.raises(ValueError):
        extract_context(source, tmp_path / "context")
    assert not (tmp_path / "outside").exists()


def test_context_never_overwrites_an_existing_directory(tmp_path):
    source = tmp_path / "source.tar"
    archive(source, [("kept", tarfile.REGTYPE)])
    context = tmp_path / "context"
    context.mkdir()
    (context / "kept").write_bytes(b"user bytes")
    with pytest.raises(ValueError):
        extract_context(source, context)
    assert (context / "kept").read_bytes() == b"user bytes"


def test_tree_object_cannot_be_declared_as_a_source_commit(monkeypatch, tmp_path):
    monkeypatch.setattr(builder.subprocess, "check_output", lambda *args, **kwargs: "tree\n")
    monkeypatch.setattr(builder.subprocess, "run", lambda *args, **kwargs: pytest.fail("Archive/build must not start"))
    output = tmp_path / "output"
    with pytest.raises(ValueError):
        builder.build_image(output=output, commit="a" * 40)
    assert not output.exists()


@pytest.fixture
def orchestration(monkeypatch, tmp_path):
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    source = tmp_path / "builder.py"
    source.write_bytes(b"executing builder version")
    monkeypatch.setattr(builder, "__file__", str(source))
    state = {"edit_during_build": False, "inspected": None}
    iid = "sha256:" + "b" * 64
    wrong = "sha256:" + "c" * 64
    def run(command, **kwargs):
        if command[0] == "git":
            archive(Path(command[command.index("--output") + 1]), [
                (".dockerignore", tarfile.REGTYPE), ("backend/Dockerfile", tarfile.REGTYPE),
            ])
        elif command[:2] == ["docker", "build"]:
            if "--iidfile" in command:
                Path(command[command.index("--iidfile") + 1]).write_text(iid)
            if state["edit_during_build"]:
                source.write_bytes(b"edited while build running")
        else:
            pytest.fail("Unexpected command")
        return subprocess.CompletedProcess(command, 0)
    def check_output(command, **kwargs):
        if command[:3] == ["git", "cat-file", "-t"]:
            return "commit\n"
        assert command[:3] == ["docker", "image", "inspect"]
        state["inspected"] = command[-1]
        return json.dumps([{"Id": iid if command[-1] == iid else wrong, "RepoDigests": [],
                            "Config": {"Labels": {"org.opencontainers.image.revision": "a" * 40}}}])
    monkeypatch.setattr(builder.subprocess, "run", run)
    monkeypatch.setattr(builder.subprocess, "check_output", check_output)
    return state, iid


def test_report_uses_this_build_iid_even_if_the_tag_is_retargeted(orchestration, tmp_path):
    state, iid = orchestration
    report = builder.build_image(output=tmp_path / "output", commit="a" * 40)
    assert state["inspected"] == iid and report["image_id"] == iid


def test_builder_edit_during_build_cannot_produce_a_success_receipt(orchestration, tmp_path):
    state, _ = orchestration
    state["edit_during_build"] = True
    output = tmp_path / "output"
    with pytest.raises(ValueError):
        builder.build_image(output=output, commit="a" * 40)
    assert not (output / "build-report.json").exists()
