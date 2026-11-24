"""Image identity comes from an explicit source commit and the actual packaged lock."""
import json
import pytest

from rag_release.build_identity import read_image_build, write_image_build
from rag_release.manifest import file_sha256


def test_generated_build_reads_back_against_the_actual_packaged_lock(tmp_path):
    lock=tmp_path/"uv.lock"
    lock.write_bytes(b"frozen lock bytes")
    path=tmp_path/"build-info.json"
    build=write_image_build(path,git_commit="a"*40,lock_path=lock)
    assert build.git_commit=="a"*40 and build.lock_sha256==file_sha256(lock)
    assert read_image_build(path,lock_path=lock)==build


@pytest.mark.parametrize("commit",["","main","a"*39,"A"*40,"a"*41,"a"*40+"\n"])
def test_mutable_or_invalid_source_ref_cannot_produce_image_metadata(tmp_path,commit):
    lock=tmp_path/"uv.lock"
    lock.write_bytes(b"lock")
    path=tmp_path/"build-info.json"
    with pytest.raises(ValueError):
        write_image_build(path,git_commit=commit,lock_path=lock)
    assert not path.exists()


def test_changed_packaged_lock_is_refused(tmp_path):
    lock=tmp_path/"uv.lock"
    lock.write_bytes(b"original lock")
    path=tmp_path/"build-info.json"
    write_image_build(path,git_commit="a"*40,lock_path=lock)
    lock.write_bytes(b"different lock")
    with pytest.raises(ValueError):
        read_image_build(path,lock_path=lock)


def test_existing_metadata_is_not_overwritten(tmp_path):
    lock=tmp_path/"uv.lock"
    lock.write_bytes(b"lock")
    path=tmp_path/"build-info.json"
    path.write_bytes(b"existing immutable entry")
    with pytest.raises(ValueError):
        write_image_build(path,git_commit="a"*40,lock_path=lock)
    assert path.read_bytes()==b"existing immutable entry"


@pytest.mark.parametrize("raw",[
    b"not JSON",b" "*4097,
    json.dumps({"git_commit":"a"*40,"lock_sha256":"b"*64,"token":"inline-private-token"}).encode(),
])
def test_invalid_metadata_errors_do_not_echo_input(tmp_path,raw):
    lock=tmp_path/"uv.lock"
    lock.write_bytes(b"lock")
    path=tmp_path/"build-info.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError) as exc:
        read_image_build(path,lock_path=lock)
    assert "inline-private-token" not in str(exc.value)


def test_loader_does_not_trust_a_declared_checksum_if_the_lock_is_missing(tmp_path):
    path=tmp_path/"build-info.json"
    path.write_text(json.dumps({"git_commit":"a"*40,"lock_sha256":"b"*64}))
    with pytest.raises(ValueError):
        read_image_build(path,lock_path=tmp_path/"missing.lock")
