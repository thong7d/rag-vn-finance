"""CPU-only boundary tests; these do not substitute for a real GPU canary."""
import hashlib
from pathlib import Path

import pytest

from embedding_space.protocol import (
    MODEL_REVISION, contract_for_snapshot, input_fingerprint, prepare_input,
)
from rag_release.encoder_gateway import EncoderContract
from rag_release.manifest import ReleaseManifest, canonical_hash
from tests.unit.test_release_manifest import payload


@pytest.mark.parametrize("kind,prefix", [("query", "query: "), ("passage", "passage: ")])
def test_space_applies_kind_prefix_without_stripping_or_interpreting_user_text(kind, prefix):
    text = " passage: original whitespace "
    assert prepare_input(text, kind) == prefix + text
    assert input_fingerprint(text, kind) == canonical_hash({"kind": kind, "text": text})


@pytest.mark.parametrize("text,kind", [
    ("", "query"), (" ", "passage"), (None, "query"), ("text", "system"),
    ("x" * 4001, "query"), ("x" * 16001, "passage"), ("ế" * 9000, "passage"),
])
def test_space_refuses_unbounded_or_invalid_inputs_before_tokenization(text, kind):
    with pytest.raises(ValueError):
        prepare_input(text, kind)


def test_metadata_reports_resolved_snapshot_and_actual_reviewed_source_hashes(tmp_path):
    root = tmp_path / "space"
    root.mkdir()
    for name in ["app.py", "protocol.py", "requirements.txt"]:
        (root / name).write_text("reviewed " + name, encoding="utf-8")
    contract = contract_for_snapshot(MODEL_REVISION, dimensions=1024, root=root)
    parsed = EncoderContract.model_validate(contract)
    data = payload()
    data["embedding"]["revision"] = data["chunker"]["tokenizer_revision"] = MODEL_REVISION
    manifest = ReleaseManifest.create(**data)
    assert parsed == EncoderContract.for_release(
        manifest, implementation_sha256=canonical_hash({
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ["app.py", "protocol.py"]
        }),
        dependency_lock_sha256=hashlib.sha256((root / "requirements.txt").read_bytes()).hexdigest(),
    )
    (root / "app.py").write_text("changed source", encoding="utf-8")
    assert contract_for_snapshot(MODEL_REVISION, dimensions=1024, root=root) != contract


@pytest.mark.parametrize("revision,dimensions", [
    ("main", 1024), ("1" * 40, 1024), (MODEL_REVISION, 768),
])
def test_space_cannot_claim_pinned_metadata_for_unknown_snapshot_or_wrong_model_size(
        tmp_path, revision, dimensions):
    with pytest.raises(ValueError):
        contract_for_snapshot(revision, dimensions=dimensions, root=Path(tmp_path))
