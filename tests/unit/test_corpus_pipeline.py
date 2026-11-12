"""Validated corpus identity and controlled deltas are deterministic and preserve source IDs."""
import copy

import pytest

from rag_release.corpus import validate_records, apply_delta, corpus_fingerprint


def article(doc_id="doc-a", **overrides):
    return {
        "doc_id": doc_id, "title": "Financial history", "url": "https://example.invalid/" + doc_id,
        "time": "2020-04-15T09:30:00+07:00", "year": 2020, "source": "example",
        "category": "finance", "tickers": ["ABC"],
        "content": "Historical financial evidence with a publication date. " * 5,
        **overrides,
    }


def test_validation_preserves_ids_and_fingerprints_are_independent_of_source_row_order():
    rows = [article("doc-a"), article("doc-b")]
    first, reversed_batch = validate_records(rows), validate_records(list(reversed(rows)))
    assert [doc.doc_id for doc in first.documents] == ["doc-a", "doc-b"]
    assert first.fingerprint == reversed_batch.fingerprint == corpus_fingerprint(first.documents)
    assert not first.quarantine


@pytest.mark.parametrize("overrides,reason", [
    ({"year": 2025, "time": "2025-01-01"}, "OUTSIDE_CORPUS_WINDOW"),
    ({"content": ""}, "INVALID_SCHEMA"),
    ({"url": "javascript:alert(1)"}, "INVALID_SCHEMA"),
    ({"time": "not-a-date"}, "INVALID_TIME"),
    ({"year": 2021}, "YEAR_MISMATCH"),
])
def test_invalid_rows_are_quarantined_without_rewriting_source(overrides, reason):
    source = article(**overrides)
    before = copy.deepcopy(source)
    result = validate_records([article("valid-doc"), source])
    assert [doc.doc_id for doc in result.documents] == ["valid-doc"]
    assert len(result.quarantine) == 1 and result.quarantine[0].reason == reason
    assert source == before


def test_derived_document_ids_match_the_existing_qa_corpus_convention():
    import hashlib
    source = article()
    source.pop("doc_id")
    result = validate_records([source])
    assert result.documents[0].doc_id == hashlib.sha256(source["url"].encode()).hexdigest()[:16]


def test_identical_duplicates_are_deduplicated_but_conflicting_ids_are_excluded():
    good = article("good")
    conflict = article("conflict")
    result = validate_records([good, good, conflict, article("conflict", content="Changed evidence. " * 10)])
    assert [doc.doc_id for doc in result.documents] == ["good"]
    assert sorted(row.reason for row in result.quarantine) == [
        "CONFLICTING_DOCUMENT_ID", "CONFLICTING_DOCUMENT_ID", "DUPLICATE_DOCUMENT_ID",
    ]


def test_controlled_add_update_delete_is_reproducible_from_the_same_base():
    base = validate_records([article("doc-a"), article("doc-b")]).documents
    changes = [
        {"op": "add", "doc_id": "doc-c", "document": article("doc-c")},
        {"op": "update", "doc_id": "doc-a", "document": article("doc-a", content="Updated evidence. " * 12)},
        {"op": "delete", "doc_id": "doc-b"},
    ]
    result = apply_delta(base, changes, expected_base_sha256=corpus_fingerprint(base))
    repeated = apply_delta(base, changes, expected_base_sha256=corpus_fingerprint(base))
    assert [doc.doc_id for doc in result] == ["doc-a", "doc-c"]
    assert corpus_fingerprint(result) == corpus_fingerprint(repeated)
    assert result[0].content.startswith("Updated")
    assert corpus_fingerprint(result) != corpus_fingerprint(base)


@pytest.mark.parametrize("changes", [
    [{"op": "delete", "doc_id": "absent"}],
    [{"op": "add", "doc_id": "doc-a", "document": article("doc-a")}],
    [{"op": "update", "doc_id": "absent", "document": article("absent")}],
    [{"op": "delete", "doc_id": "doc-a"}, {"op": "delete", "doc_id": "doc-a"}],
    [{"op": "add", "doc_id": "doc-b", "document": article("wrong-id")}],
])
def test_delta_refuses_ambiguous_or_invalid_preconditions(changes):
    base = validate_records([article("doc-a")]).documents
    with pytest.raises(ValueError):
        apply_delta(base, changes, expected_base_sha256=corpus_fingerprint(base))


def test_delta_refuses_a_different_base_release():
    base = validate_records([article("doc-a")]).documents
    with pytest.raises(ValueError):
        apply_delta(base, [], expected_base_sha256="0" * 64)
