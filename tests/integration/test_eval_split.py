"""Questions from one article never cross tuning/holdout; excluded years stay auditable."""
import copy

import pytest

from rag_release.eval_dataset import split_qa


def qa(doc, index=0):
    return {"question": f"What happened to {doc}, variant {index}?",
            "ground_truth": "Historical answer", "contexts": ["Original evidence"], "doc_id": doc}


def test_split_is_grouped_by_document_deterministic_and_scope_auditable():
    rows = [qa("a", 1), qa("a", 2), qa("b"), qa("c"), qa("d"), qa("future")]
    years = {"a": 2024, "b": 2023, "c": 2022, "d": 2015, "future": 2025}
    indexed = {"a", "b", "c", "d"}
    before = copy.deepcopy(rows)
    result = split_qa(rows, document_years=years, indexed_doc_ids=indexed,
                      seed="fixed-v1", tuning_fraction=.5)
    assert result == split_qa(list(reversed(rows)), document_years=years,
                              indexed_doc_ids=indexed, seed="fixed-v1", tuning_fraction=.5)
    tuning, holdout, excluded = result["tuning"], result["holdout"], result["excluded"]
    assert len(tuning) + len(holdout) == 5 and len(excluded) == 1
    assert excluded[0]["doc_id"] == "future" and excluded[0]["reason"] == "OUTSIDE_CORPUS_WINDOW"
    assert {r["doc_id"] for r in tuning}.isdisjoint({r["doc_id"] for r in holdout})
    assert len({r["doc_id"] for r in tuning}) == len({r["doc_id"] for r in holdout}) == 2
    assert all(r["qrels"] == {r["doc_id"]: 1} for r in tuning + holdout)
    assert all(r["contexts"] == ["Original evidence"] for r in tuning + holdout)
    assert set(result["canary_ids"]) <= {r["qa_id"] for r in tuning}
    assert rows == before and indexed == {"a", "b", "c", "d"}


@pytest.mark.parametrize("failure", ["missing_year", "missing_index", "duplicate", "cross_doc_question"])
def test_split_refuses_unexplained_missing_evidence_or_question_leakage(failure):
    rows, years, indexed = [qa("a"), qa("b")], {"a": 2024, "b": 2023}, {"a", "b"}
    if failure == "missing_year":
        del years["a"]
    elif failure == "missing_index":
        indexed.remove("a")
    elif failure == "duplicate":
        rows.append(qa("a"))
    else:
        rows[1]["question"] = "  " + rows[0]["question"].upper() + "  "
    with pytest.raises(ValueError):
        split_qa(rows, document_years=years, indexed_doc_ids=indexed,
                 seed="fixed-v1", tuning_fraction=.5)

def test_eval_split_cli_preserves_excluded_rows_and_publishes_versioned_files(tmp_path):
    import json
    from tests.integration.test_pipeline_cli import run_cli
    from tests.unit.test_corpus_pipeline import article

    source, qa_path = tmp_path / "source.jsonl", tmp_path / "qa.jsonl"
    rows = [article("a"), article("b"), article("future", time="2025-03-01T00:00:00", year=2025)]
    source.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    qa_path.write_text("\n".join(json.dumps(qa(identifier)) for identifier in ["a", "b", "future"]) + "\n",
                       encoding="utf-8")
    base, output = tmp_path / "base", tmp_path / "split"
    validated = run_cli("validate", "--input", source, "--output", base)
    assert validated.returncode == 0, validated.stderr
    result = run_cli("eval-split", "--qa", qa_path, "--source", source,
                     "--corpus", base / "documents.jsonl", "--seed", "fixed-v1",
                     "--tuning-fraction", ".5", "--output", output)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["accepted_qa_count"] == 2 and report["excluded_qa_count"] == 1
    assert report["tuning_documents"] == report["holdout_documents"] == 1
    assert report["indexed_document_count"] == 2
    assert report == json.loads((output / "report.json").read_bytes())
    excluded = [json.loads(line) for line in (output / "excluded.jsonl").read_text(encoding="utf-8").splitlines()]
    assert excluded[0]["doc_id"] == "future" and excluded[0]["publication_year"] == 2025
    before = (output / "holdout.jsonl").read_bytes()
    rerun = run_cli("eval-split", "--qa", qa_path, "--source", source,
                    "--corpus", base / "documents.jsonl", "--seed", "fixed-v1",
                    "--tuning-fraction", ".5", "--output", output)
    assert rerun.returncode == 0 and before == (output / "holdout.jsonl").read_bytes()
