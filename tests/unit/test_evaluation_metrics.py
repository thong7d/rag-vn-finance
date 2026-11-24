"""Retrieval quality uses explicit document qrels and a fixed returned-chunk cutoff."""
import math
import pytest

from rag_release.evaluation import retrieval_metrics


def test_exact_document_ids_replace_ambiguous_prefix_matching():
    metrics = retrieval_metrics(["doc-abc-extra", "doc-abc"], {"doc-abc": 1}, k=5)
    assert metrics["hit@5"] == 1
    assert metrics["mrr@5"] == .5
    assert metrics["ndcg@5"] == pytest.approx(1 / math.log2(3))


def test_ndcg_denominator_uses_all_qrels_even_when_relevant_documents_are_missing():
    actual = retrieval_metrics(["a"], {"a": 1, "b": 1, "c": 1}, k=5)
    assert actual["ndcg@5"] == pytest.approx(1 / (1 + 1 / math.log2(3) + .5))
    assert actual["recall@5"] == pytest.approx(1 / 3)


def test_repeated_chunks_of_one_document_do_not_inflate_gain_or_compress_positions():
    actual = retrieval_metrics(["a", "a", "a", "x", "b"], {"a": 1, "b": 1}, k=5)
    assert actual["recall@5"] == 1
    assert actual["ndcg@5"] == pytest.approx((1 + 1 / math.log2(6)) / (1 + 1 / math.log2(3)))
    cutoff = retrieval_metrics(["x", "x", "x", "x", "x", "a"], {"a": 1}, k=5)
    assert cutoff["hit@5"] == cutoff["mrr@5"] == cutoff["ndcg@5"] == 0


def test_graded_multi_document_qrels_and_empty_retrieval():
    actual = retrieval_metrics(["b", "a"], {"a": 3, "b": 1}, k=5)
    assert actual["ndcg@5"] == pytest.approx((1 + 7 / math.log2(3)) / (7 + 1 / math.log2(3)))
    assert retrieval_metrics([], {"a": 1}, k=5) == {
        "hit@5": 0, "mrr@5": 0, "ndcg@5": 0, "recall@5": 0,
    }


@pytest.mark.parametrize("qrels", [{}, {"a": 0}, {"a": -1}, {"a": True}, {"a": 1.5}])
def test_missing_or_invalid_qrels_are_explicit_errors(qrels):
    with pytest.raises(ValueError):
        retrieval_metrics(["a"], qrels, k=5)


@pytest.mark.parametrize("cutoff", [0, -1, True, 5.5, "5"])
def test_cutoff_is_a_positive_integer(cutoff):
    with pytest.raises(ValueError):
        retrieval_metrics(["a"], {"a": 1}, k=cutoff)
