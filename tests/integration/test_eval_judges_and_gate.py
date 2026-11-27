"""Integration tests for ablation retrieval variants, versioned AIO/RAGAS judges, and release gates."""
import pytest

from rag_release.eval_judges import evaluate_release_gate, parse_judge_scores, run_judge_evaluation
from rag_release.eval_runner import evaluate_retrieval
from tests.integration.test_release_retriever import adapter as adapter
from tests.integration.test_release_retriever import resource_source as resource_source
from tests.integration.test_retrieval_eval_runner import case, inline


async def test_retrieval_ablation_variants_share_serving_retriever(adapter):
    cases = [case()]
    for variant in ("dense_only", "sparse_only", "hybrid_rrf", "single_query"):
        report = await evaluate_retrieval(adapter.value, cases, run_sync=inline, max_cases=1, variant=variant)
        assert report["variant"] == variant
        assert report["complete"] is True
        assert report["gate_eligible"] is True
        assert report["metrics"] is not None

    decomposed = await evaluate_retrieval(
        adapter.value,
        cases,
        run_sync=inline,
        max_cases=1,
        variant="decomposed_hybrid_rerank",
        decompose_fn=lambda q: [q, f"{q} chi tiết"],
    )
    assert decomposed["variant"] == "decomposed_hybrid_rerank"
    assert decomposed["complete"] is True


async def test_judge_errors_never_become_zero_scores():
    cases = [
        {"qa_id": "a" * 64, "question": "Q1", "context": "C1", "answer": "A1"},
        {"qa_id": "b" * 64, "question": "Q2", "context": "C2", "answer": "A2"},
    ]
    calls = 0

    def flaky_judge(system_prompt, user_prompt):
        nonlocal calls
        calls += 1
        if calls == 1:
            return '{"faithfulness": 0.95, "answer_relevancy": 0.88}'
        raise RuntimeError("upstream 429")

    report = await run_judge_evaluation(
        cases,
        judge_family="ragas",
        judge_model="test-judge-v1",
        invoke_judge=flaky_judge,
        run_sync=inline,
        release_id="c" * 64,
        max_cases=2,
    )
    assert report["complete"] is False
    assert report["gate_eligible"] is False
    assert report["error_count"] == 1
    assert report["evaluated_count"] == 1
    assert report["metrics"] is None
    assert report["cases"][1]["status"] == "evaluation_error"
    assert report["cases"][1]["error_code"] == "JUDGE_FAILED"


async def test_aio_and_ragas_judges_are_separate_and_gate_enforces_thresholds():
    cases = [{"qa_id": "a" * 64, "question": "Q1", "context": "C1", "answer": "A1"}]
    aio_report = await run_judge_evaluation(
        cases,
        judge_family="aio",
        judge_model="aio-model",
        invoke_judge=lambda s, u: '<think>ok</think>{"faithfulness": 0.96, "answer_relevancy": 0.92}',
        run_sync=inline,
        release_id="c" * 64,
        max_cases=1,
    )
    ragas_report = await run_judge_evaluation(
        cases,
        judge_family="ragas",
        judge_model="ragas-model",
        invoke_judge=lambda s, u: '{"faithfulness": 0.92, "answer_relevancy": 0.84}',
        run_sync=inline,
        release_id="c" * 64,
        max_cases=1,
    )
    assert aio_report["judge_family"] == "aio"
    assert ragas_report["judge_family"] == "ragas"
    assert aio_report["prompt_sha256"] != ragas_report["prompt_sha256"]

    base_ret = {"complete": True, "gate_eligible": True, "cutoff": 5, "metrics": {"hit@5": 0.90, "mrr@5": 0.80}}
    cand_ret = {"complete": True, "gate_eligible": True, "cutoff": 5, "metrics": {"hit@5": 0.89, "mrr@5": 0.79}}
    verdict = evaluate_release_gate(
        baseline_retrieval=base_ret, candidate_retrieval=cand_ret, holdout_ragas=ragas_report,
    )
    assert verdict["passed"] is True

    # Reject if retrieval drops > 0.02
    bad_ret = {"complete": True, "gate_eligible": True, "cutoff": 5, "metrics": {"hit@5": 0.85, "mrr@5": 0.80}}
    blocked = evaluate_release_gate(
        baseline_retrieval=base_ret, candidate_retrieval=bad_ret, holdout_ragas=ragas_report,
    )
    assert blocked["passed"] is False
    assert any("hit@5 declined" in r for r in blocked["reasons"])

    # Reject if AIO is passed instead of RAGAS
    wrong_judge = evaluate_release_gate(
        baseline_retrieval=base_ret, candidate_retrieval=cand_ret, holdout_ragas=aio_report,
    )
    assert wrong_judge["passed"] is False


def test_parse_judge_scores_rejects_booleans_and_out_of_range():
    with pytest.raises(ValueError):
        parse_judge_scores('{"faithfulness": true, "answer_relevancy": 0.9}')
    with pytest.raises(ValueError):
        parse_judge_scores('{"faithfulness": 1.2, "answer_relevancy": 0.9}')
