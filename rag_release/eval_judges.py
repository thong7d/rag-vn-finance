"""Versioned AIO LLM Judge, RAGAS Judge, confidence intervals, and release promotion gates."""
import json
import math
from pathlib import Path
from typing import Any, Callable, Literal

from rag_release.manifest import canonical_hash, file_sha256

AIO_JUDGE_VERSION = "aio-v1.0"
RAGAS_JUDGE_VERSION = "ragas-v1.0"

AIO_JUDGE_SYSTEM_PROMPT = (
    "You are an impartial Vietnamese financial RAG evaluator (AIO LLM Judge). "
    "Evaluate the generated answer against the retrieved context and user question. "
    "Score faithfulness (0.0 to 1.0) and answer_relevancy (0.0 to 1.0). "
    'Return strict JSON only: {"faithfulness": <float>, "answer_relevancy": <float>}.'
)

RAGAS_JUDGE_SYSTEM_PROMPT = (
    "You are a RAGAS-protocol evaluator for Vietnamese financial QA. "
    "Decompose claims in the answer to measure faithfulness against the retrieved context (0.0 to 1.0), "
    "and measure answer_relevancy to the user question (0.0 to 1.0). "
    'Return strict JSON only: {"faithfulness": <float>, "answer_relevancy": <float>}.'
)

DEFAULT_RETRIEVAL_MAX_DECLINE = 0.02
DEFAULT_MIN_FAITHFULNESS = 0.90
DEFAULT_MIN_ANSWER_RELEVANCY = 0.80


def _judge_implementation_hash() -> str:
    directory = Path(__file__).parent
    return canonical_hash({
        "sources": {path.name: file_sha256(path) for path in sorted(directory.glob("*.py"))},
        "lock_sha256": file_sha256(directory.parent / "uv.lock"),
    })


def summarize_metric(values: list[float]) -> dict[str, Any]:
    """Compute sample mean, standard deviation, and 95% confidence interval half-width."""
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci95_half_width": None, "ci95_low": None, "ci95_high": None}
    mean = math.fsum(values) / n
    if n == 1:
        return {"n": 1, "mean": mean, "std": 0.0, "ci95_half_width": 0.0, "ci95_low": mean, "ci95_high": mean}
    variance = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
    std = math.sqrt(variance)
    # Use 1.96 normal approximation for n>=30 and slightly wider 2.093 for small n
    z = 1.96 if n >= 30 else 2.093
    half_width = z * std / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95_half_width": half_width,
        "ci95_low": max(0.0, mean - half_width),
        "ci95_high": min(1.0, mean + half_width),
    }


def parse_judge_scores(raw_text: str) -> tuple[float, float]:
    """Parse strict [0, 1] faithfulness and answer_relevancy scores from judge output."""
    text = raw_text.strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Judge output does not contain a JSON object")
    payload = json.loads(text[start:end + 1])
    if not isinstance(payload, dict):
        raise ValueError("Judge JSON payload must be an object")
    faith = payload.get("faithfulness")
    relev = payload.get("answer_relevancy")
    if isinstance(faith, dict):
        faith = faith.get("score")
    if isinstance(relev, dict):
        relev = relev.get("score")
    if isinstance(faith, bool) or isinstance(relev, bool):
        raise ValueError("Judge scores must be numeric, not boolean")
    faith_f = float(faith)
    relev_f = float(relev)
    if not (math.isfinite(faith_f) and math.isfinite(relev_f)):
        raise ValueError("Judge scores must be finite")
    if not (0.0 <= faith_f <= 1.0 and 0.0 <= relev_f <= 1.0):
        raise ValueError("Judge scores must be within [0.0, 1.0]")
    return faith_f, relev_f


async def run_judge_evaluation(
    cases: list[dict[str, Any]],
    *,
    judge_family: Literal["aio", "ragas"],
    judge_model: str,
    invoke_judge: Callable[[str, str], str],
    run_sync: Callable,
    release_id: str,
    max_cases: int,
) -> dict[str, Any]:
    """
    Evaluate generated answers with a versioned AIO or RAGAS judge.
    Infrastructure/judge errors are recorded explicitly as `evaluation_error` and
    never converted into 0.0 quality scores.
    """
    if judge_family not in ("aio", "ragas"):
        raise ValueError("judge_family must be 'aio' or 'ragas'")
    if type(max_cases) is not int or not 1 <= max_cases <= 10000:
        raise ValueError("max_cases must be between 1 and 10000")
    if not isinstance(cases, (list, tuple)) or not 1 <= len(cases) <= max_cases:
        raise ValueError("Evaluation cases exceed the explicit invocation budget")

    system_prompt = AIO_JUDGE_SYSTEM_PROMPT if judge_family == "aio" else RAGAS_JUDGE_SYSTEM_PROMPT
    judge_version = AIO_JUDGE_VERSION if judge_family == "aio" else RAGAS_JUDGE_VERSION

    outcomes: list[dict[str, Any]] = []
    faith_values: list[float] = []
    relev_values: list[float] = []

    for row in cases:
        qa_id = row["qa_id"]
        if row.get("generation_error") or not str(row.get("answer", "")).strip():
            outcomes.append({
                "qa_id": qa_id,
                "status": "evaluation_error",
                "error_code": "GENERATION_FAILED",
            })
            continue
        user_prompt = (
            f"Question: {str(row['question'])[:600]}\n\n"
            f"Context: {str(row.get('context', ''))[:4000]}\n\n"
            f"Answer: {str(row['answer'])[:1500]}"
        )
        try:
            raw_output = await run_sync(invoke_judge, system_prompt, user_prompt)
            faith, relev = parse_judge_scores(raw_output)
            faith_values.append(faith)
            relev_values.append(relev)
            outcomes.append({
                "qa_id": qa_id,
                "status": "ok",
                "metrics": {"faithfulness": faith, "answer_relevancy": relev},
            })
        except Exception:
            outcomes.append({
                "qa_id": qa_id,
                "status": "evaluation_error",
                "error_code": "JUDGE_FAILED",
            })

    error_count = sum(1 for item in outcomes if item["status"] == "evaluation_error")
    complete = error_count == 0
    metrics = None
    if complete:
        metrics = {
            "faithfulness": summarize_metric(faith_values),
            "answer_relevancy": summarize_metric(relev_values),
        }

    return {
        "schema_version": 1,
        "operation": "end-to-end-judge-evaluation",
        "judge_family": judge_family,
        "judge_version": judge_version,
        "judge_model": judge_model,
        "prompt_sha256": canonical_hash({"system_prompt": system_prompt}),
        "implementation_sha256": _judge_implementation_hash(),
        "release_id": release_id,
        "input_sha256": canonical_hash([{"qa_id": r["qa_id"], "question": r["question"]} for r in cases]),
        "total_cases": len(cases),
        "evaluated_count": len(faith_values),
        "error_count": error_count,
        "complete": complete,
        "gate_eligible": complete,
        "metrics": metrics,
        "cases": outcomes,
    }


def evaluate_release_gate(
    *,
    baseline_retrieval: dict[str, Any],
    candidate_retrieval: dict[str, Any],
    holdout_ragas: dict[str, Any],
    max_retrieval_decline: float = DEFAULT_RETRIEVAL_MAX_DECLINE,
    min_faithfulness: float = DEFAULT_MIN_FAITHFULNESS,
    min_answer_relevancy: float = DEFAULT_MIN_ANSWER_RELEVANCY,
) -> dict[str, Any]:
    """
    Enforce the Senior acceptance gates:
    - All evaluations must be complete and gate-eligible (zero evaluation_error / degradation).
    - Hit@k and MRR@k must not decline by more than 0.02 vs reproduced baseline.
    - Holdout RAGAS faithfulness >= 0.90 and answer_relevancy >= 0.80.
    """
    reasons: list[str] = []

    if not baseline_retrieval.get("complete") or not baseline_retrieval.get("gate_eligible"):
        reasons.append("Baseline retrieval evaluation is incomplete or degraded")
    if not candidate_retrieval.get("complete") or not candidate_retrieval.get("gate_eligible"):
        reasons.append("Candidate retrieval evaluation is incomplete or degraded")
    if not holdout_ragas.get("complete") or holdout_ragas.get("error_count", 0) > 0:
        reasons.append("Holdout RAGAS evaluation is incomplete or contains evaluator errors")
    if holdout_ragas.get("judge_family") != "ragas":
        reasons.append("Release gate requires separate RAGAS judge evaluation")

    deltas: dict[str, float] = {}
    if baseline_retrieval.get("metrics") and candidate_retrieval.get("metrics"):
        k = candidate_retrieval.get("cutoff", 5)
        for metric_prefix in ("hit", "mrr"):
            key = f"{metric_prefix}@{k}"
            base_val = baseline_retrieval["metrics"].get(key)
            cand_val = candidate_retrieval["metrics"].get(key)
            if base_val is None or cand_val is None:
                reasons.append(f"Missing retrieval metric {key}")
            else:
                decline = base_val - cand_val
                deltas[f"{key}_decline"] = decline
                if decline > max_retrieval_decline + 1e-12:
                    reasons.append(f"{key} declined by {decline:.4f} > {max_retrieval_decline:.4f}")

    ragas_metrics = holdout_ragas.get("metrics") or {}
    faith_mean = (ragas_metrics.get("faithfulness") or {}).get("mean")
    relev_mean = (ragas_metrics.get("answer_relevancy") or {}).get("mean")
    if faith_mean is None or faith_mean < min_faithfulness:
        reasons.append(f"Holdout RAGAS faithfulness {faith_mean} < {min_faithfulness}")
    if relev_mean is None or relev_mean < min_answer_relevancy:
        reasons.append(f"Holdout RAGAS answer_relevancy {relev_mean} < {min_answer_relevancy}")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "deltas": deltas,
        "thresholds": {
            "max_retrieval_decline": max_retrieval_decline,
            "min_faithfulness": min_faithfulness,
            "min_answer_relevancy": min_answer_relevancy,
        },
        "holdout_faithfulness": faith_mean,
        "holdout_answer_relevancy": relev_mean,
    }
