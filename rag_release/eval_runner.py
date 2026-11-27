"""Content-free retrieval reports through the exact manifest-bound serving adapter."""
import math
from pathlib import Path

from pydantic import TypeAdapter

from rag_release.evaluation import retrieval_metrics
from rag_release.manifest import Sha256, canonical_hash, file_sha256
from rag_release.serving_retrieval import ReleaseRetriever


def prepare_retrieval_cases(retriever: ReleaseRetriever, cases, *, max_cases: int):
    """Snapshot and validate every case before any external retrieval operation."""
    if not isinstance(retriever, ReleaseRetriever):
        raise ValueError('Evaluation requires the serving ReleaseRetriever')
    if type(max_cases) is not int or not 1 <= max_cases <= 10000:
        raise ValueError('Case budget must be between one and 10000')
    if not isinstance(cases, (list, tuple)) or not 1 <= len(cases) <= max_cases:
        raise ValueError('Evaluation cases exceed the explicit invocation budget')
    prepared, seen = [], set()
    k = retriever.manifest.retrieval.final_k
    for row in cases:
        if not isinstance(row, dict) or not {'qa_id', 'question', 'qrels'} <= row.keys():
            raise ValueError('Evaluation needs qa_id, question and explicit qrels')
        identifier = TypeAdapter(Sha256).validate_python(row['qa_id'])
        question, qrels = row['question'], row['qrels']
        if (identifier in seen or not isinstance(question, str) or not question.strip()
                or len(question) > 4000 or not isinstance(qrels, dict)):
            raise ValueError('Duplicate or invalid evaluation case')
        retrieval_metrics([], qrels, k=k)
        seen.add(identifier)
        prepared.append({'qa_id': identifier, 'question': question, 'qrels': dict(qrels)})
    return prepared


def retrieval_implementation_hash():
    directory = Path(__file__).parent
    return canonical_hash({
        'sources': {path.name: file_sha256(path) for path in sorted(directory.glob('*.py'))},
        'lock_sha256': file_sha256(directory.parent / 'uv.lock'),
    })


def retrieval_report(retriever, prepared, outcomes, *, max_cases, variant="single_query"):
    complete = all(row['status'] != 'evaluation_error' for row in outcomes)
    metrics = None
    if complete:
        names = outcomes[0]['metrics']
        metrics = {name: math.fsum(row['metrics'][name] for row in outcomes) / len(outcomes)
                   for name in names}
    return {'schema_version': 1, 'operation': 'retrieval-evaluation', 'variant': variant,
            'implementation_sha256': retrieval_implementation_hash(),
            'release_id': retriever.manifest.release_id, 'input_sha256': canonical_hash(prepared),
            'cutoff': retriever.manifest.retrieval.final_k, 'max_cases': max_cases, 'cases': outcomes,
            'metrics': metrics, 'complete': complete,
            'gate_eligible': all(row['status'] == 'ok' for row in outcomes)}


async def evaluate_retrieval(
    retriever: ReleaseRetriever,
    cases,
    *,
    run_sync,
    max_cases: int,
    variant: str = 'single_query',
    decompose_fn=None,
):
    """Evaluate retrieval variants through the serving ReleaseRetriever. max_cases is invocation-only."""
    allowed_variants = ('single_query', 'dense_only', 'sparse_only', 'hybrid_rrf', 'decomposed_hybrid_rerank')
    if variant not in allowed_variants:
        raise ValueError(f'Unsupported retrieval evaluation variant: {variant}')
    if variant == 'decomposed_hybrid_rerank' and decompose_fn is None:
        raise ValueError('decomposed_hybrid_rerank variant requires decompose_fn')
    prepared = prepare_retrieval_cases(retriever, cases, max_cases=max_cases)
    k = retriever.manifest.retrieval.final_k
    retriever_variant = 'hybrid_rerank' if variant in ('single_query', 'decomposed_hybrid_rerank') else variant
    outcomes = []
    for row in prepared:
        try:
            queries = [row['question']]
            if variant == 'decomposed_hybrid_rerank':
                queries = await run_sync(decompose_fn, row['question'])
                if not isinstance(queries, (list, tuple)) or not queries:
                    queries = [row['question']]
            result = await retriever.retrieve(
                row['question'], list(queries), run_sync=run_sync, variant=retriever_variant,
            )
            if any(s.release_id != retriever.manifest.release_id for s in result.sources):
                raise ValueError('Evaluation source release mismatch')
            scores = retrieval_metrics([s.doc_id for s in result.sources], row['qrels'], k=k)
            outcomes.append({'qa_id': row['qa_id'], 'status': 'degraded' if result.degraded else 'ok',
                             'degraded': list(result.degraded), 'metrics': scores,
                             'chunk_ids': [s.chunk_id for s in result.sources],
                             'doc_ids': [s.doc_id for s in result.sources]})
        except Exception:
            # Cancellation and process-level failures propagate; raw exception text is private.
            outcomes.append({'qa_id': row['qa_id'], 'status': 'evaluation_error',
                             'error_code': 'RETRIEVAL_FAILED'})
    return retrieval_report(retriever, prepared, outcomes, max_cases=max_cases, variant=variant)
