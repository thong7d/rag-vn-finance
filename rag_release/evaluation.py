"""Explicit document-qrel metrics at the actual returned-chunk cutoff."""
import math


def retrieval_metrics(retrieved_doc_ids: list[str], qrels: dict[str, int], *, k: int) -> dict[str, float]:
    if type(k) is not int or k < 1:
        raise ValueError("Retrieval cutoff must be a positive integer")
    if (not qrels or any(not isinstance(doc_id, str) or not doc_id
                         or type(grade) is not int or grade < 0 for doc_id, grade in qrels.items())
            or not any(grade > 0 for grade in qrels.values())):
        raise ValueError("Metrics require explicit valid positive qrels")
    if any(not isinstance(doc_id, str) or not doc_id for doc_id in retrieved_doc_ids):
        raise ValueError("Retrieved IDs must be exact document IDs")
    seen, gains, first_rank, relevant = set(), [], None, 0
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        grade = qrels.get(doc_id, 0) if doc_id not in seen else 0
        seen.add(doc_id)
        if grade > 0:
            relevant += 1
            if first_rank is None:
                first_rank = rank
        gains.append((2 ** grade - 1) / math.log2(rank + 1))
    ideal = math.fsum((2 ** grade - 1) / math.log2(rank + 1)
                      for rank, grade in enumerate(sorted(qrels.values(), reverse=True)[:k], start=1))
    return {
        f"hit@{k}": float(first_rank is not None),
        f"mrr@{k}": 1.0 / first_rank if first_rank else 0.0,
        f"ndcg@{k}": math.fsum(gains) / ideal,
        f"recall@{k}": relevant / sum(grade > 0 for grade in qrels.values()),
    }
