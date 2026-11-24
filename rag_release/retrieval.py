"""Shared bounded query execution; each query/modality keeps its own ranked list."""
import asyncio
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalBatch:
    queries: tuple[str, ...]
    rank_lists: list[list[tuple[str, float]]]
    degraded: tuple[str, ...]


async def collect_rank_lists(
    queries, *, dense, sparse, candidates, max_subqueries, parallel_queries, run_sync,
) -> RetrievalBatch:
    for value, upper in [(candidates, 100), (max_subqueries, 3), (parallel_queries, 3)]:
        if type(value) is not int or not 1 <= value <= upper:
            raise ValueError("Retrieval limits must be bounded positive integers")
    if not isinstance(queries, (list, tuple)) or not queries or any(
        not isinstance(query, str) or not query.strip() or len(query) > 4000 for query in queries
    ):
        raise ValueError("Retrieval needs nonempty bounded query text")
    plan = tuple(dict.fromkeys(query.strip() for query in queries))[:max_subqueries]
    semaphore = asyncio.Semaphore(parallel_queries)
    degraded = set()

    async def fetch(name, function, query):
        try:
            result = await run_sync(function, query, candidates)
            if not isinstance(result, list) or any(
                not isinstance(item, (list, tuple)) or len(item) != 2
                or not isinstance(item[0], str) or not item[0]
                for item in result
            ):
                raise ValueError("Invalid retrieval ranking")
            return result
        except Exception:
            # Cancellation is a BaseException and must propagate to the caller/worker tracker.
            degraded.add(name)
            return []

    async def retrieve_query(query):
        async with semaphore:
            # Bound whole subqueries. A failed dense call still permits this query's sparse lookup.
            dense_list = await fetch("dense", dense, query)
            sparse_list = await fetch("sparse", sparse, query)
            return [dense_list, sparse_list]

    batches = await asyncio.gather(*(retrieve_query(query) for query in plan))
    return RetrievalBatch(plan, [ranking for pair in batches for ranking in pair], tuple(sorted(degraded)))
