"""Rank fusion shared by serving and evaluation, independent of score scales."""
import math
from collections import defaultdict


def reciprocal_rank_fusion(
    rank_lists: list[list[tuple[str, float]]], *, k: int, limit: int,
) -> list[tuple[str, float]]:
    for value in (k, limit):
        if type(value) is not int or value < 1:
            raise ValueError("RRF k and limit must be positive integers")
    contributions = defaultdict(list)
    for ranking in rank_lists:
        seen = set()
        for chunk_id, _ in ranking:
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            contributions[chunk_id].append(1.0 / (k + len(seen)))
    scores = [(chunk_id, math.fsum(values)) for chunk_id, values in contributions.items()]
    return sorted(scores, key=lambda item: (-item[1], item[0]))[:limit]
