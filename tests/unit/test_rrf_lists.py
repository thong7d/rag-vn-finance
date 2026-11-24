"""Each query and retrieval modality contributes an independent ranked list to RRF."""
import copy
from itertools import permutations
import math

import pytest

from rag_release.ranking import reciprocal_rank_fusion


def assert_ranked_scores(actual, expected):
    assert [chunk_id for chunk_id, _ in actual] == [chunk_id for chunk_id, _ in expected]
    assert [score for _, score in actual] == pytest.approx([score for _, score in expected])


def test_every_query_and_modality_contributes_its_own_ranks():
    query_one_dense = [("dense-q1", 0.95), ("shared", 0.8)]
    query_one_sparse = [("sparse-q1", 25.0), ("shared", 15.0)]
    query_two_dense = [("shared", 0.7), ("dense-q2", 0.6)]
    query_two_sparse = [("sparse-q2", 90.0), ("shared", 20.0)]

    result = reciprocal_rank_fusion(
        [query_one_dense, query_one_sparse, query_two_dense, query_two_sparse], k=60, limit=10,
    )

    assert_ranked_scores(result, [
        ("shared", math.fsum([1 / 62, 1 / 62, 1 / 61, 1 / 62])),
        ("dense-q1", 1 / 61),
        ("sparse-q1", 1 / 61),
        ("sparse-q2", 1 / 61),
        ("dense-q2", 1 / 62),
    ])


def test_rank_restarts_at_one_for_every_list():
    result = reciprocal_rank_fusion([
        [("z-first-list", 100.0)],
        [("a-second-list", -100.0)],
        [("m-third-list", 0.0)],
    ], k=10, limit=10)

    assert_ranked_scores(result, [
        ("a-second-list", 1 / 11),
        ("m-third-list", 1 / 11),
        ("z-first-list", 1 / 11),
    ])


def test_list_permutations_preserve_exact_scores_and_output_order():
    rank_lists = [
        [("shared", 1.0)],
        [("filler-a", 2.0), ("shared", 1.0)],
        [("filler-b", 3.0), ("filler-c", 2.0), ("shared", 1.0)],
        [("filler-d", 4.0), ("filler-e", 3.0), ("filler-f", 2.0), ("shared", 1.0)],
    ]
    expected = reciprocal_rank_fusion(rank_lists, k=60, limit=20)
    assert expected[0][0] == "shared"
    assert expected[0][1] == pytest.approx(math.fsum([1 / 61, 1 / 62, 1 / 63, 1 / 64]))

    for reordered in permutations(rank_lists):
        assert reciprocal_rank_fusion(list(reordered), k=60, limit=20) == expected


def test_duplicates_within_one_list_count_once_and_remaining_ranks_are_compressed():
    result = reciprocal_rank_fusion([[
        ("a", 9.0), ("a", 8.0), ("b", 7.0),
        ("a", 6.0), ("c", 5.0), ("c", 4.0),
    ]], k=10, limit=10)

    assert_ranked_scores(result, [("a", 1 / 11), ("b", 1 / 12), ("c", 1 / 13)])


def test_same_chunk_in_different_lists_receives_every_list_contribution():
    result = reciprocal_rank_fusion([
        [("popular", 0.1), ("other", 0.9)],
        [("popular", 10.0)],
        [("popular", -5.0), ("popular", -6.0)],
    ], k=10, limit=10)

    assert_ranked_scores(result, [("popular", 3 / 11), ("other", 1 / 12)])


def test_original_retrieval_scores_do_not_change_rank_fusion():
    original = [[("a", 0.9), ("b", 0.1)], [("b", 100.0), ("c", 1.0)]]
    changed = [[("a", -1_000_000.0), ("b", 1_000_000.0)],
               [("b", -500.0), ("c", 500.0)]]

    assert reciprocal_rank_fusion(original, k=60, limit=10) == reciprocal_rank_fusion(
        changed, k=60, limit=10,
    )


def test_ties_sort_by_chunk_id_before_applying_the_limit():
    rank_lists = [[("z", 1.0), ("a", 0.0)], [("a", 2.0), ("z", -1.0)]]

    assert_ranked_scores(reciprocal_rank_fusion(rank_lists, k=60, limit=1),
                         [("a", math.fsum([1 / 61, 1 / 62]))])


@pytest.mark.parametrize("rank_lists", [[], [[]], [[], [], []]])
def test_empty_rank_lists_are_nonfatal(rank_lists):
    assert reciprocal_rank_fusion(rank_lists, k=60, limit=5) == []


def test_empty_lists_do_not_change_nonempty_list_contributions():
    result = reciprocal_rank_fusion([[], [("a", 1.0), ("b", 0.0)], []], k=10, limit=5)

    assert_ranked_scores(result, [("a", 1 / 11), ("b", 1 / 12)])


def test_limit_is_applied_to_the_fused_ranking():
    rank_lists = [[("a", 1.0), ("b", 0.0)], [("b", 2.0), ("c", 0.0)]]

    assert_ranked_scores(reciprocal_rank_fusion(rank_lists, k=10, limit=2),
                         [("b", math.fsum([1 / 11, 1 / 12])), ("a", 1 / 11)])


def test_rank_fusion_does_not_mutate_caller_lists():
    rank_lists = [[("b", 1.0), ("a", 0.0), ("b", -1.0)], [("a", 100.0)]]
    original = copy.deepcopy(rank_lists)

    reciprocal_rank_fusion(rank_lists, k=60, limit=5)

    assert rank_lists == original


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True, "60", None])
@pytest.mark.parametrize("field", ["k", "limit"])
def test_rrf_parameters_require_positive_integers(field, invalid):
    parameters = {"k": 60, "limit": 5}
    parameters[field] = invalid

    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[("a", 1.0)]], **parameters)
