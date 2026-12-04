import pytest

from src.experiments.paper_figures import (
    PCA_TRUNCATION,
    SeedResult,
    Summary,
    combine_architecture_sweeps,
    matched_ranks,
)
from src.experiments.summarize import Case


def test_shared_architecture_counts_once_and_must_agree():
    shared = Case("flipflop", 2, 64, 1, 0)
    deeper = shared._replace(depth=2)
    baseline = SeedResult(1.0, True, 8)
    width: Summary = {shared: {PCA_TRUNCATION: baseline}}
    depth: Summary = {shared: {PCA_TRUNCATION: baseline}, deeper: {PCA_TRUNCATION: baseline}}
    assert combine_architecture_sweeps(width, depth) == {shared: baseline, deeper: baseline}

    depth[shared][PCA_TRUNCATION] = SeedResult(1.0, True, 16)
    with pytest.raises(ValueError, match="sweeps disagree"):
        combine_architecture_sweeps(width, depth)


def test_rank_pairs_match_full_case_require_both_qualified_and_count_overlaps():
    first = Case("flipflop", 2, 64, 1, 0)
    second = first._replace(seed=1)
    underfit = first._replace(depth=2)
    independent = first._replace(k=4)
    other_task = first._replace(task="inner_product")
    discrete_rank = SeedResult(1.0, True, 0)
    euler_rank = SeedResult(1.0, True, 8)
    discrete = dict.fromkeys([first, second, underfit, independent, other_task], discrete_rank)
    euler = dict.fromkeys([first, second, independent._replace(width=96), other_task], euler_rank)
    euler[underfit] = SeedResult(0.5, False, None)
    assert matched_ranks(discrete, euler, "flipflop") == {(0, 8): 2}
