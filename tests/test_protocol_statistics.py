"""Regression tests for statistic-aligned comparison.

The headline regression: a *pool mean* must never be compared against a baseline that
reports a *single molecule*.  ``compare`` recomputes the baseline's statistic on our pool,
so the two numbers always answer the same question.
"""

from __future__ import annotations

import numpy as np
import pytest

from lamdiff.evaluation.protocol import (
    InsufficientPoolError,
    PoolScores,
    Statistic,
    StatisticMismatchError,
    apply_statistic,
    bootstrap_ci,
    compare,
    describe_pool,
    holm_bonferroni,
    select_subset,
)


# --------------------------------------------------------------------------------------
# apply_statistic
# --------------------------------------------------------------------------------------
def test_apply_statistic_mean_and_median():
    pool = [-4.0, -6.0, -8.0]
    assert apply_statistic(pool, Statistic.MEAN_ALL) == pytest.approx(-6.0)
    assert apply_statistic(pool, Statistic.MEDIAN_ALL) == pytest.approx(-6.0)


def test_apply_statistic_top1_is_most_negative_for_docking():
    assert apply_statistic([-4.0, -9.5, -6.0], Statistic.TOP1_BEST) == pytest.approx(-9.5)


def test_apply_statistic_top1_is_most_positive_when_higher_is_better():
    assert apply_statistic(
        [0.3, 0.9, 0.5], Statistic.TOP1_BEST, lower_is_better=False
    ) == pytest.approx(0.9)


def test_apply_statistic_top_k_mean_uses_best_k():
    pool = [-4.0, -10.0, -6.0, -8.0]
    # best 2 of the pool = [-10.0, -8.0]
    assert apply_statistic(pool, Statistic.TOP_K_MEAN, 2) == pytest.approx(-9.0)


def test_apply_statistic_top_k_mean_clamps_when_k_exceeds_pool():
    assert apply_statistic([-5.0, -7.0], Statistic.TOP_K_MEAN, 50) == pytest.approx(-6.0)


def test_apply_statistic_top_pct_mean():
    pool = [float(-i) for i in range(1, 11)]  # -10 is the best docking score
    # 10% of 10 molecules = the single best molecule -> -10.0
    assert apply_statistic(pool, Statistic.TOP_PCT_MEAN, 10.0) == pytest.approx(-10.0)
    # 30% -> mean of [-10, -9, -8]
    assert apply_statistic(pool, Statistic.TOP_PCT_MEAN, 30.0) == pytest.approx(-9.0)


def test_apply_statistic_drops_non_finite_values():
    assert apply_statistic([-4.0, float("nan"), -6.0], Statistic.MEAN_ALL) == pytest.approx(-5.0)


def test_apply_statistic_empty_pool_raises():
    with pytest.raises(InsufficientPoolError):
        apply_statistic([], Statistic.MEAN_ALL)


def test_apply_statistic_rejects_bad_top_k():
    with pytest.raises(InsufficientPoolError):
        apply_statistic([-1.0, -2.0], Statistic.TOP_K_MEAN, 0)


# --------------------------------------------------------------------------------------
# PoolScores
# --------------------------------------------------------------------------------------
def _pool() -> PoolScores:
    # 8 molecules, 2 targets; molecule 3 is the best on target A, molecule 5 on target B.
    t1 = np.array([-4.0, -5.0, -6.0, -9.0, -4.5, -5.5, -6.5, -7.0])
    t2 = np.array([-3.0, -4.0, -5.0, -6.0, -4.0, -9.0, -6.0, -7.0])
    joint = np.maximum(t1, t2)
    return PoolScores(per_target={"A": t1, "B": t2}, joint=joint, n_docked=8, n_generated=8)


def test_pool_scores_statistic_per_target_and_joint():
    pool = _pool()
    assert pool.statistic_value(Statistic.TOP1_BEST, target="A") == pytest.approx(-9.0)
    assert pool.statistic_value(Statistic.TOP1_BEST, target="B") == pytest.approx(-9.0)
    assert pool.statistic_value(Statistic.MEAN_ALL) == pytest.approx(float(np.maximum(
        np.array([-4.0, -5.0, -6.0, -9.0, -4.5, -5.5, -6.5, -7.0]),
        np.array([-3.0, -4.0, -5.0, -6.0, -4.0, -9.0, -6.0, -7.0]),
    ).mean()))


def test_pool_scores_unknown_target_raises():
    with pytest.raises(KeyError):
        _pool().statistic_value(Statistic.MEAN_ALL, target="missing")


def test_from_metric_dict_builds_joint_as_worst_target():
    metrics = {"per_mol_target_vina": [[-9.0, -4.0], [-5.0, -7.0]]}
    pool = PoolScores.from_metric_dict(metrics, targets=["A", "B"], n_generated=2)
    assert pool.joint.tolist() == [-4.0, -5.0]
    assert pool.n_docked == 2
    assert pool.has_pool()


# --------------------------------------------------------------------------------------
# THE regression: pool mean must not be compared to a single molecule
# --------------------------------------------------------------------------------------
def test_compare_aligns_statistic_instead_of_comparing_pool_mean_to_single_molecule():
    pool = _pool()
    ours_mean = pool.statistic_value(Statistic.MEAN_ALL)
    ours_best = pool.statistic_value(Statistic.TOP1_BEST)
    assert ours_mean > ours_best  # the pool mean is always worse than the best molecule

    # Baseline reports ONE best molecule per pair.  A naive implementation would compare
    # our pool mean against it and conclude a multi-kcal/mol deficit.
    naive_delta = ours_mean - ours_best
    assert naive_delta > 1.0  # a >1 kcal/mol artefact from the mismatch alone

    row = compare(
        pool,
        method="LaMGen",
        metric="max_vina",
        baseline_value=ours_best,
        baseline_statistic=Statistic.TOP1_BEST,
    )
    assert row.comparable is True
    assert row.ours == pytest.approx(ours_best)  # aligned: our top-1, not our pool mean
    assert row.ours != pytest.approx(ours_mean)
    assert row.better == "tie"


def test_compare_uses_pool_mean_when_baseline_reports_pool_mean():
    pool = _pool()
    row = compare(
        pool,
        method="LaMGen",
        metric="max_vina",
        baseline_value=-8.69,
        baseline_statistic=Statistic.MEAN_ALL,
    )
    assert row.comparable is True
    assert row.ours == pytest.approx(pool.statistic_value(Statistic.MEAN_ALL))
    # our pool mean is worse (less negative) than the baseline pool mean
    assert row.better == "baseline"


def test_compare_marks_unknown_statistic_as_incomparable():
    row = compare(
        _pool(),
        method="X",
        metric="max_vina",
        baseline_value=-9.0,
        baseline_statistic=None,
    )
    assert row.comparable is False
    assert row.ours is None
    assert "apples-to-oranges" in row.reason


def test_compare_unknown_statistic_raises_in_strict_mode():
    with pytest.raises(StatisticMismatchError):
        compare(
            _pool(),
            method="X",
            metric="max_vina",
            baseline_value=-9.0,
            baseline_statistic=None,
            strict=True,
        )


def test_compare_reports_when_baseline_value_missing():
    row = compare(
        _pool(),
        method="X",
        metric="max_vina",
        baseline_value=None,
        baseline_statistic=Statistic.MEAN_ALL,
    )
    assert row.comparable is False
    assert row.ours is not None


# --------------------------------------------------------------------------------------
# selection protocol + statistics helpers
# --------------------------------------------------------------------------------------
def test_select_subset_records_protocol_label_and_shrinks_pool():
    pool = _pool()
    sub = select_subset(pool, [0, 1, 2], label="first_3_of_8")
    assert sub.selected_subset == "first_3_of_8"
    assert sub.n_docked == 3
    assert sub.n_generated == 8
    # joint worst-target scores for molecules 0..2 are [-3.0, -4.0, -5.0]
    assert sub.statistic_value(Statistic.MEAN_ALL) == pytest.approx(-4.0)


def test_describe_pool_exposes_protocol_fields():
    info = describe_pool(_pool())
    assert info["n_docked"] == 8
    assert info["targets"] == ["A", "B"]
    assert info["has_joint"] is True


def test_holm_bonferroni_is_monotone_and_bounded():
    adjusted = holm_bonferroni([0.001, 0.02, 0.03])
    assert all(0.0 <= p <= 1.0 for p in adjusted)
    assert adjusted[0] == pytest.approx(0.003)
    assert adjusted == sorted(adjusted)


def test_holm_bonferroni_handles_empty():
    assert holm_bonferroni([]) == []


def test_bootstrap_ci_brackets_the_mean():
    values = [-8.0, -8.5, -7.5, -9.0, -8.2, -7.8]
    lo, hi = bootstrap_ci(values, n_boot=2000, seed=1)
    mean = float(np.mean(values))
    assert lo <= mean <= hi
    assert hi - lo < 3.0


def test_bootstrap_ci_degenerate_inputs():
    assert bootstrap_ci([-5.0]) == (-5.0, -5.0)
    lo, hi = bootstrap_ci([])[0], bootstrap_ci([])[1]
    assert np.isnan(lo) and np.isnan(hi)
