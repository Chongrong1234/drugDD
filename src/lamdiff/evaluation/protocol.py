"""Statistic-aligned comparison protocol for cross-paper, cross-dataset benchmarking.

Why this module exists
----------------------
Cross-paper comparison is only meaningful when both sides report the **same statistic
of the same quantity**.  Concretely, ``-4.84`` and ``-8.90`` are not comparable if the
first is the mean of a 80-molecule docked pool and the second is the single best molecule
of a target pair.  This exact mismatch previously produced a spurious "4 kcal/mol gap".

Design
------
1.  A model's raw output for a task is a :class:`PoolScores`: the per-molecule docking
    scores for every target (and the derived joint/worst-target scores).
2.  A :class:`Statistic` names *which aggregate* is wanted (pool mean, top-k mean,
    best molecule, ...).
3.  Because we always hold the full pool, we can compute **any** statistic on our side,
    so we can always match whatever a baseline paper reported.
4.  A baseline records its own ``statistic``; :func:`compare` refuses to compare across
    different statistics unless explicitly told to, which is what prevents silent
    apples-to-oranges tables.

This module is dependency-light (numpy only) so it can be unit-tested in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


class Statistic(str, Enum):
    """Supported pool statistics.

    ``MEAN_ALL``       mean over the whole docked pool
    ``MEDIAN_ALL``     median over the whole docked pool
    ``TOP1_BEST``      single best (most negative) value in the pool
    ``TOP_K_MEAN``     mean of the best ``k`` molecules
    ``TOP_PCT_MEAN``   mean of the best ``pct`` percent of the pool
    """

    MEAN_ALL = "mean_all"
    MEDIAN_ALL = "median_all"
    TOP1_BEST = "top1_best"
    TOP_K_MEAN = "top_k_mean"
    TOP_PCT_MEAN = "top_pct_mean"

    def describe(self, param: Optional[float] = None) -> str:
        if self is Statistic.TOP_K_MEAN:
            return f"top-{int(param) if param is not None else '?'} mean"
        if self is Statistic.TOP_PCT_MEAN:
            return f"top-{param:.0f}% mean" if param is not None else "top-k% mean"
        return {
            Statistic.MEAN_ALL: "pool mean",
            Statistic.MEDIAN_ALL: "pool median",
            Statistic.TOP1_BEST: "single best molecule",
        }[self]


class StatisticMismatchError(ValueError):
    """Raised when two numbers would be compared under different statistics."""


class InsufficientPoolError(ValueError):
    """Raised when a statistic cannot be computed from a pool that is too small."""


def apply_statistic(
    values: Sequence[float],
    statistic: Statistic,
    param: Optional[float] = None,
    *,
    lower_is_better: bool = True,
) -> float:
    """Aggregate a pool of scores with ``statistic``.

    Non-finite entries are dropped.  ``lower_is_better`` decides whether "top" means
    the smallest (docking scores) or the largest (e.g. QED) value.
    """
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise InsufficientPoolError("empty pool: no finite values to aggregate")

    if statistic is Statistic.MEAN_ALL:
        return float(arr.mean())
    if statistic is Statistic.MEDIAN_ALL:
        return float(np.median(arr))
    if statistic is Statistic.TOP1_BEST:
        return float(arr.min() if lower_is_better else arr.max())

    ordered = np.sort(arr) if lower_is_better else np.sort(arr)[::-1]
    if statistic is Statistic.TOP_K_MEAN:
        k = 1 if param is None else int(param)
        if k < 1:
            raise InsufficientPoolError(f"top-k requires k >= 1, got {k}")
        take = ordered[: min(k, ordered.size)]
        return float(take.mean())
    if statistic is Statistic.TOP_PCT_MEAN:
        pct = 10.0 if param is None else float(param)
        if not (0.0 < pct <= 100.0):
            raise InsufficientPoolError(f"top-pct requires 0 < pct <= 100, got {pct}")
        k = max(1, int(round(ordered.size * pct / 100.0)))
        return float(ordered[:k].mean())
    raise ValueError(f"unsupported statistic: {statistic}")


@dataclass
class PoolScores:
    """Per-molecule docking scores for one task (one target pair / one protein).

    ``per_target`` maps a target id to the vector of docking scores obtained for that
    target across the evaluated molecule pool.  ``joint`` is the derived per-molecule
    worst-target score ``max_k s_k`` (the "barrel" quantity), when ``K >= 2``.
    """

    per_target: Dict[str, np.ndarray] = field(default_factory=dict)
    joint: Optional[np.ndarray] = None
    n_docked: int = 0
    n_generated: int = 0
    selected_subset: Optional[str] = None

    @classmethod
    def from_metric_dict(
        cls,
        metrics: Mapping[str, object],
        targets: Sequence[str],
        n_generated: int = 0,
        selected_subset: Optional[str] = None,
    ) -> "PoolScores":
        """Build from an ``evaluate_molecular_generation_suite`` result dict."""
        per_target: Dict[str, np.ndarray] = {}
        raw = metrics.get("per_mol_target_vina")
        names = list(targets)
        if isinstance(raw, list) and raw and isinstance(raw[0], list):
            mat = np.asarray(raw, dtype=np.float64)
            for idx, name in enumerate(names):
                if idx < mat.shape[1]:
                    per_target[name] = mat[:, idx]
            joint = np.nanmax(mat[:, : len(names)], axis=1)
        else:
            joint = np.asarray(metrics.get("max_vina_values") or [], dtype=np.float64)

        n_docked = int(joint.size) if joint is not None else 0
        return cls(
            per_target=per_target,
            joint=joint if n_docked else None,
            n_docked=n_docked,
            n_generated=int(n_generated or n_docked),
            selected_subset=selected_subset,
        )

    def has_pool(self) -> bool:
        return self.joint is not None and self.joint.size > 0

    def statistic_value(
        self,
        statistic: Statistic,
        param: Optional[float] = None,
        target: Optional[str] = None,
    ) -> float:
        """Compute ``statistic`` either for one target or for the joint (worst-target) score."""
        if target is None:
            if not self.has_pool():
                raise InsufficientPoolError("no joint pool available")
            return apply_statistic(self.joint.tolist(), statistic, param)
        if target not in self.per_target:
            raise KeyError(f"target {target!r} not present in pool")
        return apply_statistic(self.per_target[target].tolist(), statistic, param)


@dataclass
class ComparisonRow:
    """One like-for-like comparison between our pool statistic and a baseline record."""

    method: str
    metric: str
    statistic_label: str
    ours: Optional[float]
    theirs: Optional[float]
    delta: Optional[float]
    better: Optional[str]
    comparable: bool
    reason: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {
            "method": self.method,
            "metric": self.metric,
            "statistic": self.statistic_label,
            "ours": None if self.ours is None else round(float(self.ours), 4),
            "theirs": None if self.theirs is None else round(float(self.theirs), 4),
            "delta_ours_minus_theirs": (
                None if self.delta is None else round(float(self.delta), 4)
            ),
            "better": self.better,
            "comparable": self.comparable,
            "reason": self.reason,
        }


def compare(
    pool: PoolScores,
    *,
    method: str,
    metric: str,
    baseline_value: Optional[float],
    baseline_statistic: Optional[Statistic],
    baseline_statistic_param: Optional[float] = None,
    target: Optional[str] = None,
    lower_is_better: bool = True,
    strict: bool = False,
) -> ComparisonRow:
    """Compare our pool against a baseline value under a **matched** statistic.

    The baseline's statistic is recomputed on our pool, so the two numbers always answer
    the same question.  If the baseline's statistic is unknown we either raise
    (:obj:`StatisticMismatchError`, ``strict=True``) or return an explicitly
    non-comparable row so it can never be silently rendered as a comparison in a table.
    """
    if baseline_statistic is None:
        reason = (
            "baseline statistic unspecified; refusing to compare a pool aggregate against "
            "an unknown aggregate (would be apples-to-oranges)"
        )
        if strict:
            raise StatisticMismatchError(reason)
        return ComparisonRow(
            method=method,
            metric=metric,
            statistic_label="unmatched",
            ours=None,
            theirs=baseline_value,
            delta=None,
            better=None,
            comparable=False,
            reason=reason,
        )

    label = baseline_statistic.describe(baseline_statistic_param)
    try:
        ours = pool.statistic_value(
            baseline_statistic, baseline_statistic_param, target=target
        )
    except (InsufficientPoolError, KeyError) as exc:
        return ComparisonRow(
            method=method,
            metric=metric,
            statistic_label=label,
            ours=None,
            theirs=baseline_value,
            delta=None,
            better=None,
            comparable=False,
            reason=f"cannot compute statistic on our pool: {exc}",
        )

    if baseline_value is None:
        return ComparisonRow(
            method=method,
            metric=metric,
            statistic_label=label,
            ours=ours,
            theirs=None,
            delta=None,
            better=None,
            comparable=False,
            reason="baseline value not available",
        )

    delta = float(ours - baseline_value)
    if abs(delta) < 1e-9:
        better = "tie"
    elif (delta < 0) == lower_is_better:
        better = "ours"
    else:
        better = "baseline"
    return ComparisonRow(
        method=method,
        metric=metric,
        statistic_label=label,
        ours=ours,
        theirs=float(baseline_value),
        delta=delta,
        better=better,
        comparable=True,
    )


def describe_pool(pool: PoolScores) -> Dict[str, object]:
    """Machine-readable description of a pool, stored next to every table number."""
    return {
        "n_generated": pool.n_generated,
        "n_docked": pool.n_docked,
        "selected_subset": pool.selected_subset,
        "targets": sorted(pool.per_target.keys()),
        "has_joint": pool.has_pool(),
    }


def select_subset(
    pool: PoolScores,
    indices: Sequence[int],
    label: str,
) -> PoolScores:
    """Return a new :class:`PoolScores` restricted to ``indices`` (selection protocol).

    Docking only a subset of a generated pool (e.g. 80 of 1000 molecules) systematically
    inflates top-k metrics; recording the subset label keeps the protocol auditable.
    """
    idx = np.asarray(sorted(set(int(i) for i in indices)), dtype=np.int64)
    return PoolScores(
        per_target={
            k: v[idx] for k, v in pool.per_target.items() if idx.size and idx.max() < v.size
        },
        joint=None if pool.joint is None else pool.joint[idx[idx < pool.joint.size]],
        n_docked=int(idx.size),
        n_generated=pool.n_generated,
        selected_subset=label,
    )


def holm_bonferroni(pvalues: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values (family-wise error control for table-wide tests)."""
    p = np.asarray(list(pvalues), dtype=np.float64)
    n = p.size
    if n == 0:
        return []
    order = np.argsort(p)
    adjusted = np.empty(n, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * p[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return [float(x) for x in adjusted]


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float]:
    """Percentile bootstrap CI over the **experimental unit** (target pairs / proteins).

    Callers should pass per-unit values (e.g. one mean per target pair), never individual
    molecules: molecules nested inside a pair are not independent replicates.
    """
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        val = float(arr[0]) if arr.size == 1 else float("nan")
        return val, val
    rng = np.random.default_rng(seed)
    draws = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
