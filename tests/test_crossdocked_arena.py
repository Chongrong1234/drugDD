"""Tests for the CrossDocked2020 arena wiring and the shared comparison path.

No GPU or docking is involved: these tests pin the receptor registration contract and the
statistic-aligned comparison that every dataset shares.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lamdiff.data.registry import get_spec
from lamdiff.evaluation.baselines import load_store
from lamdiff.evaluation.benchmarks.arena_crossdocked import (
    ReceptorRegistrationError,
    register_crossdocked_receptors,
)
from lamdiff.evaluation.benchmarks.crossdocked import CrossDockedEntry
from lamdiff.evaluation.benchmarks.task import (
    METRIC_FIELDS,
    PROFILE_METRICS,
    compare_with_baselines,
    summarise_task_results,
)
from lamdiff.data.registry import MetricProfile
from lamdiff.evaluation.protocol import PoolScores

REPO_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "baselines" / "lamgen.yaml"


def _entry(tmp_path: Path, target_id: str = "t1", pdb_id: str = "1ABC") -> CrossDockedEntry:
    pdb = tmp_path / f"{target_id}.pdb"
    pdb.write_text("ATOM\nEND\n", encoding="utf-8")
    return CrossDockedEntry(
        target_id=target_id,
        sequence="MSKGEELFT",
        pdb_path=str(pdb),
        ligand_path=str(tmp_path / "lig.sdf"),
        center=(0.0, 0.0, 0.0),
        pdb_id=pdb_id,
    )


# --------------------------------------------------------------------------------------
# receptor registration
# --------------------------------------------------------------------------------------
def test_register_materialises_receptor_by_pdb_id(tmp_path):
    entry = _entry(tmp_path)
    receptor_dir = tmp_path / "receptors"
    mapping = register_crossdocked_receptors([entry], receptor_dir)
    assert mapping == {"t1": "1ABC"}
    assert (receptor_dir / "1ABC.pdb").exists()


def test_register_is_idempotent(tmp_path):
    entry = _entry(tmp_path)
    receptor_dir = tmp_path / "receptors"
    register_crossdocked_receptors([entry], receptor_dir)
    mapping = register_crossdocked_receptors([entry], receptor_dir)
    assert mapping == {"t1": "1ABC"}


def test_register_injects_resolvable_target_mapping(tmp_path):
    """The docking engine resolves targets through OFFICIAL_RECEPTOR_PDB_MAP."""
    from lamdiff.evaluation.receptors import OFFICIAL_RECEPTOR_PDB_MAP, resolve_pdb_id_for_target

    entry = _entry(tmp_path, target_id="zz_unique_target", pdb_id="9ZZZ")
    register_crossdocked_receptors([entry], tmp_path / "receptors")
    assert resolve_pdb_id_for_target("zz_unique_target") == "9ZZZ"
    assert OFFICIAL_RECEPTOR_PDB_MAP["zz_unique_target"] == "9ZZZ"


def test_register_raises_when_receptor_file_missing(tmp_path):
    entry = CrossDockedEntry(
        target_id="t",
        sequence="MSK",
        pdb_path=str(tmp_path / "missing.pdb"),
        ligand_path=str(tmp_path / "l.sdf"),
        center=(0.0, 0.0, 0.0),
        pdb_id="1ABC",
    )
    with pytest.raises(ReceptorRegistrationError, match="receptor not found"):
        register_crossdocked_receptors([entry], tmp_path / "receptors")


def test_register_raises_without_pdb_id(tmp_path):
    entry = CrossDockedEntry(
        target_id="t",
        sequence="MSK",
        pdb_path=str(tmp_path / "x.pdb"),
        ligand_path=str(tmp_path / "l.sdf"),
        center=(0.0, 0.0, 0.0),
        pdb_id="",
    )
    with pytest.raises(ReceptorRegistrationError, match="no PDB id"):
        register_crossdocked_receptors([entry], tmp_path / "receptors")


# --------------------------------------------------------------------------------------
# metric profiles
# --------------------------------------------------------------------------------------
def test_every_profile_metric_has_a_field_mapping():
    for profile, metrics in PROFILE_METRICS.items():
        for metric in metrics:
            assert metric in METRIC_FIELDS, f"{profile} references unmapped metric {metric}"


def test_sbdd_profile_reports_vina_dock_not_vina_score():
    assert "vina_dock" in PROFILE_METRICS[MetricProfile.SBDD_K1]
    assert "vina_score" not in PROFILE_METRICS[MetricProfile.SBDD_K1]


# --------------------------------------------------------------------------------------
# statistic-aligned comparison, end to end through the real baseline store
# --------------------------------------------------------------------------------------
def _pool() -> PoolScores:
    t1 = np.array([-4.0, -6.0, -8.0, -9.5])
    t2 = np.array([-3.0, -5.0, -7.0, -9.0])
    return PoolScores(
        per_target={"A": t1, "B": t2},
        joint=np.maximum(t1, t2),
        n_docked=4,
        n_generated=4,
    )


def test_compare_with_baselines_aligns_mtd2025_ts1_records():
    store = load_store([REPO_CONFIG])
    rows = compare_with_baselines(
        _pool(), spec=get_spec("mtd2025_ts1"), store=store, targets=("A", "B")
    )
    assert rows, "expected at least one comparable row"
    by_metric = {}
    for row in rows:
        by_metric.setdefault(row["metric"], []).append(row)

    # top-50 mean must recompute our pool with top_k_mean, not reuse the pool mean
    top50 = [r for r in by_metric.get("top50_mean_vina", []) if r["method"] == "LaMGen"]
    assert top50
    assert top50[0]["statistic"] == "top-50 mean"
    assert top50[0]["ours"] is not None
    assert top50[0]["provenance"] == "reported"
    assert top50[0]["paper"]


def test_compare_with_baselines_never_emits_incomparable_rows_for_known_metrics():
    store = load_store([REPO_CONFIG])
    rows = compare_with_baselines(
        _pool(), spec=get_spec("mtd2025_ts2"), store=store, targets=("A", "B")
    )
    assert all(r["comparable"] for r in rows), [
        r for r in rows if not r["comparable"]
    ]


def test_compare_with_baselines_without_store_is_empty():
    assert compare_with_baselines(_pool(), spec=get_spec("mtd2025_ts1"), store=None) == []


def test_summarise_task_results_aggregates_over_tasks_not_molecules():
    results = [
        {"metrics": {"max_vina_mean": -7.0, "qed_mean": 0.5}},
        {"metrics": {"max_vina_mean": -9.0, "qed_mean": 0.7}},
        {"metrics": {"max_vina_mean": -8.0, "qed_mean": 0.6}},
    ]
    summary = summarise_task_results(results)
    assert summary["num_tasks"] == 3
    mv = summary["max_vina_mean"]
    assert mv["mean"] == pytest.approx(-8.0)
    assert mv["n_units"] == 3  # unit = task, not molecule
    lo, hi = mv["ci95"]
    assert lo <= mv["mean"] <= hi


def test_summarise_task_results_handles_empty():
    assert summarise_task_results([]) == {"num_tasks": 0}


def test_compare_handles_a_pool_where_docking_failed_entirely():
    """All-NaN pools happen on real runs; they must degrade, not crash the arena."""
    nan_pool = PoolScores(
        per_target={"A": np.array([np.nan, np.nan]), "B": np.array([np.nan, np.nan])},
        joint=np.array([np.nan, np.nan]),
        n_docked=2,
        n_generated=2,
    )
    store = load_store([REPO_CONFIG])
    rows = compare_with_baselines(
        nan_pool, spec=get_spec("mtd2025_ts1"), store=store, targets=("A", "B")
    )
    assert rows
    assert all(r["ours"] is None for r in rows)
    assert all(r["comparable"] is False for r in rows)
    assert all(r.get("reason") for r in rows)


def test_mean_of_available_ignores_missing_and_none():
    from lamdiff.evaluation.benchmarks.official_arenas import _beats, _mean_of_available

    assert _mean_of_available(None, None) is None
    assert _mean_of_available(None, -8.0) == -8.0
    assert _mean_of_available(float("nan"), -9.0) == -9.0
    assert _mean_of_available(-7.0, -9.0) == pytest.approx(-8.0)
    assert _beats(None, -8.0, -9.0) is False
    assert _beats(-9.0, None, None) is False
    assert _beats(-9.0, -8.0, -10.0) is True
    assert _beats(-7.0, -8.0, -10.0) is False


def test_summarise_aligned_ts2_keeps_pair_as_the_unit():
    from lamdiff.evaluation.benchmarks.official_arenas import _summarise_aligned_ts2

    per_pair = []
    for i, (ours, theirs) in enumerate([(-6.0, -8.0), (-7.0, -8.0), (-9.0, -8.0)]):
        per_pair.append(
            {
                "pair_label": f"P{i}",
                "aligned_vs_lamgen_single_mol": [
                    {"ours": ours - 0.1, "theirs": theirs - 0.1},
                    {"ours": ours + 0.1, "theirs": theirs + 0.1},
                ],
            }
        )
    summary = _summarise_aligned_ts2(per_pair)
    assert summary["statistic"] == "top1_best"
    assert summary["unit_of_analysis"] == "target pair"
    assert summary["n_pairs"] == 3 and summary["n_pairs_with_values"] == 3
    # deltas are +2, +1, -1 -> mean 2/3; only one pair beats the baseline
    assert summary["delta_mean_vs_lamgen"] == pytest.approx(2.0 / 3.0, abs=1e-3)
    assert summary["pairs_won"] == 1
    assert len(summary["ours_ci95_over_pairs"]) == 2


def test_summarise_aligned_ts2_tolerates_pairs_with_no_scores():
    from lamdiff.evaluation.benchmarks.official_arenas import _summarise_aligned_ts2

    summary = _summarise_aligned_ts2(
        [
            {"pair_label": "A", "aligned_vs_lamgen_single_mol": [{"ours": None, "theirs": -8.0}]},
            {"pair_label": "B", "aligned_vs_lamgen_single_mol": [{"ours": -7.0, "theirs": -8.0}]},
        ]
    )
    assert summary["n_pairs_with_values"] == 1
    assert summary["per_pair"][0]["ours_top1_mean"] is None
    assert summary["delta_mean_vs_lamgen"] == pytest.approx(1.0, abs=1e-3)
