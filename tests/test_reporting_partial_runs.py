"""The publication exporter must survive a partial run.

`--datasets` lets a run cover only some arenas.  Before this guard the exporter assumed all
five had run and died with a KeyError on a missing system, leaving a half-written outputs
tree and no explanation of what was missing.
"""

from __future__ import annotations

import json
from pathlib import Path

from lamdiff.evaluation.reporting import export_official_publication_artifacts


def _agg(top50: float = -7.0) -> dict:
    return {
        "top50_mean_vina": top50,
        "max_vina_mean": top50 - 1.0,
        "max_vina_std": 0.5,
        "dual_lt_minus8_rate": 0.25,
        "qed_mean": 0.6,
        "sa_mean": 3.0,
        "posebusters_pass_rate": 0.9,
        "sec_per_mol": 0.44,
    }


def _partial_results() -> dict:
    return {
        "arena1_test_set1": {
            "num_pairs": 20,
            "mols_per_pair": 100,
            "wins_vs_dualdiff_out_of_20": 10,
            "wins_vs_lamgen_out_of_20": 10,
            "LaMDiff_SeqOnly_Aggregate": _agg(),
            "LaMDiff_Guided_Aggregate": _agg(-7.1),
            "Official_Baselines": {},
            "per_pair_comparison": [],
        },
        "training_history": {
            "stage1_geom_drugs": [{"epoch": 1, "loss_mdlm": 2.0, "loss_torus_fm": 1.0}],
            "stage2_official_split": [
                {"epoch": 1, "loss_total": 3.0, "loss_mdlm": 2.0, "loss_torus_fm": 1.0}
            ],
            "stage3_real_vina_dpo": [],
        },
    }


def test_missing_arenas_are_recorded_not_fatal(tmp_path: Path) -> None:
    export_official_publication_artifacts(_partial_results(), tmp_path)

    manifest = json.loads((tmp_path / "tables" / "EXPORT_MANIFEST.json").read_text())
    assert "table1_official_testset1_ood20" in manifest["exported"]
    skipped = {item["artifact"] for item in manifest["skipped"]}
    assert {"table2_official_testset2_10k", "table4_official_oncology"} <= skipped
    # every skipped entry explains itself
    assert all(item["reason"] for item in manifest["skipped"])


def test_only_the_available_table_is_written(tmp_path: Path) -> None:
    export_official_publication_artifacts(_partial_results(), tmp_path)
    written = {p.name for p in (tmp_path / "tables").glob("*.tex")}
    assert "table1_official_testset1_ood20.tex" in written
    assert "table4_official_oncology.tex" not in written


def test_manifest_always_written(tmp_path: Path) -> None:
    export_official_publication_artifacts({}, tmp_path)
    manifest = json.loads((tmp_path / "tables" / "EXPORT_MANIFEST.json").read_text())
    assert manifest["exported"] == []
    assert len(manifest["skipped"]) == 6


def test_skipped_arena_does_not_produce_a_baseline_only_table(tmp_path: Path) -> None:
    """arena3 skipped -> no table3. A baseline-only table looks complete and is not."""
    results = _partial_results()
    results["arena3_jnk3_gsk3b"] = {"status": "skipped", "reason": "dataset not selected"}
    export_official_publication_artifacts(results, tmp_path)

    assert not (tmp_path / "tables" / "table3_official_jnk3_gsk3b.tex").exists()
    manifest = json.loads((tmp_path / "tables" / "EXPORT_MANIFEST.json").read_text())
    skipped = {i["artifact"]: i["reason"] for i in manifest["skipped"]}
    assert "table3_official_jnk3_gsk3b" in skipped
    assert "skipped" in skipped["table3_official_jnk3_gsk3b"]


def test_arena_without_our_method_rows_is_refused(tmp_path: Path) -> None:
    results = _partial_results()
    results["arena3_jnk3_gsk3b"] = {"num_generated": 0}  # ran, but no method rows
    export_official_publication_artifacts(results, tmp_path)
    manifest = json.loads((tmp_path / "tables" / "EXPORT_MANIFEST.json").read_text())
    skipped = {i["artifact"]: i["reason"] for i in manifest["skipped"]}
    assert "no LaMDiff rows" in skipped["table3_official_jnk3_gsk3b"]
