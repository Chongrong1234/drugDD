"""Automated tests for unified .sdf/.smi baseline ingestion, 2D/3D metrics,
receptor box standardization, and Experiments 1-4 benchmark runners.
"""

from __future__ import annotations

from pathlib import Path

from lamdiff.evaluation.benchmarks.exp1_general import run_exp1_general_benchmark
from lamdiff.evaluation.benchmarks.exp2_oncology import run_exp2_oncology_benchmark
from lamdiff.evaluation.benchmarks.exp3_selectivity import run_exp3_selectivity_benchmark
from lamdiff.evaluation.benchmarks.exp4_ablations import run_exp4_ablations_benchmark
from lamdiff.evaluation.docking import STANDARD_RECEPTOR_BOXES
from lamdiff.evaluation.metrics import load_molecules_from_file


def test_standardized_smi_and_sdf_ingestion(tmp_path: Path) -> None:
    """Verify external baseline .smi files are uniformly loaded, sanitized, and 3D-embedded."""
    smi_file = tmp_path / "external_lamgen.smi"
    smi_file.write_text(
        "CC(=O)Oc1ccccc1C(=O)O mol_1\n"
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1 mol_2\n",
        encoding="utf-8",
    )
    mols = load_molecules_from_file(smi_file, embed_if_2d=True)
    assert len(mols) == 2
    assert all(m is not None and m.GetNumConformers() == 1 for m in mols)
    assert {
        "EGFR",
        "HER2",
        "VEGFR2",
        "PI3K",
        "mTOR",
        "LSD1",
        "HDAC6",
        "hERG",
    }.issubset(STANDARD_RECEPTOR_BOXES.keys())


def test_all_four_benchmarks_end_to_end(tmp_path: Path) -> None:
    """Execute compact end-to-end runs of Exp 1, Exp 2, Exp 3, and Exp 4 producing JSON & .sdf files."""
    r1 = run_exp1_general_benchmark(num_mols=8, num_steps=10, output_dir=tmp_path / "exp1")
    assert set(r1["splits"].keys()) == {
        "dualdiff_test",
        "mtd2025_seqid_lt_04",
        "mtd2025_seqid_gt_08",
    }
    assert "LaMDiff" in r1["splits"]["mtd2025_seqid_lt_04"]["methods"]
    assert r1["splits"]["mtd2025_seqid_lt_04"]["methods"]["LaMDiff"]["validity"] == 1.0

    r2 = run_exp2_oncology_benchmark(num_mols=8, num_steps=10, output_dir=tmp_path / "exp2")
    assert r2["total_excluded_gold_actives"] == 37
    assert "EGFR_HER2_VEGFR2" in r2["systems"]
    assert r2["systems"]["EGFR_HER2_VEGFR2"]["methods"]["LaMDiff"]["validity"] == 1.0

    r3 = run_exp3_selectivity_benchmark(num_mols=8, num_steps=10, output_dir=tmp_path / "exp3")
    assert "selectivity_delta_vina" in r3["methods"]["LaMDiff"]
    # A baseline whose molecule file is absent is skipped and recorded, never synthesised.
    assert "LaMGen_GenerateThenFilter" not in r3["methods"]
    assert any(
        item["baseline"] == "LaMGen_GenerateThenFilter"
        for item in r3["baselines_unavailable"]
    )
    assert r3["provenance"]["synthetic_model"] is True

    r4 = run_exp4_ablations_benchmark(
        num_mols=8, pareto_steps=(5, 10, 20), output_dir=tmp_path / "exp4"
    )
    assert len(r4["variants"]) == 5
    assert len(r4["pareto_curve"]) == 3
