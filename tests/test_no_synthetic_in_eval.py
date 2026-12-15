"""Guard rails: evaluation code must never fabricate baseline molecules or latencies.

These tests exist because the previous implementation synthesised a stand-in baseline pool
(random SMILES + coordinate jitter) and attached hand-typed latency values whenever a real
baseline file was missing.  That silently turns every comparison into fiction, and the
failure is invisible in the resulting table.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import pytest

from lamdiff.evaluation.benchmarks import common
from lamdiff.evaluation.benchmarks.common import (
    BaselineUnavailableError,
    evaluate_from_standardized_files,
    prepare_standardized_baseline_sdf,
)


def test_missing_baseline_file_raises_instead_of_synthesising(tmp_path):
    with pytest.raises(BaselineUnavailableError, match="no molecule file"):
        prepare_standardized_baseline_sdf("DualDiff", num_mols=10, out_dir=tmp_path)
    # nothing may be written
    assert not (tmp_path / "sdf").exists()


def test_error_message_names_the_expected_path_and_remedy(tmp_path):
    with pytest.raises(BaselineUnavailableError) as excinfo:
        prepare_standardized_baseline_sdf("CompDiff", num_mols=5, out_dir=tmp_path)
    message = str(excinfo.value)
    assert "CompDiff.sdf" in message
    assert "external_baseline_files" in message
    assert "synthesising" in message.lower()


def test_existing_external_file_is_returned_unchanged(tmp_path):
    real = tmp_path / "dualdiff_real.sdf"
    real.write_text("", encoding="utf-8")
    path, latency = prepare_standardized_baseline_sdf(
        "DualDiff",
        num_mols=10,
        out_dir=tmp_path,
        external_baseline_files={"DualDiff": real},
    )
    assert path == real
    assert math.isnan(latency), "latency must not be invented"


def test_attributable_latency_is_passed_through(tmp_path):
    real = tmp_path / "b.sdf"
    real.write_text("", encoding="utf-8")
    _, latency = prepare_standardized_baseline_sdf(
        "B",
        num_mols=10,
        out_dir=tmp_path,
        external_baseline_files={"B": real},
        latency_sec_per_mol=0.44,
    )
    assert latency == pytest.approx(0.44)


def test_source_contains_no_synthesis_machinery():
    """Regression fence: no embedder, no mock pool, no hardcoded latency table."""
    source = inspect.getsource(common.prepare_standardized_baseline_sdf)
    for forbidden in ("embed_3d_template", "MOCK_DRUGLIKE_POOL_SMILES", "latency_table", "rng.normal"):
        assert forbidden not in source, f"{forbidden} reappeared in the baseline resolver"


def test_standardized_evaluation_uses_strict_real_docking(monkeypatch):
    captured: dict = {}

    class _FakeEvaluator:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(common, "ParallelDockingEvaluator", _FakeEvaluator)
    monkeypatch.setattr(
        common, "load_molecules_from_file", lambda path, embed_if_2d=True: []
    )
    monkeypatch.setattr(
        common, "evaluate_molecular_generation_suite", lambda **kwargs: {"validity": 1.0}
    )

    evaluate_from_standardized_files(
        {"m": (Path("/tmp/x.sdf"), 0.4)},
        pos_targets=["A", "B"],
        train_smiles=[],
        use_real_vina_python=True,
    )
    assert captured.get("use_real_vina_python") is True
    assert captured.get("strict_real_docking") is True, (
        "strict_real_docking must follow use_real_vina_python, otherwise a broken Vina "
        "installation silently degrades to the surrogate scorer"
    )


def test_standardized_evaluation_default_is_not_strict_when_not_using_real_vina(monkeypatch):
    captured: dict = {}

    class _FakeEvaluator:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(common, "ParallelDockingEvaluator", _FakeEvaluator)
    monkeypatch.setattr(common, "load_molecules_from_file", lambda path, embed_if_2d=True: [])
    monkeypatch.setattr(
        common, "evaluate_molecular_generation_suite", lambda **kwargs: {}
    )
    evaluate_from_standardized_files(
        {"m": (Path("/tmp/x.sdf"), 0.4)}, pos_targets=["A"], train_smiles=[]
    )
    assert captured.get("strict_real_docking") is False


# --------------------------------------------------------------------------------------
# Environment opt-in guards: a per-call flag is not a guard when every caller sets it.
# --------------------------------------------------------------------------------------
def test_synthetic_benchmark_bundle_requires_env_optin(monkeypatch):
    monkeypatch.delenv("LAMDIFF_ALLOW_SYNTHETIC_BENCH", raising=False)
    with pytest.raises(RuntimeError, match="LAMDIFF_ALLOW_SYNTHETIC_BENCH"):
        common.build_trained_lamdiff_bundle()


def test_synthetic_dpo_pairs_require_env_optin(monkeypatch):
    from lamdiff.training.trainer_dpo import build_offline_dpo_pairs

    monkeypatch.delenv("LAMDIFF_ALLOW_SYNTHETIC_DPO", raising=False)

    class _TinyDS:
        def __len__(self):
            return 2

        def __getitem__(self, idx):
            return {}

    with pytest.raises(RuntimeError, match="LAMDIFF_ALLOW_SYNTHETIC_DPO"):
        build_offline_dpo_pairs(_TinyDS(), num_pairs=1, allow_synthetic_mock=True)


def test_conftest_sets_the_ci_optins():
    import os

    assert os.environ.get("LAMDIFF_ALLOW_SYNTHETIC_BENCH") == "1"
    assert os.environ.get("LAMDIFF_ALLOW_SYNTHETIC_DPO") == "1"
