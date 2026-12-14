"""Unit tests for P-1 bug fixes, strict JSON metric hygiene, DPO mock guard, ReMDM, and paired diagnostics."""

from __future__ import annotations

import json
import math

import pytest
import torch
from torch.utils.data import DataLoader

from lamdiff.cli.run_diagnostics import (
    build_arg_parser,
    compute_stratified_ce,
    run_paired_target_swap,
)
from lamdiff.data.conformer_torsion import embed_3d_template
from lamdiff.data.mock_fixtures import build_mock_mtd2025_dataset
from lamdiff.evaluation.docking import STANDARD_RECEPTOR_BOXES, ParallelDockingEvaluator
from lamdiff.evaluation.metrics import (
    _extract_3d_geometry_distributions,
    evaluate_molecular_generation_suite,
)
from lamdiff.evaluation.receptors import EXPLICIT_VERIFIED_POCKET_CENTERS
from lamdiff.models.bi_tricouple_dit import BiTriCoupleDiT
from lamdiff.representations.tokenizer_valence import TopologyTokenizer
from lamdiff.sampling.composable_cfg_sampler import ComposableCFGSampler
from lamdiff.training.trainer_dpo import build_offline_dpo_pairs


def test_herg_pocket_center_unified() -> None:
    assert STANDARD_RECEPTOR_BOXES["hERG"].center == EXPLICIT_VERIFIED_POCKET_CENTERS["7CN1"]


def test_build_offline_dpo_pairs_requires_explicit_mock_flag() -> None:
    tokenizer = TopologyTokenizer()
    ds, _, _ = build_mock_mtd2025_dataset(
        tokenizer=tokenizer,
        num_samples=6,
        max_seq_len=32,
        max_targets=2,
        max_protein_len=12,
        esmc_dim=32,
    )
    with pytest.raises(RuntimeError, match="allow_synthetic_mock"):
        build_offline_dpo_pairs(ds, num_pairs=4)

    ok_ds = build_offline_dpo_pairs(ds, num_pairs=4, allow_synthetic_mock=True)
    assert len(ok_ds) == 4


def test_metrics_strict_json_hygiene_and_dual_raw_relaxed_3d() -> None:
    mols = [
        [embed_3d_template("CC(=O)Oc1ccccc1C(=O)O", seed=1)],
        [embed_3d_template("CC(C)Cc1ccc(C(C)C(=O)O)cc1", seed=2)],
    ]
    # Verify 8-tuple unpack contract for _extract_3d_geometry_distributions
    assert len(_extract_3d_geometry_distributions([m[0] for m in mols])) == 8

    res = evaluate_molecular_generation_suite(
        mols_3d_per_target=mols,
        pos_targets=["EGFR", "HER2"],
        neg_off_targets=(),
        property_window=None,
        docking_evaluator=ParallelDockingEvaluator(use_real_vina_python=False),
    )
    assert res["selectivity_delta_vina"] is None
    assert res["property_window_hit_rate"] is None
    assert res["failed_dock_rate"] == 0.0
    assert len(res["max_vina_values"]) == len(res["per_mol_target_vina"]) == 2
    assert "posebusters_pass_rate" in res
    assert "relaxed_posebusters_pass_rate" in res
    assert "steric_clash_rate" in res
    assert "relaxed_steric_clash_rate" in res
    # Strict RFC-8259 JSON (no NaN/Infinity tokens)
    json.dumps(res, allow_nan=False)

    # skip_docking=True must report failed_dock_rate=None and aligned empty arrays
    res_skip = evaluate_molecular_generation_suite(
        mols_3d_per_target=mols,
        pos_targets=["EGFR", "HER2"],
        skip_docking=True,
    )
    assert res_skip["failed_dock_rate"] is None
    assert len(res_skip["max_vina_values"]) == len(res_skip["per_mol_target_vina"]) == 0
    json.dumps(res_skip, allow_nan=False)

    # Surrogate pose_dists must be NaN (not constant 2.5)
    _, pdists = ParallelDockingEvaluator(
        use_real_vina_python=False
    ).dock_batch_multi_target_with_pose_distance(mols, ["EGFR", "HER2"])
    assert all(math.isnan(float(x)) for x in pdists.ravel())


def test_remdm_confidence_unmasking_and_paired_diagnostics() -> None:
    tokenizer = TopologyTokenizer()
    ds, _, _ = build_mock_mtd2025_dataset(
        tokenizer=tokenizer,
        num_samples=8,
        max_seq_len=32,
        max_targets=2,
        max_protein_len=12,
        esmc_dim=32,
    )
    model = BiTriCoupleDiT(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        num_inducing_queries=8,
        esmc_dim=32,
        max_torsions=16,
    )
    sampler = ComposableCFGSampler(model=model, tokenizer=tokenizer)

    p_emb = torch.randn(4, 2, 12, 32)
    out = sampler.sample(
        pos_protein_emb=p_emb,
        num_steps=10,
        seq_len=28,
        unmask_strategy="confidence",
        remask_ratio=0.15,
        remask_t_range=(0.2, 0.6),
        seed=123,
    )
    assert out.validity_rate == 1.0
    assert out.effective_unmask_steps >= 1
    assert len(out.mols_3d) == 4

    loader = DataLoader(ds, batch_size=4)
    ce_rows = compute_stratified_ce(
        model=model,
        tokenizer=tokenizer,
        dataloader=loader,
        device=torch.device("cpu"),
        max_batches=2,
    )
    assert len(ce_rows) == 6
    assert abs(sum(r["masked_token_share"] for r in ce_rows) - 1.0) < 1e-2
    json.dumps(ce_rows, allow_nan=False)

    esmc_map = {
        "EGFR": torch.randn(12, 32),
        "HER2": torch.randn(12, 32),
        "DRD2": torch.randn(12, 32),
        "BACE1": torch.randn(12, 32),
    }
    surrogate_docker = ParallelDockingEvaluator(use_real_vina_python=False)

    # Default require_real_vina=True MUST block surrogate docking
    with pytest.raises(RuntimeError, match="real 3D AutoDock Vina"):
        run_paired_target_swap(
            sampler=sampler,
            eval_target_names=["EGFR", "HER2"],
            correct_target_ids=["EGFR", "HER2"],
            swapped_target_ids=["DRD2", "BACE1"],
            esmc_embeddings=esmc_map,
            docking_evaluator=surrogate_docker,
            num_mols=4,
            batch_size=4,
            num_steps=4,
            seq_len=24,
        )

    swap_res = run_paired_target_swap(
        sampler=sampler,
        eval_target_names=["EGFR", "HER2"],
        correct_target_ids=["EGFR", "HER2"],
        swapped_target_ids=["DRD2", "BACE1"],
        esmc_embeddings=esmc_map,
        docking_evaluator=surrogate_docker,
        num_mols=6,
        batch_size=3,
        num_steps=6,
        seq_len=24,
        unmask_strategy="confidence",
        seed=42,
        require_real_vina=False,
    )
    assert swap_res["correct_vs_swapped"]["n_paired"] == 6
    assert swap_res["correct_vs_null"]["n_paired"] == 6
    json.dumps(swap_res, allow_nan=False)

    # Verify CLI parser builds cleanly
    parser = build_arg_parser()
    assert parser.prog == "lamdiff-diagnose"
