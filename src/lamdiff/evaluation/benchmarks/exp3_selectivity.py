"""Exp 3: Zero-Shot Off-Target Avoidance & Multi-Task CNS Property Window Control."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch

from lamdiff.evaluation.benchmarks.common import (
    build_target_conditioning_tensors,
    build_trained_lamdiff_bundle,
    evaluate_from_standardized_files,
    resolve_optional_baseline,
    skipped_baselines,
)
from lamdiff.evaluation.metrics import save_molecules_to_sdf
from lamdiff.representations.property_conditioner import normalize_properties
from lamdiff.sampling.composable_cfg_sampler import ComposableCFGSampler

CNS_PROPERTY_WINDOW = {
    "qed_min": 0.55,
    "sa_max": 4.0,
    "mw_range": [250.0, 480.0],
    "tpsa_range": [40.0, 90.0],
    "logp_range": [1.5, 4.2],
}


def run_exp3_selectivity_benchmark(
    num_mols: int = 32,
    num_steps: int = 20,
    output_dir: str | Path = "./outputs/eval/exp3_selectivity",
    external_baseline_files: Optional[Mapping[str, str | Path]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tokenizer, train_smiles = build_trained_lamdiff_bundle(
        seed=seed, include_stage3_dpo=True, work_dir=out_dir / "_ckpt"
    )
    model = model.to(device)
    sampler = ComposableCFGSampler(model=model, tokenizer=tokenizer)

    pos_targets = ["EGFR", "HER2"]
    neg_targets = ["JAK2", "hERG"]

    pos_emb, pos_mask, pos_active = build_target_conditioning_tensors(
        pos_targets,
        batch_size=num_mols,
        device=device,
        esmc_dim=256,
        max_protein_len=64,
    )
    neg_emb, neg_mask, _ = build_target_conditioning_tensors(
        neg_targets,
        batch_size=num_mols,
        device=device,
        esmc_dim=256,
        max_protein_len=64,
    )

    cns_center_raw = torch.tensor(
        [[0.75, 2.4, 360.0, 65.0, 2.8]], device=device
    ).expand(num_mols, -1)
    norm_cns_props = normalize_properties(cns_center_raw)

    sampled_full = sampler.sample(
        pos_protein_emb=pos_emb,
        pos_residue_mask=pos_mask,
        pos_active_mask=pos_active,
        target_props=norm_cns_props,
        neg_protein_emb=neg_emb,
        neg_residue_mask=neg_mask,
        pos_guidance_scale=2.2,
        neg_guidance_scale=1.8,
        num_steps=num_steps,
        seq_len=40,
        use_target_cache=True,
        reconstruct_3d=True,
        seed=seed,
    )
    sdf_full = save_molecules_to_sdf(
        [m[0] for m in sampled_full.mols_3d if len(m) > 0],
        out_dir / "sdf" / "LaMDiff.sdf",
    )

    sampled_no_neg = sampler.sample(
        pos_protein_emb=pos_emb,
        pos_residue_mask=pos_mask,
        pos_active_mask=pos_active,
        target_props=norm_cns_props,
        neg_protein_emb=None,
        pos_guidance_scale=2.2,
        neg_guidance_scale=0.0,
        num_steps=num_steps,
        seq_len=40,
        use_target_cache=True,
        reconstruct_3d=True,
        seed=seed + 1,
    )
    sdf_no_neg = save_molecules_to_sdf(
        [m[0] for m in sampled_no_neg.mols_3d if len(m) > 0],
        out_dir / "sdf" / "LaMDiff_NoNegativeGuidance.sdf",
    )

    method_files: Dict[str, tuple[Path, float]] = {
        "LaMDiff": (sdf_full, sampled_full.sec_per_mol),
        "LaMDiff_NoNegativeGuidance": (sdf_no_neg, sampled_no_neg.sec_per_mol),
    }

    for b_idx, b_name in enumerate(["LaMGen_GenerateThenFilter"]):
        resolved = resolve_optional_baseline(
            b_name,
            num_mols=num_mols,
            out_dir=out_dir,
            external_baseline_files=external_baseline_files,
            seed=seed + 300 + 41 * b_idx,
        )
        if resolved is None:
            continue
        method_files[b_name] = resolved

    methods_metrics = evaluate_from_standardized_files(
        method_files=method_files,
        pos_targets=pos_targets,
        train_smiles=train_smiles,
        neg_off_targets=neg_targets,
        property_window=CNS_PROPERTY_WINDOW,
    )

    summary = {
        "experiment": "exp3_selectivity",
        "pos_targets": pos_targets,
        "neg_off_targets": neg_targets,
        "cns_property_window": CNS_PROPERTY_WINDOW,
        "methods": methods_metrics,
        "baselines_unavailable": skipped_baselines(),
        "provenance": {
            "synthetic_model": True,
            "note": (
                "Trained on synthetic mock targets with a toy architecture; every "
                "number here is plumbing validation, not a benchmark result. "
                "Baselines listed under baselines_unavailable had no molecule file "
                "and were skipped rather than synthesised."
            ),
        },
    }
    (out_dir / "exp3_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
