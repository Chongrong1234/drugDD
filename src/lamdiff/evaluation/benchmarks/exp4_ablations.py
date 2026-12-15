"""Exp 4: Five-Group Rigorous Architectural & Sampling Ablation Suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch

from lamdiff.diffusion.async_scheduler import TopologyFirstScheduler
from lamdiff.evaluation.benchmarks.common import (
    build_target_conditioning_tensors,
    build_trained_lamdiff_bundle,
    evaluate_from_standardized_files,
    skipped_baselines,
)
from lamdiff.evaluation.metrics import save_molecules_to_sdf
from lamdiff.representations.property_conditioner import normalize_properties
from lamdiff.sampling.composable_cfg_sampler import ComposableCFGSampler


def run_exp4_ablations_benchmark(
    num_mols: int = 24,
    pareto_steps: Sequence[int] = (5, 10, 20, 50),
    output_dir: str | Path = "./outputs/eval/exp4_ablations",
    seed: int = 42,
) -> Dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pos_targets = ["EGFR", "HER2"]
    pos_emb, pos_mask, pos_active = build_target_conditioning_tensors(
        pos_targets,
        batch_size=num_mols,
        device=device,
        esmc_dim=256,
        max_protein_len=64,
    )
    desired_raw_props = torch.tensor(
        [[0.74, 2.4, 395.0, 72.0, 2.9]], device=device
    ).expand(num_mols, -1)
    norm_props = normalize_properties(desired_raw_props)

    full_model, tok, train_smiles = build_trained_lamdiff_bundle(
        seed=seed,
        include_stage3_dpo=True,
        fusion_mode="conflict_gate",
        causal_ar_mode=False,
        work_dir=out_dir / "_ckpt",
    )
    full_model = full_model.to(device)

    no_dpo_model, _, _ = build_trained_lamdiff_bundle(
        seed=seed,
        include_stage3_dpo=False,
        fusion_mode="conflict_gate",
        causal_ar_mode=False,
        work_dir=out_dir / "_ckpt",
    )
    no_dpo_model = no_dpo_model.to(device)

    mean_pool_model, _, _ = build_trained_lamdiff_bundle(
        seed=seed + 1,
        include_stage3_dpo=True,
        fusion_mode="mean",
        causal_ar_mode=False,
        work_dir=out_dir / "_ckpt",
    )
    mean_pool_model = mean_pool_model.to(device)

    causal_ar_model, _, _ = build_trained_lamdiff_bundle(
        seed=seed + 2,
        include_stage3_dpo=False,
        fusion_mode="conflict_gate",
        causal_ar_mode=True,
        work_dir=out_dir / "_ckpt",
    )
    causal_ar_model = causal_ar_model.to(device)

    variant_configs = [
        ("Full_LaMDiff", full_model, TopologyFirstScheduler(sync_mode=False)),
        ("wo_Stage3_MinMax_DPO", no_dpo_model, TopologyFirstScheduler(sync_mode=False)),
        ("Sync_Noise_Schedule", full_model, TopologyFirstScheduler(sync_mode=True)),
        ("Mean_Pooling_Targets", mean_pool_model, TopologyFirstScheduler(sync_mode=False)),
        ("Causal_AR_Backbone", causal_ar_model, TopologyFirstScheduler(sync_mode=False)),
    ]

    variant_files: Dict[str, tuple[Path, float]] = {}
    for v_idx, (v_name, v_model, v_sched) in enumerate(variant_configs):
        sampler = ComposableCFGSampler(model=v_model, tokenizer=tok, scheduler=v_sched)
        batch = sampler.sample(
            pos_protein_emb=pos_emb,
            pos_residue_mask=pos_mask,
            pos_active_mask=pos_active,
            target_props=norm_props,
            pos_guidance_scale=2.0,
            num_steps=20,
            seq_len=40,
            use_target_cache=True,
            reconstruct_3d=True,
            seed=seed + v_idx,
        )
        sdf_p = save_molecules_to_sdf(
            [m[0] for m in batch.mols_3d if len(m) > 0],
            out_dir / "sdf" / f"{v_name}.sdf",
        )
        variant_files[v_name] = (sdf_p, batch.sec_per_mol)

    ablation_metrics = evaluate_from_standardized_files(
        method_files=variant_files,
        pos_targets=pos_targets,
        train_smiles=train_smiles,
    )

    pareto_sampler = ComposableCFGSampler(model=full_model, tokenizer=tok)
    pareto_files: Dict[str, tuple[Path, float]] = {}
    for steps in pareto_steps:
        key = f"steps_{steps}"
        b_step = pareto_sampler.sample(
            pos_protein_emb=pos_emb,
            pos_residue_mask=pos_mask,
            pos_active_mask=pos_active,
            target_props=norm_props,
            pos_guidance_scale=2.0,
            num_steps=int(steps),
            seq_len=40,
            use_target_cache=True,
            reconstruct_3d=True,
            seed=seed + int(steps),
        )
        sdf_s = save_molecules_to_sdf(
            [m[0] for m in b_step.mols_3d if len(m) > 0],
            out_dir / "sdf" / f"{key}.sdf",
        )
        pareto_files[key] = (sdf_s, b_step.sec_per_mol)

    pareto_eval = evaluate_from_standardized_files(
        method_files=pareto_files,
        pos_targets=pos_targets,
        train_smiles=train_smiles,
    )
    pareto_curve: List[Dict[str, Any]] = []
    for steps in pareto_steps:
        m = pareto_eval[f"steps_{steps}"]
        pareto_curve.append(
            {
                "num_steps": int(steps),
                "sec_per_mol": m["sec_per_mol"],
                "max_vina_mean": m["max_vina_mean"],
                "joint_high_affinity_rate": m["joint_high_affinity_rate"],
                "validity": m["validity"],
                "bond_angle_jsd": m["bond_angle_jsd"],
            }
        )

    summary = {
        "experiment": "exp4_ablations",
        "targets": pos_targets,
        "variants": ablation_metrics,
        "pareto_curve": pareto_curve,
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
    (out_dir / "exp4_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
