"""Exp 1: General Dual-Target Generation & Unseen Target Generalization Benchmark."""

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


def run_exp1_general_benchmark(
    num_mols: int = 24,
    num_steps: int = 20,
    output_dir: str | Path = "./outputs/eval/exp1_general",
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

    splits = {
        "dualdiff_test": ("PI3K", "mTOR"),
        "mtd2025_seqid_lt_04": ("DRD2", "BACE1"),
        "mtd2025_seqid_gt_08": ("EGFR", "HER2"),
    }
    # PolyTamGen / FuseDiff were removed: no verifiable publication backs them, so they
    # cannot be listed as baselines (see docs/DATASETS_AND_PROTOCOL.md, "refused").
    baselines = [
        "LaMGen",
        "DualDiff",
        "CompDiff",
        "TamGen_GenThenPool",
    ]

    desired_raw_props = torch.tensor(
        [[0.72, 2.5, 390.0, 72.0, 2.9]], device=device
    ).expand(num_mols, -1)
    norm_props = normalize_properties(desired_raw_props)

    all_split_results: Dict[str, Any] = {}
    for split_name, target_pair in splits.items():
        split_dir = out_dir / split_name
        pos_emb, pos_mask, pos_active = build_target_conditioning_tensors(
            target_pair,
            batch_size=num_mols,
            device=device,
            esmc_dim=256,
            max_protein_len=64,
        )
        sampled = sampler.sample(
            pos_protein_emb=pos_emb,
            pos_residue_mask=pos_mask,
            pos_active_mask=pos_active,
            target_props=norm_props,
            pos_guidance_scale=2.0,
            num_steps=num_steps,
            seq_len=40,
            use_target_cache=True,
            reconstruct_3d=True,
            seed=seed,
        )
        lamdiff_primary = [m[0] for m in sampled.mols_3d if len(m) > 0]
        lamdiff_sdf = save_molecules_to_sdf(
            lamdiff_primary, split_dir / "sdf" / "LaMDiff.sdf"
        )

        method_files: Dict[str, tuple[Path, float]] = {
            "LaMDiff": (lamdiff_sdf, sampled.sec_per_mol)
        }
        for b_idx, b_name in enumerate(baselines):
            resolved = resolve_optional_baseline(
                b_name,
                num_mols=num_mols,
                out_dir=split_dir,
                external_baseline_files=external_baseline_files,
                seed=seed + 100 * (b_idx + 1),
            )
            if resolved is None:
                continue
            method_files[b_name] = resolved

        all_split_results[split_name] = {
            "targets": list(target_pair),
            "methods": evaluate_from_standardized_files(
                method_files=method_files,
                pos_targets=target_pair,
                train_smiles=train_smiles,
            ),
        }

    summary = {
        "experiment": "exp1_general",
        "num_mols_per_split": num_mols,
        "splits": all_split_results,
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
    (out_dir / "exp1_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
