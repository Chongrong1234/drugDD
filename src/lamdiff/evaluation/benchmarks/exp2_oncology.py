"""Exp 2: Real Oncology Dual- and Triple-Target Drug Design Benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch

from lamdiff.data.mock_fixtures import GOLD_STANDARD_ONCOLOGY_ACTIVES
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


def run_exp2_oncology_benchmark(
    num_mols: int = 24,
    num_steps: int = 20,
    output_dir: str | Path = "./outputs/eval/exp2_oncology",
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

    systems = {
        "EGFR_HER2": ["EGFR", "HER2"],
        "PI3K_mTOR": ["PI3K", "mTOR"],
        "LSD1_HDAC6": ["LSD1", "HDAC6"],
        "EGFR_HER2_VEGFR2": ["EGFR", "HER2", "VEGFR2"],
    }
    baselines = [
        "LaMGen_ZeroShot",
        "LaMGen_FewShot",
        "AIxFuse",
        "REINVENT_2_0",
        "CombiMOTS",
        "MT_ConBiFormer_GPT",
    ]

    desired_raw_props = torch.tensor(
        [[0.74, 2.4, 410.0, 76.0, 3.0]], device=device
    ).expand(num_mols, -1)
    norm_props = normalize_properties(desired_raw_props)

    system_results: Dict[str, Any] = {}
    for sys_key, targets in systems.items():
        sys_dir = out_dir / sys_key
        pos_emb, pos_mask, pos_active = build_target_conditioning_tensors(
            targets,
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
            pos_guidance_scale=2.2,
            num_steps=num_steps,
            seq_len=42,
            use_target_cache=True,
            reconstruct_3d=True,
            seed=seed,
        )
        lamdiff_primary = [m[0] for m in sampled.mols_3d if len(m) > 0]
        lamdiff_sdf = save_molecules_to_sdf(
            lamdiff_primary, sys_dir / "sdf" / "LaMDiff.sdf"
        )

        method_files: Dict[str, tuple[Path, float]] = {
            "LaMDiff": (lamdiff_sdf, sampled.sec_per_mol)
        }
        for b_idx, b_name in enumerate(baselines):
            resolved = resolve_optional_baseline(
                b_name,
                num_mols=num_mols,
                out_dir=sys_dir,
                external_baseline_files=external_baseline_files,
                seed=seed + 200 + 37 * b_idx,
            )
            if resolved is None:
                continue
            method_files[b_name] = resolved

        ref_actives = GOLD_STANDARD_ONCOLOGY_ACTIVES[sys_key]
        system_results[sys_key] = {
            "targets": targets,
            "excluded_reference_actives": len(ref_actives),
            "methods": evaluate_from_standardized_files(
                method_files=method_files,
                pos_targets=targets,
                train_smiles=train_smiles,
                reference_active_smiles=ref_actives,
            ),
        }

    summary = {
        "experiment": "exp2_oncology",
        "total_excluded_gold_actives": sum(
            len(v) for v in GOLD_STANDARD_ONCOLOGY_ACTIVES.values()
        ),
        "systems": system_results,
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
    (out_dir / "exp2_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
