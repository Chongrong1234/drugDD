"""CLI entrypoint for single-GPU batch generation latency & TargetContextCache benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch

from lamdiff.data.mock_fixtures import build_mock_mtd2025_dataset
from lamdiff.models.bi_tricouple_dit import BiTriCoupleDiT
from lamdiff.sampling.composable_cfg_sampler import ComposableCFGSampler


def run_speed_benchmark(
    batch_size: int = 32,
    num_steps: int = 20,
    num_targets: int = 2,
    protein_len: int = 160,
    mol_seq_len: int = 48,
    report_path: str | Path = "./logs/speed_benchmark_report.json",
) -> Dict[str, Any]:
    """Benchmark 20-step LaMDiff sampling latency with and without TargetContextCache."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, tokenizer, _ = build_mock_mtd2025_dataset(num_samples=16)

    model = BiTriCoupleDiT(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=256,
        num_layers=6,
        num_heads=8,
        num_inducing_queries=32,
        esmc_dim=960,
        max_torsions=16,
        cond_dropout=0.0,
        dropout=0.0,
    ).to(device)
    model.eval()

    sampler = ComposableCFGSampler(model=model, tokenizer=tokenizer)
    pos_emb = torch.randn(batch_size, num_targets, protein_len, 960, device=device)
    pos_mask = torch.ones(
        batch_size, num_targets, protein_len, dtype=torch.bool, device=device
    )
    pos_active = torch.ones(batch_size, num_targets, dtype=torch.bool, device=device)
    props = torch.zeros(batch_size, 5, device=device)

    _ = sampler.sample(
        pos_protein_emb=pos_emb[:4],
        pos_residue_mask=pos_mask[:4],
        pos_active_mask=pos_active[:4],
        target_props=props[:4],
        num_steps=4,
        seq_len=mol_seq_len,
        use_target_cache=True,
        reconstruct_3d=False,
        seed=1,
    )

    batch_uncached = sampler.sample(
        pos_protein_emb=pos_emb,
        pos_residue_mask=pos_mask,
        pos_active_mask=pos_active,
        target_props=props,
        pos_guidance_scale=2.0,
        num_steps=num_steps,
        seq_len=mol_seq_len,
        use_target_cache=False,
        reconstruct_3d=True,
        seed=42,
    )
    batch_cached = sampler.sample(
        pos_protein_emb=pos_emb,
        pos_residue_mask=pos_mask,
        pos_active_mask=pos_active,
        target_props=props,
        pos_guidance_scale=2.0,
        num_steps=num_steps,
        seq_len=mol_seq_len,
        use_target_cache=True,
        reconstruct_3d=True,
        seed=42,
    )
    nn_uncached = sampler.sample(
        pos_protein_emb=pos_emb,
        pos_residue_mask=pos_mask,
        pos_active_mask=pos_active,
        target_props=props,
        pos_guidance_scale=2.0,
        num_steps=num_steps,
        seq_len=mol_seq_len,
        use_target_cache=False,
        reconstruct_3d=False,
        seed=42,
    )
    nn_cached = sampler.sample(
        pos_protein_emb=pos_emb,
        pos_residue_mask=pos_mask,
        pos_active_mask=pos_active,
        target_props=props,
        pos_guidance_scale=2.0,
        num_steps=num_steps,
        seq_len=mol_seq_len,
        use_target_cache=True,
        reconstruct_3d=False,
        seed=42,
    )

    report: Dict[str, Any] = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "trainable_parameters": model.count_trainable_parameters(),
        "batch_size": batch_size,
        "num_steps": num_steps,
        "num_targets": num_targets,
        "protein_seq_len": protein_len,
        "mol_seq_len": mol_seq_len,
        "end_to_end_with_3d_reconstruct": {
            "uncached_sec_per_mol": round(batch_uncached.sec_per_mol, 5),
            "cached_sec_per_mol": round(batch_cached.sec_per_mol, 5),
            "total_batch_cached_sec": round(batch_cached.elapsed_sec, 4),
            "speedup_ratio": round(
                batch_uncached.sec_per_mol / max(batch_cached.sec_per_mol, 1e-8), 3
            ),
            "validity_rate": batch_cached.validity_rate,
            "passes_subsecond_target": batch_cached.sec_per_mol < 1.0,
        },
        "neural_denoising_only": {
            "uncached_sec_per_mol": round(nn_uncached.sec_per_mol, 6),
            "cached_sec_per_mol": round(nn_cached.sec_per_mol, 6),
            "neural_speedup_ratio": round(
                nn_uncached.sec_per_mol / max(nn_cached.sec_per_mol, 1e-8), 3
            ),
        },
    }

    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run TargetContextCache inference speed benchmark."
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--num-targets", type=int, default=2)
    parser.add_argument(
        "--report-path", type=Path, default=Path("./logs/speed_benchmark_report.json")
    )
    args = parser.parse_args()
    res = run_speed_benchmark(
        batch_size=args.batch_size,
        num_steps=args.num_steps,
        num_targets=args.num_targets,
        report_path=args.report_path,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
