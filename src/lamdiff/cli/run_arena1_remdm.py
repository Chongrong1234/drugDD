"""Standalone CLI runner for Official Arena 1 (Test Set 1, 20 OOD Pairs) with ReMDM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch

from lamdiff.data.conformer_torsion import embed_3d_template
from lamdiff.evaluation.benchmarks.official_arenas import run_arena1_test_set1
from lamdiff.evaluation.docking import ParallelDockingEvaluator
from lamdiff.models.bi_tricouple_dit import BiTriCoupleDiT
from lamdiff.representations.tokenizer_valence import TopologyTokenizer
from lamdiff.sampling.composable_cfg_sampler import ComposableCFGSampler
from lamdiff.utils.checkpoint import load_model_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Official Arena 1 (20 OOD Pairs, 100 mols/pair) with ReMDM."
    )
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--stage2-bundle", type=Path, required=True)
    parser.add_argument("--tok-cache", type=Path, required=True)
    parser.add_argument("--receptor-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--hidden-dim", type=int, default=384)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=72)
    parser.add_argument("--mols-per-pair", type=int, default=100)
    parser.add_argument("--num-steps", type=int, default=40)
    parser.add_argument("--sample-temp", type=float, default=0.85)
    parser.add_argument("--unmask-strategy", choices=["random", "confidence"], default="random")
    parser.add_argument("--remask-ratio", type=float, default=0.0)
    parser.add_argument("--vina-exhaustiveness", type=int, default=32)
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = TopologyTokenizer()
    for tok_str in json.loads(args.vocab.read_text(encoding="utf-8")):
        tokenizer.register_token(tok_str)

    s2_bundle = torch.load(args.stage2_bundle, map_location="cpu", weights_only=False)
    esmc_embeddings = s2_bundle["esmc_embeddings"]
    esmc_dim = int(s2_bundle["esmc_dim"])
    max_torsions = int(s2_bundle.get("max_torsions", 16))
    molecules: Dict[str, Any] = s2_bundle["molecules"]

    tok_bundle = torch.load(args.tok_cache, map_location="cpu", weights_only=False)
    geom_empirical_lengths: List[int] = tok_bundle["geom_empirical_lengths"]
    full_train_smiles_list = sorted(set(molecules.keys()) | set(tok_bundle["token_ids_map"].keys()))
    full_train_canonical_set = set(full_train_smiles_list)

    ref_3d_sample = [
        embed_3d_template(smi, seed=10 + i)
        for i, smi in enumerate(list(molecules.keys())[:48])
    ]

    model = BiTriCoupleDiT(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        esmc_dim=esmc_dim,
        max_torsions=max_torsions,
    ).to(device)
    load_model_checkpoint(model, args.ckpt, device=device, prefer_ema=True)
    model.eval()

    docker = ParallelDockingEvaluator(
        receptor_pdbqt_dir=args.receptor_dir,
        exhaustiveness=args.vina_exhaustiveness,
        use_real_vina_python=True,
        strict_real_docking=True,
        cpu_threads=args.cpu_threads,
        vina_seed=args.seed,
    )
    sampler = ComposableCFGSampler(model=model, tokenizer=tokenizer)

    res = run_arena1_test_set1(
        sampler=sampler,
        esmc_embeddings=esmc_embeddings,
        geom_empirical_lengths=geom_empirical_lengths,
        full_train_smiles_list=full_train_smiles_list,
        full_train_canonical_set=full_train_canonical_set,
        ref_3d_sample=ref_3d_sample,
        real_vina_docker=docker,
        max_seq_len=args.max_seq_len,
        mols_per_pair=args.mols_per_pair,
        sample_temp=args.sample_temp,
        device=device,
        num_steps=args.num_steps,
        unmask_strategy=args.unmask_strategy,
        remask_ratio=args.remask_ratio,
        seed=args.seed,
    )
    res["decoding_config"] = {
        "ckpt": str(args.ckpt),
        "num_steps": args.num_steps,
        "sample_temp": args.sample_temp,
        "unmask_strategy": args.unmask_strategy,
        "remask_ratio": args.remask_ratio,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "LaMDiff_SeqOnly_Aggregate": res["LaMDiff_SeqOnly_Aggregate"],
                "LaMDiff_Guided_Aggregate": res["LaMDiff_Guided_Aggregate"],
                "wins_vs_dualdiff_out_of_20": res["wins_vs_dualdiff_out_of_20"],
                "wins_vs_lamgen_out_of_20": res["wins_vs_lamgen_out_of_20"],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
