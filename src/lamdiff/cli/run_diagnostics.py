"""Diagnostic CLI & utilities for LaMDiff (`lamdiff-diagnose`):
1. Stratified masked-token CE(alpha) curve across alpha_topo buckets (P0-b).
2. Same-seed paired Target-Swap control (correct / swapped / null) with paired
   bootstrap 95% CI, Pearson correlation, and strict Real-Vina / failed-dock guards (P0-c').
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from lamdiff.diffusion.async_scheduler import TopologyFirstScheduler
from lamdiff.diffusion.mdlm_discrete import AbsorbingMDLM
from lamdiff.diffusion.torus_flow_matching import RiemannianTorusFlowMatching
from lamdiff.evaluation.docking import ParallelDockingEvaluator
from lamdiff.models.bi_tricouple_dit import BiTriCoupleDiT
from lamdiff.representations.tokenizer_valence import TopologyTokenizer
from lamdiff.sampling.composable_cfg_sampler import ComposableCFGSampler
from lamdiff.utils.checkpoint import load_model_checkpoint


def _opt_round(val: float, ndigits: int = 4) -> Optional[float]:
    return round(float(val), ndigits) if math.isfinite(val) else None


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    num_resamples: int = 4000,
    seed: int = 42,
) -> Dict[str, Optional[float] | int]:
    """Compute paired mean difference (a - b), bootstrap 95% CI, and Pearson correlation."""
    valid = np.isfinite(a) & np.isfinite(b)
    av = np.asarray(a[valid], dtype=np.float64)
    bv = np.asarray(b[valid], dtype=np.float64)
    n = len(av)
    if n < 2:
        return {
            "n_paired": int(n),
            "mean_a": _opt_round(float(np.mean(av))) if n == 1 else None,
            "mean_b": _opt_round(float(np.mean(bv))) if n == 1 else None,
            "mean_diff_a_minus_b": _opt_round(float(av[0] - bv[0])) if n == 1 else None,
            "ci95_low": None,
            "ci95_high": None,
            "pearson_r": None,
            "p_a_better_than_b": None,
        }

    diff = av - bv
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(num_resamples, n))
    boot_means = diff[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    std_a, std_b = float(np.std(av)), float(np.std(bv))
    r = float(np.corrcoef(av, bv)[0, 1]) if (std_a > 1e-12 and std_b > 1e-12) else float("nan")
    return {
        "n_paired": int(n),
        "mean_a": _opt_round(float(np.mean(av))),
        "mean_b": _opt_round(float(np.mean(bv))),
        "mean_diff_a_minus_b": _opt_round(float(np.mean(diff))),
        "ci95_low": _opt_round(float(ci_low)),
        "ci95_high": _opt_round(float(ci_high)),
        "pearson_r": _opt_round(r),
        "p_a_better_than_b": _opt_round(float(np.mean(boot_means < 0.0))),
    }


@torch.no_grad()
def compute_stratified_ce(
    model: BiTriCoupleDiT,
    tokenizer: TopologyTokenizer,
    dataloader: Any,
    device: torch.device,
    bucket_edges: Sequence[float] = (0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.01),
    max_batches: int = 100,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Compute unweighted masked-token CE stratified by ``alpha_topo`` buckets."""
    was_training = model.training
    model.eval()
    scheduler = TopologyFirstScheduler()
    mdlm = AbsorbingMDLM(tokenizer)
    torus_fm = RiemannianTorusFlowMatching()
    gen = torch.Generator(device=device).manual_seed(seed)

    n_buckets = len(bucket_edges) - 1
    ce_sums = [0.0] * n_buckets
    tok_counts = [0] * n_buckets
    sample_counts = [0] * n_buckets

    for b_idx, batch in enumerate(dataloader):
        if b_idx >= max_batches:
            break
        z_0 = batch["token_ids"].to(device)
        tau_0 = batch["torsions"].to(device)
        props = batch["props"].to(device)
        prot_emb = batch["protein_emb"].to(device)
        prot_mask = batch["protein_residue_mask"].to(device)
        tgt_active = batch["target_active_mask"].to(device)

        bsz = z_0.shape[0]
        t = torch.rand(bsz, generator=gen, device=device).clamp(0.02, 0.98)
        sched = scheduler.evaluate(t)
        z_t, _ = mdlm.q_sample(z_0, sched.alpha_topo, generator=gen)
        tau_t, _, _ = torus_fm.sample_noisy_interpolant(tau_0, sched.alpha_geom, generator=gen)

        logits_topo, _ = model(
            z_topo=z_t,
            tau_t=tau_t,
            t=t,
            alpha_topo=sched.alpha_topo,
            alpha_geom=sched.alpha_geom,
            protein_emb=prot_emb,
            protein_residue_mask=prot_mask,
            target_active_mask=tgt_active,
            props=props,
        )
        eff_lens = tokenizer.extract_effective_lengths(z_0)
        valid_logits = mdlm.masker.apply_logit_mask(logits_topo.float(), seq_lengths=eff_lens)
        per_tok_ce = F.cross_entropy(valid_logits.transpose(1, 2), z_0, reduction="none")
        is_masked = z_t == mdlm.mask_id

        alpha_cpu = sched.alpha_topo.detach().cpu().tolist()
        for i in range(bsz):
            a_val = float(alpha_cpu[i])
            m_i = is_masked[i]
            n_m = int(m_i.sum().item())
            if n_m == 0:
                continue
            ce_i = float(per_tok_ce[i][m_i].sum().item())
            for k in range(n_buckets):
                if bucket_edges[k] <= a_val < bucket_edges[k + 1]:
                    ce_sums[k] += ce_i
                    tok_counts[k] += n_m
                    sample_counts[k] += 1
                    break

    if was_training:
        model.train()

    total_toks = max(sum(tok_counts), 1)
    rows: List[Dict[str, Any]] = []
    for k in range(n_buckets):
        mean_ce = ce_sums[k] / tok_counts[k] if tok_counts[k] > 0 else float("nan")
        rows.append(
            {
                "alpha_range": f"[{bucket_edges[k]:.2f}, {min(1.0, bucket_edges[k + 1]):.2f})",
                "num_samples": sample_counts[k],
                "num_masked_tokens": tok_counts[k],
                "masked_token_share": round(tok_counts[k] / total_toks, 4),
                "mean_ce": _opt_round(mean_ce),
                "perplexity": _opt_round(math.exp(mean_ce), 3) if math.isfinite(mean_ce) else None,
            }
        )
    return rows


def _pack_pair_embeddings(
    t_ids: Sequence[str],
    esmc_embeddings: Dict[str, Tensor],
    batch_size: int,
    device: torch.device,
) -> Tuple[Tensor, Tensor, Tensor]:
    embs = [esmc_embeddings[t] for t in t_ids]
    max_lp = max(e.shape[0] for e in embs)
    dim = embs[0].shape[-1]
    k = len(embs)
    p_emb = torch.zeros((batch_size, k, max_lp, dim), dtype=torch.float32, device=device)
    p_mask = torch.zeros((batch_size, k, max_lp), dtype=torch.bool, device=device)
    for idx, e in enumerate(embs):
        p_emb[:, idx, : e.shape[0]] = e.to(device=device, dtype=torch.float32)
        p_mask[:, idx, : e.shape[0]] = True
    active = torch.ones((batch_size, k), dtype=torch.bool, device=device)
    return p_emb, p_mask, active


@torch.no_grad()
def run_paired_target_swap(
    sampler: ComposableCFGSampler,
    eval_target_names: Sequence[str],
    correct_target_ids: Sequence[str],
    swapped_target_ids: Sequence[str],
    esmc_embeddings: Dict[str, Tensor],
    docking_evaluator: ParallelDockingEvaluator,
    num_mols: int = 64,
    batch_size: int = 32,
    num_steps: int = 20,
    seq_len: int = 48,
    pos_guidance_scale: float = 2.0,
    unmask_strategy: str = "random",
    remask_ratio: float = 0.0,
    remask_t_range: Tuple[float, float] = (0.2, 0.6),
    empirical_lengths: Optional[Sequence[int]] = None,
    seed: int = 42,
    device: Optional[torch.device] = None,
    out_json: Optional[Path] = None,
    require_real_vina: bool = True,
    max_failed_dock_rate: float = 0.05,
) -> Dict[str, Any]:
    """Run true same-seed paired Target-Swap control: Correct vs Swapped vs Null conditioning.

    By default ``require_real_vina=True`` refuses to run against the 2D surrogate scorer so
    rule-based SMARTS differences can never produce a false-positive conditioning verdict.
    """
    if require_real_vina and getattr(docking_evaluator, "_real_vina_engine", None) is None:
        raise RuntimeError(
            "run_paired_target_swap requires a real 3D AutoDock Vina engine "
            "(docking_evaluator._real_vina_engine is None). Refusing to run on 2D surrogate "
            "scorer to prevent false-positive conditioning conclusions. Pass "
            "require_real_vina=False ONLY in synthetic unit tests."
        )

    dev = device or next(sampler.model.parameters()).device
    arms_mols: Dict[str, List[Any]] = {"correct": [], "swapped": [], "null": []}
    eff_steps_log: Dict[str, List[int]] = {"correct": [], "swapped": [], "null": []}

    n_done = 0
    chunk_idx = 0
    while n_done < num_mols:
        cur_b = min(batch_size, num_mols - n_done)
        chunk_seed = seed + chunk_idx * 1009

        p_cor, m_cor, a_cor = _pack_pair_embeddings(correct_target_ids, esmc_embeddings, cur_b, dev)
        p_swp, m_swp, a_swp = _pack_pair_embeddings(swapped_target_ids, esmc_embeddings, cur_b, dev)

        out_cor = sampler.sample(
            pos_protein_emb=p_cor,
            pos_residue_mask=m_cor,
            pos_active_mask=a_cor,
            pos_guidance_scale=pos_guidance_scale,
            num_steps=num_steps,
            seq_len=seq_len,
            empirical_length_prior=empirical_lengths,
            seq_only_fair_mode=True,
            unmask_strategy=unmask_strategy,  # type: ignore[arg-type]
            remask_ratio=remask_ratio,
            remask_t_range=remask_t_range,
            seed=chunk_seed,
        )
        out_swp = sampler.sample(
            pos_protein_emb=p_swp,
            pos_residue_mask=m_swp,
            pos_active_mask=a_swp,
            pos_guidance_scale=pos_guidance_scale,
            num_steps=num_steps,
            seq_len=seq_len,
            empirical_length_prior=empirical_lengths,
            seq_only_fair_mode=True,
            unmask_strategy=unmask_strategy,  # type: ignore[arg-type]
            remask_ratio=remask_ratio,
            remask_t_range=remask_t_range,
            seed=chunk_seed,
        )
        out_nul = sampler.sample(
            pos_protein_emb=p_cor,
            pos_residue_mask=m_cor,
            pos_active_mask=torch.zeros_like(a_cor),
            pos_guidance_scale=1.0,
            num_steps=num_steps,
            seq_len=seq_len,
            empirical_length_prior=empirical_lengths,
            seq_only_fair_mode=True,
            unmask_strategy=unmask_strategy,  # type: ignore[arg-type]
            remask_ratio=remask_ratio,
            remask_t_range=remask_t_range,
            seed=chunk_seed,
        )
        arms_mols["correct"].extend(out_cor.mols_3d)
        arms_mols["swapped"].extend(out_swp.mols_3d)
        arms_mols["null"].extend(out_nul.mols_3d)
        eff_steps_log["correct"].append(out_cor.effective_unmask_steps)
        eff_steps_log["swapped"].append(out_swp.effective_unmask_steps)
        eff_steps_log["null"].append(out_nul.effective_unmask_steps)
        n_done += cur_b
        chunk_idx += 1

    arm_max_vina: Dict[str, np.ndarray] = {}
    arm_failed_rate: Dict[str, float] = {}
    for arm_name, mols in arms_mols.items():
        mat = docking_evaluator.dock_batch_multi_target(mols, eval_target_names)
        finite = np.isfinite(mat)
        fail_r = float(np.mean(~finite))
        arm_failed_rate[arm_name] = round(fail_r, 4)
        if require_real_vina and fail_r > max_failed_dock_rate:
            raise RuntimeError(
                f"Target-Swap arm {arm_name!r} exceeded max_failed_dock_rate "
                f"({fail_r:.3f} > {max_failed_dock_rate:.3f}); refusing to emit diagnostic verdict."
            )
        all_ok = np.all(finite, axis=1)
        arm_max_vina[arm_name] = np.where(
            all_ok, np.nanmax(np.where(finite, mat, np.nan), axis=1), np.nan
        )

    result: Dict[str, Any] = {
        "eval_targets": list(eval_target_names),
        "correct_target_ids": list(correct_target_ids),
        "swapped_target_ids": list(swapped_target_ids),
        "num_mols": int(num_mols),
        "num_steps": int(num_steps),
        "unmask_strategy": unmask_strategy,
        "remask_ratio": float(remask_ratio),
        "remask_t_range": [float(remask_t_range[0]), float(remask_t_range[1])],
        "effective_unmask_steps_mean": {
            k: round(float(np.mean(v)), 2) for k, v in eff_steps_log.items()
        },
        "failed_dock_rate": arm_failed_rate,
        "correct_vs_swapped": paired_bootstrap_ci(
            arm_max_vina["correct"], arm_max_vina["swapped"], seed=seed
        ),
        "correct_vs_null": paired_bootstrap_ci(
            arm_max_vina["correct"], arm_max_vina["null"], seed=seed + 1
        ),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lamdiff-diagnose",
        description="Run LaMDiff paired Target-Swap (P0-c') or stratified CE(alpha) (P0-b) diagnostics.",
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to BiTriCoupleDiT .pt checkpoint.")
    parser.add_argument("--vocab", type=Path, required=True, help="Path to tokenizer_vocab.json.")
    parser.add_argument(
        "--stage2-bundle",
        type=Path,
        required=True,
        help="Path to prepared Stage-2 bundle .pt containing esmc_embeddings & esmc_dim.",
    )
    parser.add_argument("--receptor-dir", type=Path, required=True, help="Receptor PDBQT cache directory.")
    parser.add_argument("--eval-targets", nargs="+", default=["EGFR", "HER2"])
    parser.add_argument("--correct-ids", nargs="+", default=["P00533_WT", "P04626_WT"])
    parser.add_argument("--swapped-ids", nargs="+", default=["P14416_WT", "P56817_WT"])
    parser.add_argument("--hidden-dim", type=int, default=384)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-mols", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=72)
    parser.add_argument("--unmask-strategy", choices=["random", "confidence"], default="random")
    parser.add_argument("--remask-ratio", type=float, default=0.0)
    parser.add_argument("--vina-exhaustiveness", type=int, default=8)
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, required=True)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = TopologyTokenizer()
    for tok_str in json.loads(args.vocab.read_text(encoding="utf-8")):
        tokenizer.register_token(tok_str)

    bundle = torch.load(args.stage2_bundle, map_location="cpu", weights_only=False)
    esmc_embeddings: Dict[str, Tensor] = bundle["esmc_embeddings"]
    esmc_dim = int(bundle["esmc_dim"])
    max_torsions = int(bundle.get("max_torsions", 16))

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
    )
    sampler = ComposableCFGSampler(model=model, tokenizer=tokenizer)
    res = run_paired_target_swap(
        sampler=sampler,
        eval_target_names=args.eval_targets,
        correct_target_ids=args.correct_ids,
        swapped_target_ids=args.swapped_ids,
        esmc_embeddings=esmc_embeddings,
        docking_evaluator=docker,
        num_mols=args.num_mols,
        batch_size=args.batch_size,
        num_steps=args.num_steps,
        seq_len=args.seq_len,
        unmask_strategy=args.unmask_strategy,
        remask_ratio=args.remask_ratio,
        seed=args.seed,
        device=device,
        out_json=args.out_json,
        require_real_vina=True,
    )
    print(json.dumps(res, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
