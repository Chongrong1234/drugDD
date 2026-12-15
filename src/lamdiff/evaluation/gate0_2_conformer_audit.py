"""Gate 0.2 & Gate 0.3 Stage-1 Conformer Prior & Usability Audit (ICML 2027).

Evaluates a Stage-1 (GEOM-Drugs) checkpoint unconditionally (zero targets, zero props) against
held-out GEOM-Drugs reference conformers on:
- Gate 0.2 (3D Conformer Prior):
    * bond_length_jsd < 0.03
    * bond_angle_jsd < 0.05
    * torsion_angle_jsd < 0.10
    * posebusters_pass_rate (receptor-free) > 0.95
    * steric_clash_rate < 0.02
- Gate 0.3 (Drug-likeness & Usability):
    * validity == 1.00
    * qed_median >= 0.55
    * sa_median <= 4.00
- Nearest-neighbor Tanimoto novelty distribution (median, p10, Novelty@0.4/0.6/0.8).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import QED

from lamdiff.data.conformer_torsion import embed_3d_template, reconstruct_conformer
from lamdiff.evaluation.metrics import (
    _extract_3d_geometry_distributions,
    _js_divergence,
    compute_posebusters_pass_rate,
    get_morgan_fingerprint,
)
from lamdiff.models.bi_tricouple_dit import BiTriCoupleDiT
from lamdiff.representations.property_conditioner import estimate_sa_score
from lamdiff.representations.tokenizer_valence import TopologyTokenizer
from lamdiff.sampling.composable_cfg_sampler import ComposableCFGSampler
from lamdiff.utils.checkpoint import load_model_checkpoint


def run_gate0_2_audit(
    ckpt_path: Path,
    vocab_path: Path,
    geom_pt_path: Path,
    tok_cache_path: Path,
    num_samples: int = 200,
    num_ref: int = 200,
    hidden_dim: int = 384,
    num_layers: int = 8,
    num_heads: int = 8,
    esmc_dim: int = 1152,
    max_seq_len: int = 72,
    max_torsions: int = 16,
    num_steps: int = 40,
    temperature: float = 0.85,
    unmask_strategy: str = "random",
    remask_ratio: float = 0.0,
    relax_mmff: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = TopologyTokenizer()
    for tok_str in json.loads(vocab_path.read_text(encoding="utf-8")):
        tokenizer.register_token(tok_str)

    tok_bundle = torch.load(tok_cache_path, map_location="cpu", weights_only=False)
    empirical_lengths: List[int] = tok_bundle["geom_empirical_lengths"]
    geom_entries: List[Dict[str, Any]] = torch.load(
        geom_pt_path, map_location="cpu", weights_only=False
    )["entries"]

    # Hold out tail entries as GEOM 3D reference distribution
    ref_entries = geom_entries[-num_ref:]
    ref_mols = [embed_3d_template(e["smiles"], seed=seed + i) for i, e in enumerate(ref_entries)]
    ref_bl, ref_ba, ref_tor, _, _, _, _, _ = _extract_3d_geometry_distributions(
        ref_mols, max_relax_eval=0
    )

    train_ref_fps = []
    step = max(1, len(geom_entries) // 4096)
    for e in geom_entries[::step][:4096]:
        m = Chem.MolFromSmiles(e["smiles"])
        if m is not None:
            train_ref_fps.append(get_morgan_fingerprint(m))

    model = BiTriCoupleDiT(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        esmc_dim=esmc_dim,
        max_torsions=max_torsions,
    ).to(device)
    load_model_checkpoint(model, ckpt_path, device=device, prefer_ema=True)
    model.eval()
    sampler = ComposableCFGSampler(model=model, tokenizer=tokenizer)

    gen_smiles: List[str] = []
    gen_mols_3d: List[Chem.Mol] = []
    batch_sz = 64
    for start in range(0, num_samples, batch_sz):
        cur_b = min(batch_sz, num_samples - start)
        dummy_prot = torch.zeros((cur_b, 1, 4, esmc_dim), device=device, dtype=torch.float32)
        dummy_rmask = torch.ones((cur_b, 1, 4), device=device, dtype=torch.bool)
        dummy_active = torch.zeros((cur_b, 1), device=device, dtype=torch.bool)
        out = sampler.sample(
            pos_protein_emb=dummy_prot,
            pos_residue_mask=dummy_rmask,
            pos_active_mask=dummy_active,
            target_props=None,
            pos_guidance_scale=1.0,
            num_steps=num_steps,
            seq_len=max_seq_len,
            empirical_length_prior=empirical_lengths,
            seq_only_fair_mode=True,
            temperature=temperature,
            use_target_cache=True,
            reconstruct_3d=False,
            unmask_strategy=unmask_strategy,  # type: ignore[arg-type]
            remask_ratio=remask_ratio,
            seed=seed + start,
        )
        tau_np = out.torsions.detach().cpu().numpy()
        for b_i, smi in enumerate(out.smiles):
            if not smi:
                continue
            gen_smiles.append(smi)
            try:
                m3d = reconstruct_conformer(
                    topology_input=smi,
                    torsion_angles=tau_np[b_i, 0],
                    local_internal_coords=None,
                    seed=seed + start + b_i,
                    relax_mmff=relax_mmff,
                )
                gen_mols_3d.append(m3d)
            except Exception:
                pass

    validity = float(len(gen_smiles)) / max(num_samples, 1)
    qeds = [float(QED.qed(m)) for m in gen_mols_3d]
    sas = [float(estimate_sa_score(m)) for m in gen_mols_3d]
    rings = [int(Chem.rdMolDescriptors.CalcNumRings(m)) for m in gen_mols_3d]

    nn_sims = []
    for m in gen_mols_3d:
        fp = get_morgan_fingerprint(m)
        sims = DataStructs.BulkTanimotoSimilarity(fp, train_ref_fps) if train_ref_fps else [0.0]
        nn_sims.append(float(max(sims)))
    nn_arr = np.asarray(nn_sims, dtype=np.float64) if nn_sims else np.array([0.0])

    bl_p, ba_p, tor_p, clash_rate, rmsd, rmsd_lt2, relaxed_mols, rel_clash = (
        _extract_3d_geometry_distributions(gen_mols_3d, max_relax_eval=min(64, len(gen_mols_3d)))
    )
    bl_jsd = float(_js_divergence(bl_p, ref_bl)) if bl_p is not None and ref_bl is not None else float("nan")
    ba_jsd = float(_js_divergence(ba_p, ref_ba)) if ba_p is not None and ref_ba is not None else float("nan")
    tor_jsd = float(_js_divergence(tor_p, ref_tor)) if tor_p is not None and ref_tor is not None else float("nan")
    pb_raw = float(compute_posebusters_pass_rate(gen_mols_3d, max_eval=min(128, len(gen_mols_3d))))
    pb_rel = (
        float(compute_posebusters_pass_rate(relaxed_mols, max_eval=len(relaxed_mols)))
        if relaxed_mols
        else float("nan")
    )

    qed_med = float(np.median(qeds)) if qeds else 0.0
    sa_med = float(np.median(sas)) if sas else 10.0

    g02_pass = bool(
        bl_jsd < 0.03
        and ba_jsd < 0.05
        and tor_jsd < 0.10
        and pb_raw > 0.95
        and clash_rate < 0.02
    )
    g03_pass = bool(validity >= 0.999 and qed_med >= 0.55 and sa_med <= 4.0)

    return {
        "gate": "G0.2_conformer_prior_and_G0.3_usability",
        "config": {
            "ckpt": str(ckpt_path),
            "num_samples": num_samples,
            "num_steps": num_steps,
            "temperature": temperature,
            "unmask_strategy": unmask_strategy,
            "remask_ratio": remask_ratio,
            "relax_mmff": relax_mmff,
            "seed": seed,
        },
        "metrics_g02": {
            "bond_length_jsd": round(bl_jsd, 5),
            "bond_angle_jsd": round(ba_jsd, 5),
            "torsion_angle_jsd": round(tor_jsd, 5),
            "posebusters_pass_rate_raw": round(pb_raw, 4),
            "posebusters_pass_rate_relaxed": round(pb_rel, 4) if np.isfinite(pb_rel) else None,
            "steric_clash_rate_raw": round(clash_rate, 4),
            "steric_clash_rate_relaxed": round(rel_clash, 4) if np.isfinite(rel_clash) else None,
            "mmff_relax_rmsd_mean": round(rmsd, 4) if np.isfinite(rmsd) else None,
            "rmsd_lt_2a_rate": round(rmsd_lt2, 4) if np.isfinite(rmsd_lt2) else None,
        },
        "metrics_g03": {
            "validity": round(validity, 4),
            "qed_median": round(qed_med, 4),
            "qed_mean": round(float(np.mean(qeds)), 4) if qeds else 0.0,
            "sa_median": round(sa_med, 4),
            "sa_mean": round(float(np.mean(sas)), 4) if sas else 10.0,
            "mean_ring_count": round(float(np.mean(rings)), 3) if rings else 0.0,
        },
        "novelty_nn_tanimoto": {
            "median": round(float(np.median(nn_arr)), 4),
            "p10": round(float(np.percentile(nn_arr, 10)), 4),
            "novelty_at_04": round(float(np.mean(nn_arr < 0.4)), 4),
            "novelty_at_06": round(float(np.mean(nn_arr < 0.6)), 4),
            "novelty_at_08": round(float(np.mean(nn_arr < 0.8)), 4),
        },
        "sample_smiles": gen_smiles[:10],
        "gate0_2_pass": g02_pass,
        "gate0_3_pass": g03_pass,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gate 0.2 & 0.3 Stage-1 Conformer Audit.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--geom-pt", type=Path, required=True)
    parser.add_argument("--tok-cache", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--num-steps", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--unmask-strategy", choices=["random", "confidence"], default="random")
    parser.add_argument("--remask-ratio", type=float, default=0.0)
    parser.add_argument("--relax-mmff", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    res = run_gate0_2_audit(
        ckpt_path=args.ckpt,
        vocab_path=args.vocab,
        geom_pt_path=args.geom_pt,
        tok_cache_path=args.tok_cache,
        num_samples=args.num_samples,
        num_steps=args.num_steps,
        temperature=args.temperature,
        unmask_strategy=args.unmask_strategy,
        remask_ratio=args.remask_ratio,
        relax_mmff=args.relax_mmff,
        seed=args.seed,
    )
    payload = json.dumps(res, indent=2, allow_nan=False)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
