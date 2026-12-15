"""Modular Five-Arena Official Fair-Comparison Benchmark Runners & Leak-Free Real-Vina DPO Builder."""

from __future__ import annotations

import copy
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem, DataStructs
from torch import Tensor
from torch.utils.data import DataLoader

from lamdiff.data.assets import (
    OFFICIAL_JNK3_GSK3B_BASELINES,
    OFFICIAL_ONCOLOGY_ACTIVES_37,
    OFFICIAL_ONCOLOGY_LAMGEN_TOP500,
    OFFICIAL_TEST_SET_1_SUMMARY,
    OFFICIAL_TEST_SET_1_TABLE,
    OFFICIAL_TEST_SET_2_LAMGEN_SUMMARY,
    OFFICIAL_TEST_SET_2_TABLE,
)
from lamdiff.data.conformer_torsion import decompose_conformer, embed_3d_template
from lamdiff.data.datasets import (
    GPUResidentProteinBank,
    GPUResidentProteinLoader,
    OfficialDynamicStage2Dataset,
    parse_uniprot_and_mutation,
)
from lamdiff.data.prepare_mtd2025 import BENCHMARK_UNIPROT_MAP
from lamdiff.data.splits import get_morgan_fingerprint
from lamdiff.diffusion.async_scheduler import TopologyFirstScheduler
from lamdiff.data.registry import get_spec
from lamdiff.evaluation.baselines import load_store
from lamdiff.evaluation.docking import ParallelDockingEvaluator
from lamdiff.evaluation.protocol import PoolScores, Statistic, bootstrap_ci, compare
from lamdiff.evaluation.metrics import (
    evaluate_jnk3_gsk3b_table1_protocol,
    evaluate_molecular_generation_suite,
    save_molecules_to_sdf,
)
from lamdiff.models.bi_tricouple_dit import BiTriCoupleDiT
from lamdiff.representations.property_conditioner import (
    compute_molecule_properties,
    normalize_properties,
)
from lamdiff.representations.tokenizer_valence import TopologyTokenizer
from lamdiff.sampling.batch_pool_sampler import (
    reconstruct_conformer_worker,
    sample_large_pool_fast,
)
from lamdiff.sampling.composable_cfg_sampler import ComposableCFGSampler
from lamdiff.training.losses import compute_minmax_barrel_reward
from lamdiff.training.trainer_dpo import DPOPairDataset, DPOPreferencePair
from lamdiff.training.trainer_stage1_2 import Stage12Trainer
from lamdiff.utils.checkpoint import load_model_checkpoint
from lamdiff.utils.logging import get_logger

logger = get_logger(__name__)


def _mean_of_available(*values: Optional[float]) -> Optional[float]:
    """Mean over the values that exist; ``None`` when nothing was measured.

    A target pair whose entire molecule pool fails docking (garbage molecules from an
    undertrained model, an unreachable receptor, a Vina error) yields ``None`` per-target
    scores.  Averaging those with ``+`` raises ``TypeError`` and kills the whole arena, so
    every derived aggregate goes through here and reports "not measured" instead.
    """
    present = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return round(float(np.mean(present)), 3) if present else None


def _beats(ours: Optional[float], a: Optional[float], b: Optional[float]) -> bool:
    """True only when our score exists and beats the baseline's available scores."""
    if ours is None:
        return False
    if a is None and b is None:
        return False
    ref = _mean_of_available(a, b)
    return ref is not None and float(ours) <= float(ref)


def build_leakfree_training_real_vina_dpo_dataset(
    model: BiTriCoupleDiT,
    tokenizer: TopologyTokenizer,
    esmc_embeddings: Dict[str, Tensor],
    allowed_train_base_targets: set[str],
    real_vina_docker: ParallelDockingEvaluator,
    empirical_lengths: Sequence[int],
    max_seq_len: int,
    max_torsions: int,
    device: torch.device,
    num_pairs_target: int = 3072,
    candidates_per_group: int = 96,
    min_vina_margin: float = 1.5,
    num_steps: int = 40,
    unmask_strategy: str = "random",
    remask_ratio: float = 0.0,
    eta_qed: float = 1.5,
    eta_sa: float = 0.5,
    seed: int = 42,
) -> DPOPairDataset:
    """Construct zero-leakage preference pairs using ONLY training-set crystal receptors & Real 3D Vina."""
    candidate_train_pairs = [
        ("P24941_WT", "P15056_WT"),
        ("P00519_WT", "P12931_WT"),
        ("P08581_WT", "P31749_WT"),
        ("P09874_WT", "O14965_WT"),
        ("P24941_WT", "O14965_WT"),
        ("P15056_WT", "P00519_WT"),
    ]
    verified_pairs: List[Tuple[str, str]] = []
    for t1, t2 in candidate_train_pairs:
        b1, _ = parse_uniprot_and_mutation(t1)
        b2, _ = parse_uniprot_and_mutation(t2)
        if (
            b1 in allowed_train_base_targets
            and b2 in allowed_train_base_targets
            and t1 in esmc_embeddings
            and t2 in esmc_embeddings
        ):
            verified_pairs.append((t1, t2))

    if not verified_pairs:
        raise RuntimeError(
            "No training-only crystal receptor pairs matched allowed_train_base_targets.\n"
            f"  candidate pairs : {candidate_train_pairs}\n"
            f"  training targets: {len(allowed_train_base_targets)} base target(s) in split\n"
            f"  embeddings      : {len(esmc_embeddings)} target(s) with ESM-C vectors\n"
            "Stage 3 needs at least one of those pairs fully inside the Stage 2 training "
            "split. A very small `--max-official-targets` (or an over-aggressive training "
            "filter) can remove them; raise the cap or pass --stage3-epochs 0 to run "
            "Stages 1-2 only."
        )

    logger.info(
        "Sampling %d on-policy 3D candidates across %d training-only crystal pairs for Real-Vina DPO...",
        candidates_per_group,
        len(verified_pairs),
    )
    sampler = ComposableCFGSampler(model=model, tokenizer=tokenizer)
    raw_pref_pool: List[DPOPreferencePair] = []

    for g_idx, (t1, t2) in enumerate(verified_pairs):
        smis, _, mols_3d, _ = sample_large_pool_fast(
            sampler=sampler,
            target_ids=[t1, t2],
            esmc_embeddings=esmc_embeddings,
            total_mols=candidates_per_group,
            seq_len=max_seq_len,
            empirical_lengths=empirical_lengths,
            device=device,
            seq_only_fair_mode=True,
            pos_guidance_scale=1.5,
            num_steps=num_steps,
            temperature=0.85,
            unmask_strategy=unmask_strategy,
            remask_ratio=remask_ratio,
            reconstruct_all_3d=True,
            seed=seed + 500 * g_idx,
        )
        valid_records: List[Tuple[float, float, float, Tensor, Tensor, Tensor, Tensor]] = []
        valid_mols_for_dock: List[Sequence[Chem.Mol]] = []
        valid_meta: List[Tuple[str, Chem.Mol]] = []

        for s_i, m_k in zip(smis, mols_3d):
            if s_i and len(m_k) >= 2:
                valid_mols_for_dock.append(m_k)
                valid_meta.append((s_i, m_k[0]))

        if len(valid_mols_for_dock) < 4:
            continue

        vina_mat = real_vina_docker.dock_batch_multi_target(valid_mols_for_dock, [t1, t2])
        for row_i, (_, mol0) in enumerate(valid_meta):
            v_row = vina_mat[row_i]
            if not np.all(np.isfinite(v_row)) or np.any(v_row >= -0.05):
                continue
            pdict = compute_molecule_properties(mol0)
            raw_p = torch.tensor(
                [pdict["QED"], pdict["SA"], pdict["MW"], pdict["TPSA"], pdict["LogP"]],
                dtype=torch.float32,
            )
            norm_p = normalize_properties(raw_p)
            worst_vina = float(np.max(v_row))
            decomp = decompose_conformer(
                mol0,
                tokenizer=tokenizer,
                max_seq_len=max_seq_len,
                max_torsions=max_torsions,
            )
            tok_t = torch.tensor(decomp.token_ids, dtype=torch.long)
            tor_t = (
                torch.tensor(decomp.padded_torsions, dtype=torch.float32)
                .unsqueeze(0)
                .repeat(3, 1)
            )
            tmask_t = torch.tensor(decomp.torsion_mask, dtype=torch.bool)
            valid_records.append(
                (-worst_vina, float(pdict["QED"]), float(pdict["SA"]), tok_t, tor_t, tmask_t, norm_p)
            )

        if len(valid_records) < 4:
            continue

        valid_records.sort(key=lambda x: x[0], reverse=True)
        e1 = esmc_embeddings[t1]
        e2 = esmc_embeddings[t2]
        lp = max(e1.shape[0], e2.shape[0])
        p_emb = torch.zeros((3, lp, e1.shape[-1]), dtype=torch.float16)
        p_mask = torch.zeros((3, lp), dtype=torch.bool)
        p_emb[0, : e1.shape[0]] = e1
        p_mask[0, : e1.shape[0]] = True
        p_emb[1, : e2.shape[0]] = e2
        p_mask[1, : e2.shape[0]] = True
        p_mask[2, 0] = True
        t_act = torch.tensor([True, True, False], dtype=torch.bool)

        top_quar = max(2, len(valid_records) // 3)
        raw_winners = valid_records[:top_quar]
        # Hard druggability filter on winners so DPO optimizes pure Vina without SA/QED collapse
        filtered_winners = [r for r in raw_winners if r[1] >= 0.35 and r[2] <= 4.8]
        winners = filtered_winners if len(filtered_winners) >= 2 else raw_winners
        losers = valid_records[-top_quar:]
        eff_margin = min_vina_margin
        group_pairs = 0
        for rw, _, _, wt, wtor, wtm, wp in winners:
            for rl, _, _, lt, ltor, ltm, _ in losers:
                if rw - rl >= eff_margin:
                    raw_pref_pool.append(
                        DPOPreferencePair(
                            win_tokens=wt,
                            win_torsions=wtor,
                            win_torsion_mask=wtm,
                            lose_tokens=lt,
                            lose_torsions=ltor,
                            lose_torsion_mask=ltm,
                            props=wp,
                            protein_emb=p_emb,
                            protein_residue_mask=p_mask,
                            target_active_mask=t_act,
                            reward_win=rw,
                            reward_lose=rl,
                        )
                    )
                    group_pairs += 1
        if group_pairs == 0:
            for rw, _, _, wt, wtor, wtm, wp in winners:
                for rl, _, _, lt, ltor, ltm, _ in losers:
                    if rw - rl >= 1.0:
                        raw_pref_pool.append(
                            DPOPreferencePair(
                                win_tokens=wt,
                                win_torsions=wtor,
                                win_torsion_mask=wtm,
                                lose_tokens=lt,
                                lose_torsions=ltor,
                                lose_torsion_mask=ltm,
                                props=wp,
                                protein_emb=p_emb,
                                protein_residue_mask=p_mask,
                                target_active_mask=t_act,
                                reward_win=rw,
                                reward_lose=rl,
                            )
                        )
                        group_pairs += 1
        logger.info(
            "[DPO %s/%s] n_valid=%d | win_max_vina=%.2f | lose_max_vina=%.2f | pairs=%d",
            t1,
            t2,
            len(valid_records),
            -float(np.mean([r[0] for r in winners])),
            -float(np.mean([r[0] for r in losers])),
            group_pairs,
        )

    if not raw_pref_pool:
        raise RuntimeError(
            f"Stage 3 Real-Vina DPO pool produced 0 pairs with pure Vina margin >= {min_vina_margin}!"
        )

    rng = np.random.default_rng(seed)
    chosen_idxs = rng.choice(
        len(raw_pref_pool),
        size=min(num_pairs_target, len(raw_pref_pool) * 3),
        replace=True,
    )
    final_pairs = [raw_pref_pool[int(i)] for i in chosen_idxs]
    logger.info(
        "Built %d leak-free Real-Vina DPO pairs (from %d distinct high-margin pairs).",
        len(final_pairs),
        len(raw_pref_pool),
    )
    return DPOPairDataset(final_pairs)


def run_arena1_test_set1(
    sampler: ComposableCFGSampler,
    esmc_embeddings: Dict[str, Tensor],
    geom_empirical_lengths: Sequence[int],
    full_train_smiles_list: Sequence[str],
    full_train_canonical_set: set[str],
    ref_3d_sample: Sequence[Chem.Mol],
    real_vina_docker: ParallelDockingEvaluator,
    max_seq_len: int,
    mols_per_pair: int,
    sample_temp: float,
    device: torch.device,
    num_steps: int = 40,
    unmask_strategy: str = "random",
    remask_ratio: float = 0.0,
    remask_t_range: Tuple[float, float] = (0.2, 0.6),
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Arena 1: Official Test Set 1 (20 External OOD Pairs, SeqID < 0.4)."""
    per_pair_comp: List[Dict[str, Any]] = []
    seq_pair_metrics: List[Dict[str, Any]] = []
    cfg_pair_metrics: List[Dict[str, Any]] = []

    for p_idx, (t1, t2, lg_t1, lg_t2, dd_t1, dd_t2, wo3d_t1, wo3d_t2) in enumerate(
        OFFICIAL_TEST_SET_1_TABLE
    ):
        pair_label = f"{t1.replace('_WT', '')}-{t2.replace('_WT', '')}"
        _, _, mols_seq, lat_seq = sample_large_pool_fast(
            sampler=sampler,
            target_ids=[t1, t2],
            esmc_embeddings=esmc_embeddings,
            total_mols=mols_per_pair,
            seq_len=max_seq_len,
            empirical_lengths=geom_empirical_lengths,
            device=device,
            seq_only_fair_mode=True,
            pos_guidance_scale=1.5,
            num_steps=num_steps,
            temperature=sample_temp,
            unmask_strategy=unmask_strategy,
            remask_ratio=remask_ratio,
            remask_t_range=remask_t_range,
            reconstruct_all_3d=True,
            seed=seed + 1000 + p_idx * 17,
        )
        m_seq = evaluate_molecular_generation_suite(
            mols_3d_per_target=mols_seq,
            pos_targets=[t1, t2],
            train_smiles=full_train_smiles_list,
            train_canonical_set=full_train_canonical_set,
            reference_3d_mols=ref_3d_sample,
            sec_per_mol=lat_seq,
            docking_evaluator=real_vina_docker,
        )
        seq_pair_metrics.append(m_seq)

        _, _, mols_cfg, lat_cfg = sample_large_pool_fast(
            sampler=sampler,
            target_ids=[t1, t2],
            esmc_embeddings=esmc_embeddings,
            total_mols=mols_per_pair,
            seq_len=max_seq_len,
            empirical_lengths=geom_empirical_lengths,
            device=device,
            seq_only_fair_mode=False,
            target_props_vec=[0.74, 2.4, 415.0, 75.0, 3.1],
            pos_guidance_scale=1.5,
            num_steps=num_steps,
            temperature=sample_temp,
            unmask_strategy=unmask_strategy,
            remask_ratio=remask_ratio,
            remask_t_range=remask_t_range,
            reconstruct_all_3d=True,
            seed=seed + 2000 + p_idx * 17,
        )
        m_cfg = evaluate_molecular_generation_suite(
            mols_3d_per_target=mols_cfg,
            pos_targets=[t1, t2],
            train_smiles=full_train_smiles_list,
            train_canonical_set=full_train_canonical_set,
            reference_3d_mols=ref_3d_sample,
            sec_per_mol=lat_cfg,
            docking_evaluator=real_vina_docker,
        )
        cfg_pair_metrics.append(m_cfg)

        t50_t1 = m_seq["top50_per_target_vina_mean"][t1]
        t50_t2 = m_seq["top50_per_target_vina_mean"][t2]
        per_pair_comp.append(
            {
                "pair_label": pair_label,
                "target1": t1,
                "target2": t2,
                "lamdiff_seqonly_top50_t1": t50_t1,
                "lamdiff_seqonly_top50_t2": t50_t2,
                "lamdiff_seqonly_top50_mean": _mean_of_available(t50_t1, t50_t2),
                "lamdiff_guided_top50_mean": m_cfg["top50_mean_vina"],
                "lamgen_t1": lg_t1,
                "lamgen_t2": lg_t2,
                "dualdiff_t1": dd_t1,
                "dualdiff_t2": dd_t2,
                "lamgen_wo3d_t1": wo3d_t1,
                "lamgen_wo3d_t2": wo3d_t2,
            }
        )
        logger.info(
            "[TS1 %02d/20 %s] LaMDiff=(%.2f, %.2f) | LaMGen=(%.2f, %.2f) | DualDiff=(%.2f, %.2f)",
            p_idx + 1,
            pair_label,
            t50_t1,
            t50_t2,
            lg_t1,
            lg_t2,
            dd_t1,
            dd_t2,
        )

    def _agg(mlist: List[Dict[str, Any]]) -> Dict[str, Any]:
        keys = [
            "validity",
            "pains_free_rate",
            "posebusters_pass_rate",
            "relaxed_posebusters_pass_rate",
            "uniqueness",
            "novelty",
            "int_div",
            "train_sim",
            "qed_mean",
            "sa_mean",
            "failed_dock_rate",
            "top50_mean_vina",
            "top50_joint_max_vina",
            "mean_vina",
            "max_vina_mean",
            "max_vina_std",
            "dual_lt_minus8_rate",
            "dual_lt_minus9_rate",
            "conformer_rmsd",
            "rmsd_lt_2a_rate",
            "steric_clash_rate",
            "relaxed_steric_clash_rate",
            "torsion_angle_jsd",
            "sec_per_mol",
        ]
        out_agg: Dict[str, Any] = {}
        for k in keys:
            vals = [float(m[k]) for m in mlist if m.get(k) is not None]
            out_agg[k] = round(float(np.mean(vals)), 4) if vals else None
        return out_agg

    wins_vs_dualdiff = sum(
        1
        for p in per_pair_comp
        if _beats(p["lamdiff_seqonly_top50_mean"], p["dualdiff_t1"], p["dualdiff_t2"])
    )
    wins_vs_lamgen = sum(
        1
        for p in per_pair_comp
        if _beats(p["lamdiff_seqonly_top50_mean"], p["lamgen_t1"], p["lamgen_t2"])
    )
    return {
        "num_pairs": 20,
        "mols_per_pair": mols_per_pair,
        "wins_vs_dualdiff_out_of_20": wins_vs_dualdiff,
        "wins_vs_lamgen_out_of_20": wins_vs_lamgen,
        "LaMDiff_SeqOnly_Aggregate": _agg(seq_pair_metrics),
        "LaMDiff_Guided_Aggregate": _agg(cfg_pair_metrics),
        "Official_Baselines": OFFICIAL_TEST_SET_1_SUMMARY,
        "per_pair_comparison": per_pair_comp,
    }


def _summarise_aligned_ts2(per_pair: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Statistic-aligned TS2 summary with the experimental unit kept explicit.

    LaMGen's published TS2 number is ONE molecule per pair, so the only statistic that can
    be recomputed on our pool without changing the question is ``top1_best``.  The unit of
    analysis is the target pair (n=10): per-pair deltas are averaged, and the interval comes
    from a bootstrap over pairs — never over molecules nested inside a pair.
    """
    per_pair_rows: List[Dict[str, Any]] = []
    pair_deltas: List[float] = []
    pair_ours: List[float] = []
    pair_theirs: List[float] = []
    for p in per_pair:
        rows = p.get("aligned_vs_lamgen_single_mol") or []
        ours = [r["ours"] for r in rows if r.get("ours") is not None]
        theirs = [r["theirs"] for r in rows if r.get("theirs") is not None]
        if not ours or not theirs:
            per_pair_rows.append(
                {
                    "pair_label": p.get("pair_label") or f"{p.get('target1')}+{p.get('target2')}",
                    "ours_top1_mean": None,
                    "theirs_single_mol_mean": None,
                    "delta": None,
                }
            )
            continue
        our_mean = float(np.mean(ours))
        their_mean = float(np.mean(theirs))
        delta = our_mean - their_mean
        pair_ours.append(our_mean)
        pair_theirs.append(their_mean)
        pair_deltas.append(delta)
        per_pair_rows.append(
            {
                "pair_label": p.get("pair_label") or f"{p.get('target1')}+{p.get('target2')}",
                "ours_top1_mean": round(our_mean, 3),
                "theirs_single_mol_mean": round(their_mean, 3),
                "delta": round(delta, 3),
            }
        )

    ours_ci = bootstrap_ci(pair_ours, seed=0) if pair_ours else (float("nan"), float("nan"))
    delta_ci = bootstrap_ci(pair_deltas, seed=1) if pair_deltas else (float("nan"), float("nan"))
    return {
        "statistic": "top1_best",
        "note": (
            "Recomputes the baseline's own statistic (single best molecule per target) on "
            "our generated pool, so both sides answer the same question. This is NOT a "
            "comparison against LaMGen's top-50 pool number."
        ),
        "unit_of_analysis": "target pair",
        "n_pairs": len(per_pair),
        "n_pairs_with_values": len(pair_deltas),
        "ours_mean_of_pair_means": round(float(np.mean(pair_ours)), 3) if pair_ours else None,
        "theirs_mean_of_pair_means": (
            round(float(np.mean(pair_theirs)), 3) if pair_theirs else None
        ),
        "delta_mean_vs_lamgen": round(float(np.mean(pair_deltas)), 3) if pair_deltas else None,
        "ours_ci95_over_pairs": [round(float(ours_ci[0]), 3), round(float(ours_ci[1]), 3)],
        "delta_ci95_over_pairs": [round(float(delta_ci[0]), 3), round(float(delta_ci[1]), 3)],
        "pairs_won": sum(1 for d in pair_deltas if d < 0),
        "per_pair": per_pair_rows,
    }


def run_arena2_test_set2(
    sampler: ComposableCFGSampler,
    esmc_embeddings: Dict[str, Tensor],
    geom_empirical_lengths: Sequence[int],
    full_train_smiles_list: Sequence[str],
    full_train_canonical_set: set[str],
    ref_3d_sample: Sequence[Chem.Mol],
    real_vina_docker: ParallelDockingEvaluator,
    max_seq_len: int,
    gen_per_pair: int,
    dock_per_pair: int,
    sample_temp: float,
    device: torch.device,
    num_steps: int = 40,
    unmask_strategy: str = "random",
    remask_ratio: float = 0.0,
    remask_t_range: Tuple[float, float] = (0.2, 0.6),
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Arena 2: Official Test Set 2 (10 Hybrid Holdout Pairs, 1,000 mols/pair)."""
    ts2_per_pair: List[Dict[str, Any]] = []
    for p_idx, row_ref in enumerate(OFFICIAL_TEST_SET_2_TABLE):
        t1, t2 = row_ref["target1"], row_ref["target2"]
        dock_n = min(dock_per_pair, gen_per_pair)
        rec_n = min(gen_per_pair, max(256, dock_n))
        smis_1k, _, mols_3d_1k, lat_1k = sample_large_pool_fast(
            sampler=sampler,
            target_ids=[t1, t2],
            esmc_embeddings=esmc_embeddings,
            total_mols=gen_per_pair,
            seq_len=max_seq_len,
            empirical_lengths=geom_empirical_lengths,
            device=device,
            seq_only_fair_mode=True,
            pos_guidance_scale=1.5,
            num_steps=num_steps,
            temperature=sample_temp,
            unmask_strategy=unmask_strategy,
            remask_ratio=remask_ratio,
            remask_t_range=remask_t_range,
            reconstruct_all_3d=False,
            reconstruct_3d_indices=list(range(rec_n)),
            seed=seed + 3000 + p_idx * 31,
        )
        m_2d3d = evaluate_molecular_generation_suite(
            mols_3d_per_target=[
                mols_3d_1k[i]
                if mols_3d_1k[i]
                else (Chem.MolFromSmiles(smis_1k[i]) if smis_1k[i] else None)
                for i in range(len(smis_1k))
            ],
            pos_targets=[t1, t2],
            train_smiles=full_train_smiles_list,
            train_canonical_set=full_train_canonical_set,
            reference_3d_mols=ref_3d_sample,
            sec_per_mol=lat_1k,
            skip_docking=True,
        )
        m_dock = evaluate_molecular_generation_suite(
            mols_3d_per_target=mols_3d_1k[:dock_n],
            pos_targets=[t1, t2],
            train_smiles=full_train_smiles_list,
            train_canonical_set=full_train_canonical_set,
            reference_3d_mols=ref_3d_sample,
            sec_per_mol=lat_1k,
            docking_evaluator=real_vina_docker,
        )
        merged_p = {
            "target1": t1,
            "target2": t2,
            "num_generated": gen_per_pair,
            "validity": m_2d3d["validity"],
            "uniqueness": m_2d3d["uniqueness"],
            "novelty": m_2d3d["novelty"],
            "int_div": m_2d3d["int_div"],
            "train_sim": m_2d3d["train_sim"],
            "posebusters_pass_rate": m_dock["posebusters_pass_rate"],
            "qed_mean": m_2d3d["qed_mean"],
            "sa_mean": m_2d3d["sa_mean"],
            "sa_lt_4_rate": m_2d3d["sa_lt_4_rate"],
            "logp_mean": m_2d3d["logp_mean"],
            "tpsa_mean": m_2d3d["tpsa_mean"],
            "mw_mean": m_2d3d["mw_mean"],
            "vina_t1_mean": m_dock["per_target_vina_mean"][t1],
            "vina_t2_mean": m_dock["per_target_vina_mean"][t2],
            "max_vina_mean": m_dock["max_vina_mean"],
            "dual_lt_minus8_rate": m_dock["dual_lt_minus8_rate"],
            "dual_lt_minus9_rate": m_dock["dual_lt_minus9_rate"],
            "lamgen_ref_single_mol_vina1": row_ref["vina1"],
            "lamgen_ref_single_mol_vina2": row_ref["vina2"],
            "sec_per_mol": lat_1k,
        }
        # Statistic-aligned comparison.  The source table reports, per pair, ONE molecule;
        # our vina_t1_mean is a mean over a docked pool.  Comparing them directly is the
        # mismatch that produced a spurious multi-kcal/mol "gap", so the baseline statistic
        # is recomputed on our own pool before anything is claimed.
        pair_pool = PoolScores.from_metric_dict(
            m_dock, targets=[t1, t2], n_generated=gen_per_pair
        )
        if pair_pool.n_docked < dock_n:
            logger.warning(
                "[TS2 %02d] pool truncated to %d docked rows (< %d requested); "
                "top-k statistics are conservative",
                p_idx + 1,
                pair_pool.n_docked,
                dock_n,
            )
        aligned = []
        for tgt, ref_key in ((t1, "vina1"), (t2, "vina2")):
            row = compare(
                pair_pool,
                method="LaMGen",
                metric=f"vina@{tgt}",
                baseline_value=row_ref[ref_key],
                baseline_statistic=Statistic.TOP1_BEST,
                target=tgt,
            )
            aligned.append(row.as_dict())
        merged_p["aligned_vs_lamgen_single_mol"] = aligned
        ts2_per_pair.append(merged_p)
        logger.info(
            "[TS2 %02d/10 %s+%s] ours top1=(%.2f, %.2f) vs LaMGen single mol=(%.2f, %.2f) "
            "[statistic=top1_best]",
            p_idx + 1,
            t1,
            t2,
            aligned[0]["ours"] if aligned[0]["ours"] is not None else float("nan"),
            aligned[1]["ours"] if aligned[1]["ours"] is not None else float("nan"),
            row_ref["vina1"],
            row_ref["vina2"],
        )
        logger.info(
            "[TS2 %02d/10] ours POOL mean=(%.2f, %.2f) [statistic=pool_mean] "
            "-> compare only against a LaMGen pool mean",
            p_idx + 1,
            float("nan") if merged_p["vina_t1_mean"] is None else merged_p["vina_t1_mean"],
            float("nan") if merged_p["vina_t2_mean"] is None else merged_p["vina_t2_mean"],
        )

    agg_keys = [
        "validity",
        "uniqueness",
        "novelty",
        "int_div",
        "train_sim",
        "posebusters_pass_rate",
        "qed_mean",
        "sa_mean",
        "sa_lt_4_rate",
        "logp_mean",
        "tpsa_mean",
        "mw_mean",
        "vina_t1_mean",
        "vina_t2_mean",
        "max_vina_mean",
        "dual_lt_minus8_rate",
        "dual_lt_minus9_rate",
        "sec_per_mol",
    ]
    return {
        "total_generated_molecules": 10 * gen_per_pair,
        "LaMDiff_SeqOnly_10k_Aggregate": {
            k: _mean_of_available(*[p.get(k) for p in ts2_per_pair]) for k in agg_keys
        },
        "Official_LaMGen_10k": OFFICIAL_TEST_SET_2_LAMGEN_SUMMARY,
        "aligned_vs_lamgen_single_mol": _summarise_aligned_ts2(ts2_per_pair),
        "per_pair": ts2_per_pair,
    }


def run_arena3_jnk3_gsk3b(
    model: BiTriCoupleDiT,
    tokenizer: TopologyTokenizer,
    sampler: ComposableCFGSampler,
    esmc_embeddings: Dict[str, Tensor],
    ft_entries: Sequence[Dict[str, Any]],
    token_ids_map: Dict[str, Tensor],
    protein_bank: GPUResidentProteinBank,
    geom_empirical_lengths: Sequence[int],
    real_vina_docker: ParallelDockingEvaluator,
    out_dir: Path,
    max_seq_len: int,
    pool_mols: int,
    ft_epochs: int,
    sample_temp: float,
    device: torch.device,
    num_steps: int = 40,
    unmask_strategy: str = "random",
    remask_ratio: float = 0.0,
    remask_t_range: Tuple[float, float] = (0.2, 0.6),
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Arena 3: Official Table 1 JNK3 (4WHZ) & GSK3B (6Y9S) Zero-Shot & LaMDiff-FT."""
    _, _, jnk_zs_mols, jnk_zs_lat = sample_large_pool_fast(
        sampler=sampler,
        target_ids=["P53779_WT", "P49841_WT"],
        esmc_embeddings=esmc_embeddings,
        total_mols=pool_mols,
        seq_len=max_seq_len,
        empirical_lengths=geom_empirical_lengths,
        device=device,
        seq_only_fair_mode=True,
        pos_guidance_scale=1.5,
        num_steps=num_steps,
        temperature=sample_temp,
        unmask_strategy=unmask_strategy,
        remask_ratio=remask_ratio,
        remask_t_range=remask_t_range,
        reconstruct_all_3d=True,
        seed=seed + 4000,
    )
    m_jnk_zs = evaluate_jnk3_gsk3b_table1_protocol(
        mols_3d_per_target=jnk_zs_mols,
        docking_evaluator=real_vina_docker,
        top_k_unique=min(2000, pool_mols),
        sec_per_mol=jnk_zs_lat,
    )

    model_ft = copy.deepcopy(model).to(device)
    ft_ckpt = out_dir / "checkpoints" / "lamdiff_ft_jnk3_gsk3b" / "best.pt"
    if ft_ckpt.exists():
        load_model_checkpoint(model_ft, ft_ckpt, device=device, prefer_ema=True)
    elif ft_entries:
        ft_mol_map = {e["smiles"]: e for e in ft_entries}
        ft_assocs = [(e["smiles"], e["targets"]) for e in ft_entries]
        ft_ds = OfficialDynamicStage2Dataset(
            assocs=ft_assocs,
            molecules=ft_mol_map,
            token_ids_map=token_ids_map,
            tid_to_int=protein_bank.tid_to_int,
            max_targets=3,
        )
        ft_loader = GPUResidentProteinLoader(
            DataLoader(ft_ds, batch_size=48, shuffle=True), protein_bank
        )
        trainer_ft = Stage12Trainer(
            model=model_ft,
            tokenizer=tokenizer,
            stage="lamdiff_ft_jnk3_gsk3b",
            lr=1.0e-4,
            bf16=True,
            ema_decay=0.995,
            lambda_clash=0.2,
            log_dir=out_dir / "logs" / "ft_jnk3_gsk3b",
            ckpt_dir=out_dir / "checkpoints" / "lamdiff_ft_jnk3_gsk3b",
            device=device,
        )
        trainer_ft.train_epochs(ft_loader, epochs=ft_epochs, use_cosine_lr=True)
        trainer_ft.ema.apply_shadow(model_ft)
        trainer_ft.save_checkpoint(ft_ckpt)

    sampler_ft = ComposableCFGSampler(model=model_ft, tokenizer=tokenizer)
    _, _, jnk_ft_mols, jnk_ft_lat = sample_large_pool_fast(
        sampler=sampler_ft,
        target_ids=["P53779_WT", "P49841_WT"],
        esmc_embeddings=esmc_embeddings,
        total_mols=pool_mols,
        seq_len=max_seq_len,
        empirical_lengths=geom_empirical_lengths,
        device=device,
        seq_only_fair_mode=True,
        pos_guidance_scale=1.5,
        num_steps=num_steps,
        temperature=sample_temp,
        unmask_strategy=unmask_strategy,
        remask_ratio=remask_ratio,
        remask_t_range=remask_t_range,
        reconstruct_all_3d=True,
        seed=seed + 4500,
    )
    m_jnk_ft = evaluate_jnk3_gsk3b_table1_protocol(
        mols_3d_per_target=jnk_ft_mols,
        docking_evaluator=real_vina_docker,
        top_k_unique=min(2000, pool_mols),
        sec_per_mol=jnk_ft_lat,
    )

    _, _, jnk_ft_cfg_mols, jnk_ft_cfg_lat = sample_large_pool_fast(
        sampler=sampler_ft,
        target_ids=["P53779_WT", "P49841_WT"],
        esmc_embeddings=esmc_embeddings,
        total_mols=min(600, pool_mols),
        seq_len=max_seq_len,
        empirical_lengths=geom_empirical_lengths,
        device=device,
        seq_only_fair_mode=False,
        target_props_vec=[0.74, 2.1, 410.0, 78.0, 3.0],
        pos_guidance_scale=1.5,
        num_steps=num_steps,
        temperature=sample_temp,
        unmask_strategy=unmask_strategy,
        remask_ratio=remask_ratio,
        remask_t_range=remask_t_range,
        reconstruct_all_3d=True,
        seed=seed + 4800,
    )
    m_jnk_ft_cfg = evaluate_jnk3_gsk3b_table1_protocol(
        mols_3d_per_target=jnk_ft_cfg_mols,
        docking_evaluator=real_vina_docker,
        top_k_unique=min(2000, pool_mols),
        sec_per_mol=jnk_ft_cfg_lat,
    )
    del model_ft
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "Official_Table1_Baselines": OFFICIAL_JNK3_GSK3B_BASELINES,
        "LaMDiff_ZeroShot_SeqOnly": m_jnk_zs,
        "LaMDiff_FT_SeqOnly": m_jnk_ft,
        "LaMDiff_FT_Guided": m_jnk_ft_cfg,
    }


def run_arena4_oncology(
    sampler: ComposableCFGSampler,
    esmc_embeddings: Dict[str, Tensor],
    geom_empirical_lengths: Sequence[int],
    full_train_smiles_list: Sequence[str],
    full_train_canonical_set: set[str],
    ref_3d_sample: Sequence[Chem.Mol],
    real_vina_docker: ParallelDockingEvaluator,
    out_dir: Path,
    max_seq_len: int,
    gen_per_sys: int,
    sample_temp: float,
    device: torch.device,
    num_steps: int = 40,
    unmask_strategy: str = "random",
    remask_ratio: float = 0.0,
    remask_t_range: Tuple[float, float] = (0.2, 0.6),
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Arena 4: Official Oncology Dual & Triple-Target Systems (37 Sup. Table 5 Actives Excluded)."""
    onco_systems = {
        "EGFR_HER2": ["EGFR", "HER2"],
        "PI3K_mTOR": ["PI3K", "mTOR"],
        "LSD1_HDAC6": ["LSD1", "HDAC6"],
        "EGFR_HER2_VEGFR2": ["EGFR", "HER2", "VEGFR2"],
    }
    arena4_results: Dict[str, Any] = {}
    for s_idx, (sys_key, t_names) in enumerate(onco_systems.items()):
        t_ids = [BENCHMARK_UNIPROT_MAP[t] for t in t_names]
        ref_actives = OFFICIAL_ONCOLOGY_ACTIVES_37[sys_key]
        ref_fps = [
            get_morgan_fingerprint(m)
            for m in (Chem.MolFromSmiles(s) for s in ref_actives)
            if m is not None
        ]

        smis_pool, tau_pool, _, lat_pool = sample_large_pool_fast(
            sampler=sampler,
            target_ids=t_ids,
            esmc_embeddings=esmc_embeddings,
            total_mols=gen_per_sys,
            seq_len=max_seq_len,
            empirical_lengths=geom_empirical_lengths,
            device=device,
            seq_only_fair_mode=True,
            pos_guidance_scale=1.5,
            num_steps=num_steps,
            temperature=sample_temp,
            unmask_strategy=unmask_strategy,
            remask_ratio=remask_ratio,
            remask_t_range=remask_t_range,
            reconstruct_all_3d=False,
            seed=seed + 5000 + s_idx * 100,
        )
        sim_scored: List[Tuple[float, int]] = []
        for idx_m, smi_m in enumerate(smis_pool):
            if not smi_m:
                continue
            m_obj = Chem.MolFromSmiles(smi_m)
            if m_obj is None:
                continue
            fp_m = get_morgan_fingerprint(m_obj)
            msim = (
                float(max(DataStructs.BulkTanimotoSimilarity(fp_m, ref_fps)))
                if ref_fps
                else 0.0
            )
            sim_scored.append((msim, idx_m))
        sim_scored.sort(key=lambda x: x[0], reverse=True)
        top_sim_idxs = [idx_m for _, idx_m in sim_scored[:200]]
        unbiased_idxs = [idx_m for idx_m, s in enumerate(smis_pool) if s][:100]

        needed_rec = sorted(set(top_sim_idxs) | set(unbiased_idxs))
        work_rec = [(smis_pool[i], tau_pool[i], seed + i) for i in needed_rec]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(16, os.cpu_count() or 8)) as pool:
            rec_out = list(pool.map(reconstruct_conformer_worker, work_rec))
        rec_dict = dict(zip(needed_rec, rec_out))

        top_mols_3d = [rec_dict[i] for i in top_sim_idxs if rec_dict.get(i)]
        unb_mols_3d = [rec_dict[i] for i in unbiased_idxs if rec_dict.get(i)]
        save_molecules_to_sdf(
            [m[0] for m in top_mols_3d if m],
            out_dir / "sdf" / f"arena4_{sys_key}_topsim.sdf",
        )

        m_top = evaluate_molecular_generation_suite(
            mols_3d_per_target=top_mols_3d,
            pos_targets=t_names,
            train_smiles=full_train_smiles_list,
            train_canonical_set=full_train_canonical_set,
            reference_3d_mols=ref_3d_sample,
            reference_active_smiles=ref_actives,
            sec_per_mol=lat_pool,
            docking_evaluator=real_vina_docker,
        )
        m_unb = evaluate_molecular_generation_suite(
            mols_3d_per_target=unb_mols_3d,
            pos_targets=t_names,
            train_smiles=full_train_smiles_list,
            train_canonical_set=full_train_canonical_set,
            reference_3d_mols=ref_3d_sample,
            reference_active_smiles=ref_actives,
            sec_per_mol=lat_pool,
            docking_evaluator=real_vina_docker,
        )
        arena4_results[sys_key] = {
            "generated_pool_size": gen_per_sys,
            "max_active_similarity_in_pool": (
                round(sim_scored[0][0], 4) if sim_scored else 0.0
            ),
            "Official_LaMGen_Top500": OFFICIAL_ONCOLOGY_LAMGEN_TOP500[sys_key],
            "LaMDiff_SeqOnly_OfficialTopSim": m_top,
            "LaMDiff_SeqOnly_Unbiased": m_unb,
        }
    return arena4_results


def run_arena5_selectivity_and_ablations(
    model: BiTriCoupleDiT,
    stage2_only_model: BiTriCoupleDiT,
    tokenizer: TopologyTokenizer,
    sampler: ComposableCFGSampler,
    s1_ckpt: Path,
    train_assocs: Sequence[Tuple[str, List[str]]],
    molecules: Dict[str, Dict[str, Any]],
    token_ids_map: Dict[str, Tensor],
    protein_bank: GPUResidentProteinBank,
    esmc_embeddings: Dict[str, Tensor],
    geom_empirical_lengths: Sequence[int],
    full_train_smiles_list: Sequence[str],
    full_train_canonical_set: set[str],
    ref_3d_sample: Sequence[Chem.Mol],
    real_vina_docker: ParallelDockingEvaluator,
    out_dir: Path,
    hidden_dim: int,
    num_layers: int,
    num_heads: int,
    esmc_dim: int,
    max_torsions: int,
    max_seq_len: int,
    ablation_train_pairs: int,
    ablation_epochs: int,
    sample_temp: float,
    device: torch.device,
    num_steps: int = 40,
    unmask_strategy: str = "random",
    remask_ratio: float = 0.0,
    remask_t_range: Tuple[float, float] = (0.2, 0.6),
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Arena 5: Zero-Shot Off-Target Selectivity & Single-Variable Retrained Ablations."""
    cns_window = {
        "qed_min": 0.55,
        "sa_max": 4.0,
        "mw_range": [250.0, 480.0],
        "tpsa_range": [40.0, 90.0],
        "logp_range": [1.5, 4.2],
    }
    _, _, sel_mols, sel_lat = sample_large_pool_fast(
        sampler=sampler,
        target_ids=[BENCHMARK_UNIPROT_MAP["EGFR"], BENCHMARK_UNIPROT_MAP["HER2"]],
        neg_target_ids=[BENCHMARK_UNIPROT_MAP["JAK2"], BENCHMARK_UNIPROT_MAP["hERG"]],
        esmc_embeddings=esmc_embeddings,
        total_mols=100,
        seq_len=max_seq_len,
        empirical_lengths=geom_empirical_lengths,
        device=device,
        seq_only_fair_mode=False,
        target_props_vec=[0.75, 2.3, 370.0, 66.0, 2.8],
        pos_guidance_scale=1.5,
        neg_guidance_scale=1.2,
        num_steps=num_steps,
        temperature=sample_temp,
        unmask_strategy=unmask_strategy,
        remask_ratio=remask_ratio,
        remask_t_range=remask_t_range,
        reconstruct_all_3d=True,
        seed=seed + 6000,
    )
    _, _, noseg_mols, noseg_lat = sample_large_pool_fast(
        sampler=sampler,
        target_ids=[BENCHMARK_UNIPROT_MAP["EGFR"], BENCHMARK_UNIPROT_MAP["HER2"]],
        neg_target_ids=None,
        esmc_embeddings=esmc_embeddings,
        total_mols=100,
        seq_len=max_seq_len,
        empirical_lengths=geom_empirical_lengths,
        device=device,
        seq_only_fair_mode=False,
        target_props_vec=[0.75, 2.3, 370.0, 66.0, 2.8],
        pos_guidance_scale=1.5,
        neg_guidance_scale=0.0,
        num_steps=num_steps,
        temperature=sample_temp,
        unmask_strategy=unmask_strategy,
        remask_ratio=remask_ratio,
        remask_t_range=remask_t_range,
        reconstruct_all_3d=True,
        seed=seed + 6000,
    )
    selectivity_res = {
        "LaMDiff_Composable_NegCFG": evaluate_molecular_generation_suite(
            mols_3d_per_target=sel_mols,
            pos_targets=["EGFR", "HER2"],
            neg_off_targets=["JAK2", "hERG"],
            train_smiles=full_train_smiles_list,
            train_canonical_set=full_train_canonical_set,
            reference_3d_mols=ref_3d_sample,
            property_window=cns_window,
            sec_per_mol=sel_lat,
            docking_evaluator=real_vina_docker,
        ),
        "LaMDiff_NoNegativeGuidance": evaluate_molecular_generation_suite(
            mols_3d_per_target=noseg_mols,
            pos_targets=["EGFR", "HER2"],
            neg_off_targets=["JAK2", "hERG"],
            train_smiles=full_train_smiles_list,
            train_canonical_set=full_train_canonical_set,
            reference_3d_mols=ref_3d_sample,
            property_window=cns_window,
            sec_per_mol=noseg_lat,
            docking_evaluator=real_vina_docker,
        ),
    }

    ab_pair = ["P03472_WT", "P49327_WT"]
    ab_results: Dict[str, Any] = {}
    for ab_label, ab_mod in [
        ("Full_LaMDiff_Main", model),
        ("wo_Stage3_RealVina_DPO_Main", stage2_only_model),
    ]:
        ab_samp = ComposableCFGSampler(model=ab_mod, tokenizer=tokenizer)
        _, _, ab_mols, ab_lat = sample_large_pool_fast(
            sampler=ab_samp,
            target_ids=ab_pair,
            esmc_embeddings=esmc_embeddings,
            total_mols=80,
            seq_len=max_seq_len,
            empirical_lengths=geom_empirical_lengths,
            device=device,
            seq_only_fair_mode=True,
            pos_guidance_scale=1.5,
            num_steps=num_steps,
            temperature=sample_temp,
            unmask_strategy=unmask_strategy,
            remask_ratio=remask_ratio,
            remask_t_range=remask_t_range,
            reconstruct_all_3d=True,
            seed=seed + 7000,
        )
        ab_results[ab_label] = evaluate_molecular_generation_suite(
            mols_3d_per_target=ab_mols,
            pos_targets=ab_pair,
            train_smiles=full_train_smiles_list,
            train_canonical_set=full_train_canonical_set,
            reference_3d_mols=ref_3d_sample,
            sec_per_mol=ab_lat,
            docking_evaluator=real_vina_docker,
        )

    ab_rng = np.random.default_rng(seed)
    ab_idxs = ab_rng.choice(
        len(train_assocs),
        size=min(ablation_train_pairs, len(train_assocs)),
        replace=False,
    )
    ab_sub_assocs = [train_assocs[int(i)] for i in ab_idxs]
    ab_ds = OfficialDynamicStage2Dataset(
        assocs=ab_sub_assocs,
        molecules=molecules,
        token_ids_map=token_ids_map,
        tid_to_int=protein_bank.tid_to_int,
        max_targets=3,
    )

    controlled_specs = [
        ("Controlled_Async_ConflictGate_3DTorus", "conflict_gate", False, 1.0),
        ("Controlled_Sync_Noise_Schedule_Retrained", "conflict_gate", True, 1.0),
        ("Controlled_Mean_Target_Pooling_Retrained", "mean", False, 1.0),
        ("Controlled_wo_3D_Torus_FM_Retrained", "conflict_gate", False, 0.0),
    ]
    for c_name, f_mode, is_sync, lam_tor in controlled_specs:
        torch.manual_seed(seed)
        c_mod = BiTriCoupleDiT(
            vocab_size=tokenizer.vocab_size,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            num_inducing_queries=32,
            esmc_dim=esmc_dim,
            num_props=5,
            max_torsions=max_torsions,
            cond_dropout=0.15,
            mlp_ratio=4.0,
            dropout=0.05,
            fusion_mode=f_mode,  # type: ignore[arg-type]
        ).to(device)
        load_model_checkpoint(c_mod, s1_ckpt, device=device, prefer_ema=True)
        c_sched = TopologyFirstScheduler(sync_mode=is_sync)
        c_loader = GPUResidentProteinLoader(
            DataLoader(ab_ds, batch_size=48, shuffle=True, num_workers=2, pin_memory=True),
            protein_bank,
        )
        c_tr = Stage12Trainer(
            model=c_mod,
            tokenizer=tokenizer,
            stage=c_name,
            lr=3.0e-4,
            grad_accum_steps=5,
            bf16=True,
            ema_decay=0.998,
            lambda_torus=lam_tor,
            lambda_clash=0.2 if lam_tor > 0.0 else 0.0,
            log_dir=out_dir / "logs" / "ablations" / c_name,
            ckpt_dir=out_dir / "checkpoints" / "ablations" / c_name,
            device=device,
            scheduler=c_sched,
        )
        c_tr.train_epochs(c_loader, epochs=ablation_epochs, use_cosine_lr=True)
        c_tr.ema.apply_shadow(c_mod)
        c_samp = ComposableCFGSampler(model=c_mod, tokenizer=tokenizer, scheduler=c_sched)
        _, _, cmols, clat = sample_large_pool_fast(
            sampler=c_samp,
            target_ids=ab_pair,
            esmc_embeddings=esmc_embeddings,
            total_mols=80,
            seq_len=max_seq_len,
            empirical_lengths=geom_empirical_lengths,
            device=device,
            seq_only_fair_mode=True,
            pos_guidance_scale=1.5,
            num_steps=num_steps,
            temperature=sample_temp,
            unmask_strategy=unmask_strategy,
            remask_ratio=remask_ratio,
            remask_t_range=remask_t_range,
            reconstruct_all_3d=True,
            seed=seed + 7000,
        )
        if lam_tor == 0.0:
            cmols = [
                [embed_3d_template(Chem.MolToSmiles(m[0]), seed=seed + i) for _ in ab_pair]
                if m
                else []
                for i, m in enumerate(cmols)
            ]
        ab_results[c_name] = evaluate_molecular_generation_suite(
            mols_3d_per_target=cmols,
            pos_targets=ab_pair,
            train_smiles=full_train_smiles_list,
            train_canonical_set=full_train_canonical_set,
            reference_3d_mols=ref_3d_sample,
            sec_per_mol=clat,
            docking_evaluator=real_vina_docker,
        )
        del c_mod
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "selectivity": selectivity_res,
        "single_variable_ablations": ab_results,
    }
