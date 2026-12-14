"""High-throughput GPU-batched candidate pool sampler with multi-core 3D conformer reconstruction."""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem
from torch import Tensor

from lamdiff.data.conformer_torsion import reconstruct_conformer
from lamdiff.representations.property_conditioner import normalize_properties
from lamdiff.sampling.composable_cfg_sampler import ComposableCFGSampler


def _normalize_tid(target_id: str) -> str:
    tid = target_id.strip()
    return f"{tid}_WT" if "_" not in tid else tid


def reconstruct_conformer_worker(args: Tuple[Optional[str], np.ndarray, int]) -> List[Chem.Mol]:
    """Multiprocessing worker converting ``(smiles, K x M_tor torsions)`` into ``K`` 3D RDKit Mols."""
    smi, tau_k_arr, seed = args
    if not smi:
        return []
    k_pos = tau_k_arr.shape[0]
    out: List[Chem.Mol] = []
    for k_idx in range(k_pos):
        try:
            mol = reconstruct_conformer(
                topology_input=smi,
                torsion_angles=tau_k_arr[k_idx],
                local_internal_coords=None,
                seed=seed + k_idx,
            )
            out.append(mol)
        except Exception:
            pass
    return out


def sample_large_pool_fast(
    sampler: ComposableCFGSampler,
    target_ids: Sequence[str],
    esmc_embeddings: Dict[str, Tensor],
    total_mols: int,
    seq_len: int,
    empirical_lengths: Sequence[int],
    device: torch.device,
    seq_only_fair_mode: bool = True,
    target_props_vec: Optional[Sequence[float]] = None,
    neg_target_ids: Optional[Sequence[str]] = None,
    pos_guidance_scale: float = 2.0,
    neg_guidance_scale: float = 0.0,
    num_steps: int = 20,
    temperature: float = 0.65,
    unmask_strategy: str = "random",
    remask_ratio: float = 0.0,
    remask_t_range: Tuple[float, float] = (0.2, 0.6),
    chunk_batch_size: int = 80,
    reconstruct_3d_indices: Optional[Sequence[int]] = None,
    reconstruct_all_3d: bool = True,
    max_cpu_workers: int = 16,
    seed: int = 42,
) -> Tuple[List[Optional[str]], np.ndarray, List[List[Chem.Mol]], float]:
    """Generate ``100..10,000`` molecules with GPU-batched denoising + multi-core 3D reconstruction."""
    k_pos = len(target_ids)
    pos_tensors = [esmc_embeddings[_normalize_tid(t)] for t in target_ids]
    max_lp = max(t.shape[0] for t in pos_tensors)
    esmc_dim = pos_tensors[0].shape[-1]

    base_pos_emb = torch.zeros((1, k_pos, max_lp, esmc_dim), dtype=torch.float32)
    base_pos_mask = torch.zeros((1, k_pos, max_lp), dtype=torch.bool)
    for idx, pt in enumerate(pos_tensors):
        base_pos_emb[0, idx, : pt.shape[0]] = pt.float()
        base_pos_mask[0, idx, : pt.shape[0]] = True
    base_pos_emb = base_pos_emb.to(device)
    base_pos_mask = base_pos_mask.to(device)

    base_neg_emb: Optional[Tensor] = None
    base_neg_mask: Optional[Tensor] = None
    if neg_target_ids:
        neg_tensors = [esmc_embeddings[_normalize_tid(t)] for t in neg_target_ids]
        max_ln = max(t.shape[0] for t in neg_tensors)
        base_neg_emb = torch.zeros((1, len(neg_tensors), max_ln, esmc_dim), dtype=torch.float32)
        base_neg_mask = torch.zeros((1, len(neg_tensors), max_ln), dtype=torch.bool)
        for idx, nt in enumerate(neg_tensors):
            base_neg_emb[0, idx, : nt.shape[0]] = nt.float()
            base_neg_mask[0, idx, : nt.shape[0]] = True
        base_neg_emb = base_neg_emb.to(device)
        base_neg_mask = base_neg_mask.to(device)

    all_smiles: List[Optional[str]] = []
    all_torsions: List[np.ndarray] = []
    t0 = time.perf_counter()

    for start in range(0, total_mols, chunk_batch_size):
        cur_b = min(chunk_batch_size, total_mols - start)
        p_emb = base_pos_emb.expand(cur_b, -1, -1, -1).contiguous()
        p_mask = base_pos_mask.expand(cur_b, -1, -1).contiguous()
        p_act = torch.ones((cur_b, k_pos), dtype=torch.bool, device=device)

        n_emb = (
            base_neg_emb.expand(cur_b, -1, -1, -1).contiguous()
            if base_neg_emb is not None
            else None
        )
        n_mask = (
            base_neg_mask.expand(cur_b, -1, -1).contiguous()
            if base_neg_mask is not None
            else None
        )

        t_props = None
        if not seq_only_fair_mode and target_props_vec is not None:
            t_props = normalize_properties(
                torch.tensor([list(target_props_vec)], dtype=torch.float32, device=device).expand(
                    cur_b, -1
                )
            )

        batch_out = sampler.sample(
            pos_protein_emb=p_emb,
            pos_residue_mask=p_mask,
            pos_active_mask=p_act,
            target_props=t_props,
            neg_protein_emb=n_emb,
            neg_residue_mask=n_mask,
            pos_guidance_scale=pos_guidance_scale,
            neg_guidance_scale=neg_guidance_scale,
            num_steps=num_steps,
            seq_len=seq_len,
            empirical_length_prior=empirical_lengths,
            seq_only_fair_mode=seq_only_fair_mode,
            temperature=temperature,
            use_target_cache=True,
            reconstruct_3d=False,
            unmask_strategy=unmask_strategy,  # type: ignore[arg-type]
            remask_ratio=remask_ratio,
            remask_t_range=remask_t_range,
            seed=seed + start,
        )
        all_smiles.extend(batch_out.smiles)
        all_torsions.append(batch_out.torsions.detach().cpu().numpy())

    tau_all = np.concatenate(all_torsions, axis=0)
    mols_3d: List[List[Chem.Mol]] = [[] for _ in range(total_mols)]

    if reconstruct_all_3d or reconstruct_3d_indices is not None:
        target_idxs = (
            list(range(total_mols))
            if reconstruct_all_3d
            else list(reconstruct_3d_indices or [])
        )
        work = [(all_smiles[i], tau_all[i], seed + i) for i in target_idxs]
        if len(work) >= 64:
            n_procs = min(max_cpu_workers, max(1, os.cpu_count() or 8))
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=n_procs) as pool:
                rec_list = list(
                    pool.imap(
                        reconstruct_conformer_worker,
                        work,
                        chunksize=max(1, len(work) // (n_procs * 2)),
                    )
                )
        else:
            rec_list = [reconstruct_conformer_worker(w) for w in work]
        for idx_pos, mol_k_list in zip(target_idxs, rec_list):
            mols_3d[idx_pos] = mol_k_list

    elapsed = time.perf_counter() - t0
    sec_per_mol = elapsed / max(total_mols, 1)
    return all_smiles, tau_all, mols_3d, sec_per_mol
