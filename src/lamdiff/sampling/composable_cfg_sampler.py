"""Composable Multi-Objective Classifier-Free Guidance (CFG) Sampler for LaMDiff.

Implements Compositional CFG:
    ``s_tilde(X_t) = s(X_t | null)
                   + sum_{P in P+} w_P (s(X_t | P, C*) - s(X_t | null))
                   - sum_{Q in P-} w_Q (s(X_t | Q) - s(X_t | null))``
synchronously guiding both discrete MDLM token logits and continuous ``SO(2)^m``
Riemannian torsion velocity fields, with static ``TargetContextCache`` reuse across
all reverse denoising steps for sub-second (< 1.0 s/mol) generation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence, Tuple

import torch
from rdkit import Chem
from torch import Tensor

from lamdiff.data.conformer_torsion import reconstruct_conformer
from lamdiff.diffusion.async_scheduler import TopologyFirstScheduler
from lamdiff.diffusion.mdlm_discrete import AbsorbingMDLM
from lamdiff.diffusion.torus_flow_matching import RiemannianTorusFlowMatching
from lamdiff.models.bi_tricouple_dit import BiTriCoupleDiT, TargetContextCache
from lamdiff.representations.so2_manifold import circular_mean, sample_uniform_torus
from lamdiff.representations.tokenizer_valence import TopologyTokenizer


@dataclass
class SampledMoleculesBatch:
    """Output container for a batch of generated multi-target 3D molecules."""

    token_ids: Tensor
    torsions: Tensor
    smiles: List[Optional[str]]
    mols_2d: List[Optional[Chem.Mol]]
    mols_3d: List[List[Chem.Mol]]
    validity_rate: float
    elapsed_sec: float
    sec_per_mol: float
    effective_unmask_steps: int = 0


class ComposableCFGSampler:
    """Few-step (15-25 steps) predictor-Euler hybrid discrete-continuous CFG sampler."""

    def __init__(
        self,
        model: BiTriCoupleDiT,
        tokenizer: TopologyTokenizer,
        scheduler: Optional[TopologyFirstScheduler] = None,
        mdlm: Optional[AbsorbingMDLM] = None,
        torus_fm: Optional[RiemannianTorusFlowMatching] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.scheduler = scheduler or TopologyFirstScheduler()
        self.mdlm = mdlm or AbsorbingMDLM(tokenizer)
        self.torus_fm = torus_fm or RiemannianTorusFlowMatching()

    @torch.no_grad()
    def sample(
        self,
        pos_protein_emb: Tensor,
        pos_residue_mask: Optional[Tensor] = None,
        pos_active_mask: Optional[Tensor] = None,
        target_props: Optional[Tensor] = None,
        target_prop_mask: Optional[Tensor] = None,
        neg_protein_emb: Optional[Tensor] = None,
        neg_residue_mask: Optional[Tensor] = None,
        pos_guidance_scale: float = 2.0,
        neg_guidance_scale: float = 1.5,
        compositional_mode: Literal["joint_pos", "factorized_pos"] = "joint_pos",
        num_steps: int = 20,
        seq_len: int = 48,
        target_seq_lengths: Optional[Tensor] = None,
        empirical_length_prior: Optional[Sequence[int] | Tensor] = None,
        seq_only_fair_mode: bool = False,
        temperature: float = 0.75,
        use_target_cache: bool = True,
        reconstruct_3d: bool = True,
        unmask_strategy: Literal["random", "confidence"] = "random",
        remask_ratio: float = 0.0,
        remask_t_range: Tuple[float, float] = (0.2, 0.6),
        seed: Optional[int] = None,
    ) -> SampledMoleculesBatch:
        """Generate multi-target 3D small molecules with Compositional CFG."""
        was_training = self.model.training
        self.model.eval()

        if seq_only_fair_mode:
            target_props = None
            target_prop_mask = None

        device = pos_protein_emb.device
        dtype = pos_protein_emb.dtype
        bsz, k_pos, _, _ = pos_protein_emb.shape
        m_tor = self.model.max_torsions

        gen: Optional[torch.Generator] = None
        if seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_start = time.perf_counter()

        max_chem_len = max(2, seq_len - 2)
        min_chem_len = min(14, max_chem_len)
        if target_seq_lengths is not None and not seq_only_fair_mode:
            eff_lens = target_seq_lengths.to(device=device, dtype=torch.long).clamp(
                min=2, max=max_chem_len
            )
        elif empirical_length_prior is not None and len(empirical_length_prior) > 0:
            prior_t = torch.as_tensor(empirical_length_prior, device=device, dtype=torch.long)
            rand_idx = torch.randint(0, prior_t.numel(), (bsz,), generator=gen, device=device)
            eff_lens = prior_t[rand_idx].clamp(min=2, max=max_chem_len)
        else:
            if target_props is not None and target_props.shape[-1] >= 3:
                mw_target = (target_props[:, 2].float() * 110.0 + 380.0).clamp(240.0, 560.0)
                mean_len = mw_target / 10.2
                jitter = (torch.rand((bsz,), generator=gen, device=device) - 0.5) * 8.0
                eff_lens = (
                    torch.round(mean_len + jitter).long().clamp(min=min_chem_len, max=max_chem_len)
                )
            else:
                mean_len = torch.full((bsz,), min(42.0, float(max_chem_len)), device=device)
                jitter = torch.randn((bsz,), generator=gen, device=device) * 9.0
                eff_lens = (
                    torch.round(mean_len + jitter).long().clamp(min=min_chem_len, max=max_chem_len)
                )

        pos_grid = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, seq_len)
        z_t = torch.full((bsz, seq_len), self.tokenizer.PAD_ID, dtype=torch.long, device=device)
        z_t[:, 0] = self.tokenizer.BOS_ID
        z_t = torch.where(
            (pos_grid >= 1) & (pos_grid <= eff_lens.unsqueeze(1)),
            torch.full_like(z_t, self.tokenizer.MASK_ID),
            z_t,
        )
        z_t = torch.where(
            pos_grid == (eff_lens.unsqueeze(1) + 1),
            torch.full_like(z_t, self.tokenizer.EOS_ID),
            z_t,
        )
        tau_t = sample_uniform_torus((bsz, k_pos, m_tor), device=device, dtype=dtype, generator=gen)

        need_null = (
            (abs(pos_guidance_scale - 1.0) > 1e-6)
            or (neg_protein_emb is not None and neg_guidance_scale > 0.0)
            or (compositional_mode == "factorized_pos")
        )

        pos_joint_cache: Optional[TargetContextCache] = None
        pos_single_caches: List[TargetContextCache] = []
        null_cache: Optional[TargetContextCache] = None
        neg_caches: List[TargetContextCache] = []

        if use_target_cache:
            if compositional_mode == "joint_pos":
                pos_joint_cache = self.model.build_target_cache(
                    pos_protein_emb,
                    pos_residue_mask,
                    pos_active_mask,
                    force_drop_targets=False,
                )
            else:
                for k_idx in range(k_pos):
                    single_emb = pos_protein_emb[:, k_idx : k_idx + 1]
                    single_res = (
                        pos_residue_mask[:, k_idx : k_idx + 1]
                        if pos_residue_mask is not None
                        else None
                    )
                    pos_single_caches.append(
                        self.model.build_target_cache(
                            single_emb, single_res, None, force_drop_targets=False
                        )
                    )

            if need_null:
                null_cache = self.model.build_target_cache(
                    pos_protein_emb,
                    pos_residue_mask,
                    pos_active_mask,
                    force_drop_targets=True,
                )

            if neg_protein_emb is not None and neg_guidance_scale > 0.0:
                k_neg = neg_protein_emb.shape[1]
                for q_idx in range(k_neg):
                    q_emb = neg_protein_emb[:, q_idx : q_idx + 1]
                    q_res = (
                        neg_residue_mask[:, q_idx : q_idx + 1]
                        if neg_residue_mask is not None
                        else None
                    )
                    neg_caches.append(
                        self.model.build_target_cache(
                            q_emb, q_res, None, force_drop_targets=False
                        )
                    )

        timesteps = self.scheduler.get_sampling_timesteps(num_steps, device=device)
        effective_unmask_steps = 0

        for step_idx in range(num_steps):
            t_curr = timesteps[step_idx].expand(bsz)
            t_next = timesteps[step_idx + 1].expand(bsz)
            sched_curr = self.scheduler.evaluate(t_curr)
            sched_next = self.scheduler.evaluate(t_next)

            if need_null:
                logits_null, v_null = self.model(
                    z_topo=z_t,
                    tau_t=tau_t,
                    t=t_curr,
                    alpha_topo=sched_curr.alpha_topo,
                    alpha_geom=sched_curr.alpha_geom,
                    protein_emb=None if use_target_cache else pos_protein_emb,
                    protein_residue_mask=pos_residue_mask,
                    target_active_mask=pos_active_mask,
                    props=target_props,
                    prop_mask=target_prop_mask,
                    force_drop_targets=True,
                    force_drop_props=True,
                    target_cache=null_cache,
                )
            else:
                logits_null = torch.zeros(
                    (bsz, seq_len, self.tokenizer.vocab_size), device=device, dtype=dtype
                )
                v_null = torch.zeros_like(tau_t)

            if compositional_mode == "joint_pos":
                logits_pos, v_pos = self.model(
                    z_topo=z_t,
                    tau_t=tau_t,
                    t=t_curr,
                    alpha_topo=sched_curr.alpha_topo,
                    alpha_geom=sched_curr.alpha_geom,
                    protein_emb=None if use_target_cache else pos_protein_emb,
                    protein_residue_mask=pos_residue_mask,
                    target_active_mask=pos_active_mask,
                    props=target_props,
                    prop_mask=target_prop_mask,
                    force_drop_targets=False,
                    force_drop_props=(target_props is None),
                    target_cache=pos_joint_cache,
                )
                if need_null:
                    guided_logits = logits_null + pos_guidance_scale * (logits_pos - logits_null)
                    guided_v = v_null + pos_guidance_scale * (v_pos - v_null)
                else:
                    guided_logits = logits_pos
                    guided_v = v_pos
            else:
                guided_logits = logits_null.clone()
                guided_v = v_null.clone()
                w_per_target = pos_guidance_scale / max(k_pos, 1)
                for k_idx in range(k_pos):
                    single_emb = pos_protein_emb[:, k_idx : k_idx + 1]
                    single_res = (
                        pos_residue_mask[:, k_idx : k_idx + 1]
                        if pos_residue_mask is not None
                        else None
                    )
                    l_k, v_k = self.model(
                        z_topo=z_t,
                        tau_t=tau_t[:, k_idx : k_idx + 1],
                        t=t_curr,
                        alpha_topo=sched_curr.alpha_topo,
                        alpha_geom=sched_curr.alpha_geom,
                        protein_emb=None if use_target_cache else single_emb,
                        protein_residue_mask=single_res,
                        props=target_props,
                        prop_mask=target_prop_mask,
                        force_drop_targets=False,
                        force_drop_props=(target_props is None),
                        target_cache=pos_single_caches[k_idx] if use_target_cache else None,
                    )
                    guided_logits = guided_logits + w_per_target * (l_k - logits_null)
                    guided_v[:, k_idx : k_idx + 1] = guided_v[
                        :, k_idx : k_idx + 1
                    ] + pos_guidance_scale * (v_k - v_null[:, k_idx : k_idx + 1])

            if neg_protein_emb is not None and neg_guidance_scale > 0.0:
                k_neg = neg_protein_emb.shape[1]
                w_neg_each = neg_guidance_scale / max(k_neg, 1)
                # Intrinsic SO(2) circular mean avoids +/-pi cut-locus boundary distortion
                tau_mean = circular_mean(tau_t, dim=1, keepdim=True)
                v_null_mean = v_null.mean(dim=1, keepdim=True)
                for q_idx in range(k_neg):
                    q_emb = neg_protein_emb[:, q_idx : q_idx + 1]
                    q_res = (
                        neg_residue_mask[:, q_idx : q_idx + 1]
                        if neg_residue_mask is not None
                        else None
                    )
                    l_q, v_q = self.model(
                        z_topo=z_t,
                        tau_t=tau_mean,
                        t=t_curr,
                        alpha_topo=sched_curr.alpha_topo,
                        alpha_geom=sched_curr.alpha_geom,
                        protein_emb=None if use_target_cache else q_emb,
                        protein_residue_mask=q_res,
                        props=target_props,
                        prop_mask=target_prop_mask,
                        force_drop_targets=False,
                        force_drop_props=True,
                        target_cache=neg_caches[q_idx] if use_target_cache else None,
                    )
                    guided_logits = guided_logits - w_neg_each * (l_q - logits_null)
                    guided_v = guided_v - w_neg_each * (v_q - v_null_mean)

            is_final = step_idx == (num_steps - 1)
            t_low, t_high = float(remask_t_range[0]), float(remask_t_range[1])
            eff_remask = (
                remask_ratio
                if (t_low <= float(t_curr[0].item()) <= t_high and not is_final)
                else 0.0
            )
            prev_masked = int((z_t == self.tokenizer.MASK_ID).sum().item())
            z_t = self.mdlm.reverse_step(
                z_t=z_t,
                guided_logits=guided_logits,
                alpha_t=sched_curr.alpha_topo,
                alpha_s=sched_next.alpha_topo,
                is_final_step=is_final,
                temperature=temperature,
                generator=gen,
                seq_lengths=eff_lens,
                unmask_strategy=unmask_strategy,
                remask_ratio=eff_remask,
            )
            curr_masked = int((z_t == self.tokenizer.MASK_ID).sum().item())
            if curr_masked < prev_masked:
                effective_unmask_steps += 1
            tau_t = self.torus_fm.reverse_euler_step(
                tau_t=tau_t,
                guided_velocity=guided_v,
                alpha_t=sched_curr.alpha_geom,
                alpha_s=sched_next.alpha_geom,
            )

        z_cpu = z_t.detach().cpu().tolist()
        tau_cpu = tau_t.detach().cpu().numpy()

        smiles_out: List[Optional[str]] = []
        mols_2d: List[Optional[Chem.Mol]] = []
        mols_3d: List[List[Chem.Mol]] = []
        valid_count = 0

        for b_idx in range(bsz):
            mol = self.tokenizer.decode_to_mol(z_cpu[b_idx])
            if mol is not None:
                valid_count += 1
                smi = Chem.MolToSmiles(mol, canonical=True)
                smiles_out.append(smi)
                mols_2d.append(mol)
                if reconstruct_3d:
                    per_target_3d = [
                        reconstruct_conformer(
                            topology_input=smi,
                            torsion_angles=tau_cpu[b_idx, k_idx],
                            tokenizer=self.tokenizer,
                            local_internal_coords=None,
                            seed=42 + b_idx,
                        )
                        for k_idx in range(k_pos)
                    ]
                    mols_3d.append(per_target_3d)
                else:
                    mols_3d.append([])
            else:
                smiles_out.append(None)
                mols_2d.append(None)
                mols_3d.append([])

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t_start

        if was_training:
            self.model.train()

        return SampledMoleculesBatch(
            token_ids=z_t,
            torsions=tau_t,
            smiles=smiles_out,
            mols_2d=mols_2d,
            mols_3d=mols_3d,
            validity_rate=float(valid_count) / max(bsz, 1),
            elapsed_sec=elapsed,
            sec_per_mol=elapsed / max(bsz, 1),
            effective_unmask_steps=effective_unmask_steps,
        )
