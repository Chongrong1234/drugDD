"""Loss functions for LaMDiff Stage 1, Stage 2, and Stage 3 (Min-Max Diffusion-DPO)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from lamdiff.diffusion.async_scheduler import ScheduleState
from lamdiff.diffusion.mdlm_discrete import AbsorbingMDLM
from lamdiff.diffusion.torus_flow_matching import RiemannianTorusFlowMatching
from lamdiff.representations.so2_manifold import exp_map


def compute_3d_steric_clash_loss(
    coords: Tensor,
    nonbonded_mask: Tensor,
    clash_threshold: float = 1.75,
) -> Tensor:
    """Penalize non-bonded heavy-atom spatial overlap below ``clash_threshold`` (Angstroms)."""
    diff = coords.unsqueeze(2) - coords.unsqueeze(1)
    dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)
    violation = F.relu(clash_threshold - dist) ** 2
    mask_f = nonbonded_mask.to(violation.dtype)
    denom = mask_f.sum().clamp_min(1.0)
    return (violation * mask_f).sum() / denom


def compute_torsion_steric_strain_loss(
    tau_t: Tensor,
    v_pred: Tensor,
    alpha_geom: Tensor,
    torsion_mask: Tensor,
    eclipsed_barrier_cos_cutoff: float = 0.96,
) -> Tensor:
    """Differentiable GPU torsion steric-strain proxy penalizing severe cis-eclipsed syn-clashes."""
    gamma = (1.0 - alpha_geom).view(-1, 1, 1)
    tau_0_hat = exp_map(tau_t, gamma * v_pred)
    clash_pen = F.relu(torch.cos(tau_0_hat) - eclipsed_barrier_cos_cutoff) ** 2
    mask_f = torsion_mask.unsqueeze(1).expand_as(clash_pen).to(clash_pen.dtype)
    return (clash_pen * mask_f).sum() / mask_f.sum().clamp_min(1.0)


@dataclass
class HybridLossOutput:
    """Structured loss breakdown for Stage 1 and Stage 2 training."""

    total: Tensor
    mdlm: Tensor
    torus_fm: Tensor
    steric_clash: Tensor


class Stage1And2Loss:
    """Combined MDLM + Riemannian Torus Flow Matching + Steric Strain loss."""

    def __init__(
        self,
        mdlm: AbsorbingMDLM,
        torus_fm: RiemannianTorusFlowMatching,
        lambda_mdlm: float = 1.0,
        lambda_torus: float = 1.0,
        lambda_clash: float = 0.2,
    ) -> None:
        self.mdlm = mdlm
        self.torus_fm = torus_fm
        self.lambda_mdlm = lambda_mdlm
        self.lambda_torus = lambda_torus
        self.lambda_clash = lambda_clash

    def __call__(
        self,
        logits_topo: Tensor,
        v_pred: Tensor,
        z_0: Tensor,
        z_t: Tensor,
        tau_t: Tensor,
        v_target: Tensor,
        torsion_mask: Tensor,
        target_active_mask: Optional[Tensor],
        sched: ScheduleState,
    ) -> HybridLossOutput:
        l_mdlm = self.mdlm.compute_loss(
            raw_logits=logits_topo,
            z_0=z_0,
            z_t=z_t,
            alpha_topo=sched.alpha_topo,
            dalpha_topo_dt=sched.dalpha_topo_dt,
        )
        l_torus = self.torus_fm.compute_loss(
            v_pred=v_pred,
            v_target=v_target,
            torsion_mask=torsion_mask,
            target_active_mask=target_active_mask,
        )
        l_clash = (
            compute_torsion_steric_strain_loss(
                tau_t=tau_t,
                v_pred=v_pred,
                alpha_geom=sched.alpha_geom,
                torsion_mask=torsion_mask,
            )
            if self.lambda_clash > 0.0
            else torch.zeros((), device=logits_topo.device, dtype=logits_topo.dtype)
        )
        total = (
            self.lambda_mdlm * l_mdlm
            + self.lambda_torus * l_torus
            + self.lambda_clash * l_clash
        )
        return HybridLossOutput(
            total=total,
            mdlm=l_mdlm,
            torus_fm=l_torus,
            steric_clash=l_clash,
        )


def compute_minmax_barrel_reward(
    vina_scores: Sequence[float] | Tensor,
    qed: float | Tensor,
    sa_score: float | Tensor,
    eta_qed: float = 1.5,
    eta_sa: float = 0.5,
) -> Tensor:
    """Compute Stage 3 Min-Max barrel-effect multi-target utility reward."""
    vina_t = torch.as_tensor(vina_scores, dtype=torch.float32)
    qed_t = torch.as_tensor(qed, dtype=torch.float32)
    sa_t = torch.as_tensor(sa_score, dtype=torch.float32)
    sa_norm = ((sa_t - 1.0) / 9.0).clamp(0.0, 1.0)

    worst_target_vina = vina_t.amax(dim=-1)
    return -worst_target_vina + eta_qed * qed_t - eta_sa * sa_norm


class JointDiffusionDPOLoss:
    """Hybrid Discrete (MDLM) + Continuous (Riemannian Torus FM) Diffusion-DPO Objective."""

    def __init__(
        self,
        mdlm: AbsorbingMDLM,
        beta_dpo: float = 2.5,
        torus_weight: float = 0.5,
        sft_anchor_weight: float = 0.35,
    ) -> None:
        self.mdlm = mdlm
        self.beta_dpo = beta_dpo
        self.torus_weight = torus_weight
        self.sft_anchor_weight = sft_anchor_weight

    def per_sample_energy(
        self,
        raw_logits: Tensor,
        v_pred: Tensor,
        z_0: Tensor,
        z_t: Tensor,
        v_target: Tensor,
        torsion_mask: Tensor,
        target_active_mask: Tensor,
    ) -> Tensor:
        """Compute per-sample joint hybrid denoising error ``E(x, t)`` of shape ``[B]``."""
        eff_lens = self.mdlm.tokenizer.extract_effective_lengths(z_0)
        valid_logits = self.mdlm.masker.apply_logit_mask(raw_logits, seq_lengths=eff_lens)
        ce = F.cross_entropy(valid_logits.transpose(1, 2), z_0, reduction="none")
        is_masked = (z_t == self.mdlm.mask_id).to(ce.dtype)
        mdlm_err = (ce * is_masked).sum(dim=-1) / is_masked.sum(dim=-1).clamp_min(1.0)

        diff = v_pred - v_target
        tor_err_elem = 0.5 * (diff ** 2) + 0.1 * (1.0 - torch.cos(diff))
        j_mask = (
            torsion_mask.unsqueeze(1) & target_active_mask.unsqueeze(-1)
        ).to(tor_err_elem.dtype)
        tor_err = (tor_err_elem * j_mask).sum(dim=(1, 2)) / j_mask.sum(
            dim=(1, 2)
        ).clamp_min(1.0)

        return mdlm_err + self.torus_weight * tor_err

    def __call__(
        self,
        policy_err_win: Tensor,
        ref_err_win: Tensor,
        policy_err_lose: Tensor,
        ref_err_lose: Tensor,
    ) -> Dict[str, Tensor]:
        """Compute Diffusion-DPO loss and preference margin metrics."""
        delta_win = ref_err_win - policy_err_win
        delta_lose = ref_err_lose - policy_err_lose
        logits_margin = self.beta_dpo * (delta_win - delta_lose)
        dpo_nll = -F.logsigmoid(logits_margin).mean()
        loss = dpo_nll + self.sft_anchor_weight * policy_err_win.mean()
        pref_acc = (logits_margin > 0.0).float().mean()
        return {
            "loss": loss,
            "margin": logits_margin.mean(),
            "pref_acc": pref_acc,
            "delta_win": delta_win.mean(),
            "delta_lose": delta_lose.mean(),
        }
