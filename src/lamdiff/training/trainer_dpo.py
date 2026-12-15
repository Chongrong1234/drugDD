"""Stage 3: Min-Max Barrel-Effect Pareto Diffusion-DPO Trainer.

Aligns the Stage-2 multi-target hybrid diffusion model against offline preference pairs
``(x^w, x^l)`` ranked by the worst-target bottleneck reward:
    ``R(x | {P_k}_{k=1}^K) = -max_{k in 1..K} Vina(x, P_k) + eta_1 * QED(x) - eta_2 * SA_norm(x)``
without slow online RL docking loops.
"""

from __future__ import annotations

import warnings
import os
import copy
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from lamdiff.diffusion.async_scheduler import TopologyFirstScheduler
from lamdiff.diffusion.mdlm_discrete import AbsorbingMDLM
from lamdiff.diffusion.torus_flow_matching import RiemannianTorusFlowMatching
from lamdiff.models.bi_tricouple_dit import BiTriCoupleDiT
from lamdiff.representations.tokenizer_valence import TopologyTokenizer
from lamdiff.training.ema import ExponentialMovingAverage
from lamdiff.training.losses import JointDiffusionDPOLoss, compute_minmax_barrel_reward
from lamdiff.utils.checkpoint import load_model_checkpoint, save_training_checkpoint
from lamdiff.utils.logging import DualExperimentLogger, get_logger

logger = get_logger(__name__)


@dataclass
class DPOPreferencePair:
    """Offline preference pair ``(winner x^w vs loser x^l)`` conditioned on identical targets."""

    win_tokens: Tensor
    win_torsions: Tensor
    win_torsion_mask: Tensor
    lose_tokens: Tensor
    lose_torsions: Tensor
    lose_torsion_mask: Tensor
    props: Tensor
    protein_emb: Tensor
    protein_residue_mask: Tensor
    target_active_mask: Tensor
    reward_win: float
    reward_lose: float


class DPOPairDataset(Dataset):
    """Dataset of Min-Max barrel-effect ranked preference pairs."""

    def __init__(self, pairs: Sequence[DPOPreferencePair]) -> None:
        self.pairs = list(pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        pair = self.pairs[idx]
        return {
            "win_tokens": pair.win_tokens,
            "win_torsions": pair.win_torsions,
            "win_torsion_mask": pair.win_torsion_mask,
            "lose_tokens": pair.lose_tokens,
            "lose_torsions": pair.lose_torsions,
            "lose_torsion_mask": pair.lose_torsion_mask,
            "props": pair.props,
            "protein_emb": pair.protein_emb,
            "protein_residue_mask": pair.protein_residue_mask,
            "target_active_mask": pair.target_active_mask,
            "reward_margin": torch.tensor(
                pair.reward_win - pair.reward_lose, dtype=torch.float32
            ),
        }


def build_offline_dpo_pairs(
    base_dataset: Dataset,
    num_pairs: int = 32,
    eta_qed: float = 1.5,
    eta_sa: float = 0.5,
    seed: int = 42,
    allow_synthetic_mock: bool = False,
) -> DPOPairDataset:
    """Construct synthetic mock preference pairs for unit/smoke tests ONLY.

    WARNING: This function uses ``torch.rand`` synthetic Vina placeholders rather than real
    3D docking and MUST NOT be used for production Stage 3 DPO experiments. Use
    ``build_leakfree_training_real_vina_dpo_dataset`` for real Vina-ranked DPO pairs.
    """
    if not allow_synthetic_mock:
        raise RuntimeError(
            "build_offline_dpo_pairs uses synthetic torch.rand Vina placeholders and is disabled "
            "by default to prevent accidental use in real experiments. Pass "
            "allow_synthetic_mock=True only in unit/smoke tests, or use "
            "build_leakfree_training_real_vina_dpo_dataset for real 3D Vina DPO."
        )
    # A flag that every caller can set is not a guard.  Synthetic preference pairs also
    # require an explicit environment opt-in, so a production config cannot enable them by
    # accident, and CI must announce itself.
    if os.environ.get("LAMDIFF_ALLOW_SYNTHETIC_DPO") != "1":
        raise RuntimeError(
            "Refusing to build synthetic DPO pairs: set LAMDIFF_ALLOW_SYNTHETIC_DPO=1 to "
            "confirm this is a unit/smoke test. Rewards built here come from torch.rand, "
            "not from docking, so any DPO result computed from them is not a real result."
        )
    warnings.warn(
        "build_offline_dpo_pairs: constructing SYNTHETIC preference pairs "
        "(torch.rand rewards); the resulting DPO model is for tests only.",
        RuntimeWarning,
        stacklevel=2,
    )
    gen = torch.Generator().manual_seed(seed)
    n_samples = len(base_dataset)  # type: ignore[arg-type]
    if n_samples < 2:
        raise ValueError("Need at least 2 molecules to construct DPO preference pairs.")

    sample_rewards: List[float] = []
    for i in range(n_samples):
        item = base_dataset[i]
        k_active = max(int(item["target_active_mask"].sum().item()), 2)
        qed_i = float(item["raw_props"][0].item())
        sa_i = float(item["raw_props"][1].item())
        mw_i = float(item["raw_props"][2].item())
        if mw_i >= 240.0 and qed_i >= 0.45:
            vina_vec = -8.6 - 0.6 * torch.rand(k_active, generator=gen)
        else:
            vina_vec = torch.cat(
                [
                    torch.tensor([-9.2]),
                    -5.1 - 0.4 * torch.rand(k_active - 1, generator=gen),
                ]
            )
        rew = float(
            compute_minmax_barrel_reward(vina_vec, qed_i, sa_i, eta_qed, eta_sa).item()
        )
        sample_rewards.append(rew)

    ranked_indices = sorted(range(n_samples), key=lambda i: sample_rewards[i], reverse=True)
    half = max(1, n_samples // 2)
    winners_pool = ranked_indices[:half]
    losers_pool = ranked_indices[half:]

    pairs: List[DPOPreferencePair] = []
    for idx in range(num_pairs):
        w_idx = winners_pool[idx % len(winners_pool)]
        l_idx = losers_pool[(idx * 3 + 1) % len(losers_pool)]
        win = base_dataset[w_idx]
        lose = base_dataset[l_idx]
        rw, rl = sample_rewards[w_idx], sample_rewards[l_idx]

        pairs.append(
            DPOPreferencePair(
                win_tokens=win["token_ids"],
                win_torsions=win["torsions"],
                win_torsion_mask=win["torsion_mask"],
                lose_tokens=lose["token_ids"],
                lose_torsions=lose["torsions"],
                lose_torsion_mask=lose["torsion_mask"],
                props=win["props"],
                protein_emb=win["protein_emb"],
                protein_residue_mask=win["protein_residue_mask"],
                target_active_mask=win["target_active_mask"],
                reward_win=rw,
                reward_lose=rl,
            )
        )

    return DPOPairDataset(pairs)


class DiffusionDPOTrainer:
    """Offline Stage 3 Diffusion-DPO trainer aligning policy network against frozen Stage 2 reference."""

    def __init__(
        self,
        policy_model: BiTriCoupleDiT,
        tokenizer: TopologyTokenizer,
        ref_model: Optional[BiTriCoupleDiT] = None,
        ref_ckpt: Optional[str | Path] = None,
        beta_dpo: float = 2.5,
        torus_weight: float = 0.5,
        lr: float = 5.0e-5,
        weight_decay: float = 1.0e-3,
        grad_accum_steps: int = 1,
        max_grad_norm: float = 1.0,
        bf16: bool = True,
        ema_decay: float = 0.999,
        log_dir: str | Path = "./logs/stage3_dpo",
        ckpt_dir: str | Path = "./checkpoints/stage3_dpo",
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = policy_model.to(self.device)

        if ref_ckpt is not None and Path(ref_ckpt).exists():
            load_model_checkpoint(self.policy, ref_ckpt, device=self.device, prefer_ema=True)
            logger.info("[stage3_dpo] Loaded reference & policy weights from %s", ref_ckpt)

        self.policy.esmc_adapter.cond_dropout = 0.0
        self.policy.prop_conditioner.cond_dropout = 0.0
        for mod in self.policy.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.p = 0.0
            if hasattr(mod, "dropout") and isinstance(getattr(mod, "dropout"), float):
                setattr(mod, "dropout", 0.0)

        self.ref = copy.deepcopy(self.policy) if ref_model is None else ref_model.to(self.device)
        self.ref.eval()
        for param in self.ref.parameters():
            param.requires_grad_(False)

        self.tokenizer = tokenizer
        self.scheduler = TopologyFirstScheduler()
        self.mdlm = AbsorbingMDLM(tokenizer)
        self.torus_fm = RiemannianTorusFlowMatching()
        self.dpo_loss = JointDiffusionDPOLoss(
            mdlm=self.mdlm, beta_dpo=beta_dpo, torus_weight=torus_weight
        )

        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.max_grad_norm = max_grad_norm
        self.use_bf16 = bool(bf16) and (
            self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
        self.ema = ExponentialMovingAverage(self.policy, decay=ema_decay)

        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.logger = DualExperimentLogger(
            log_dir=log_dir,
            experiment_name="stage3_minmax_dpo",
            config={
                "beta_dpo": beta_dpo,
                "torus_weight": torus_weight,
                "lr": lr,
                "bf16": self.use_bf16,
            },
        )
        self.global_step = 0

    def _autocast_ctx(self):
        if self.use_bf16:
            return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
        return nullcontext()

    def train_epochs(self, dataloader: DataLoader, epochs: int = 1) -> List[Dict[str, float]]:
        """Run offline Min-Max Diffusion-DPO alignment epochs."""
        self.policy.train()
        summaries: List[Dict[str, float]] = []

        for ep in range(1, epochs + 1):
            sum_loss, sum_margin, sum_acc = 0.0, 0.0, 0.0
            n_batches = 0
            self.optimizer.zero_grad(set_to_none=True)

            for b_idx, batch in enumerate(dataloader):
                z_w = batch["win_tokens"].to(self.device)
                tau_w = batch["win_torsions"].to(self.device)
                tmask_w = batch["win_torsion_mask"].to(self.device)

                z_l = batch["lose_tokens"].to(self.device)
                tau_l = batch["lose_torsions"].to(self.device)
                tmask_l = batch["lose_torsion_mask"].to(self.device)

                props = batch["props"].to(self.device)
                prot_emb = batch["protein_emb"].to(self.device)
                prot_mask = batch["protein_residue_mask"].to(self.device)
                tgt_active = batch["target_active_mask"].to(self.device)

                bsz = z_w.shape[0]
                t = torch.rand(bsz, device=self.device).clamp(0.05, 0.95)
                sched = self.scheduler.evaluate(t)

                zt_w, _ = self.mdlm.q_sample(z_w, sched.alpha_topo)
                taut_w, vt_w, _ = self.torus_fm.sample_noisy_interpolant(tau_w, sched.alpha_geom)

                zt_l, _ = self.mdlm.q_sample(z_l, sched.alpha_topo)
                taut_l, vt_l, _ = self.torus_fm.sample_noisy_interpolant(tau_l, sched.alpha_geom)

                with torch.no_grad(), self._autocast_ctx():
                    ref_cache = self.ref.build_target_cache(prot_emb, prot_mask, tgt_active)
                    ref_log_w, ref_v_w = self.ref(
                        z_topo=zt_w,
                        tau_t=taut_w,
                        t=t,
                        alpha_topo=sched.alpha_topo,
                        alpha_geom=sched.alpha_geom,
                        props=props,
                        target_cache=ref_cache,
                    )
                    ref_log_l, ref_v_l = self.ref(
                        z_topo=zt_l,
                        tau_t=taut_l,
                        t=t,
                        alpha_topo=sched.alpha_topo,
                        alpha_geom=sched.alpha_geom,
                        props=props,
                        target_cache=ref_cache,
                    )
                    ref_err_w = self.dpo_loss.per_sample_energy(
                        ref_log_w.float(), ref_v_w.float(), z_w, zt_w, vt_w, tmask_w, tgt_active
                    )
                    ref_err_l = self.dpo_loss.per_sample_energy(
                        ref_log_l.float(), ref_v_l.float(), z_l, zt_l, vt_l, tmask_l, tgt_active
                    )

                with self._autocast_ctx():
                    pol_log_w, pol_v_w = self.policy(
                        z_topo=zt_w,
                        tau_t=taut_w,
                        t=t,
                        alpha_topo=sched.alpha_topo,
                        alpha_geom=sched.alpha_geom,
                        protein_emb=prot_emb,
                        protein_residue_mask=prot_mask,
                        target_active_mask=tgt_active,
                        props=props,
                    )
                    pol_log_l, pol_v_l = self.policy(
                        z_topo=zt_l,
                        tau_t=taut_l,
                        t=t,
                        alpha_topo=sched.alpha_topo,
                        alpha_geom=sched.alpha_geom,
                        protein_emb=prot_emb,
                        protein_residue_mask=prot_mask,
                        target_active_mask=tgt_active,
                        props=props,
                    )
                    pol_err_w = self.dpo_loss.per_sample_energy(
                        pol_log_w.float(), pol_v_w.float(), z_w, zt_w, vt_w, tmask_w, tgt_active
                    )
                    pol_err_l = self.dpo_loss.per_sample_energy(
                        pol_log_l.float(), pol_v_l.float(), z_l, zt_l, vt_l, tmask_l, tgt_active
                    )
                    out = self.dpo_loss(pol_err_w, ref_err_w, pol_err_l, ref_err_l)
                    scaled = out["loss"] / self.grad_accum_steps

                scaled.backward()
                is_step = ((b_idx + 1) % self.grad_accum_steps == 0) or (
                    (b_idx + 1) == len(dataloader)
                )
                if is_step:
                    torch.nn.utils.clip_grad_norm_(
                        self.policy.parameters(), self.max_grad_norm
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.ema.update(self.policy)
                    self.global_step += 1

                sum_loss += float(out["loss"].item())
                sum_margin += float(out["margin"].item())
                sum_acc += float(out["pref_acc"].item())
                n_batches += 1

            denom = max(n_batches, 1)
            row = {
                "epoch": ep,
                "global_step": self.global_step,
                "dpo_loss": round(sum_loss / denom, 5),
                "dpo_margin": round(sum_margin / denom, 5),
                "dpo_pref_acc": round(sum_acc / denom, 4),
            }
            self.logger.log(row)
            summaries.append(row)
            logger.info(
                "[stage3_dpo] Epoch %02d/%02d (step=%d) | loss=%.4f | margin=%.4f | pref_acc=%.3f",
                ep,
                epochs,
                self.global_step,
                row["dpo_loss"],
                row["dpo_margin"],
                row["dpo_pref_acc"],
            )

        self.save_checkpoint(self.ckpt_dir / "best.pt")
        self.logger.close()
        return summaries

    def save_checkpoint(self, path: str | Path) -> Path:
        return save_training_checkpoint(
            path=path,
            model=self.policy,
            stage="stage3_dpo",
            global_step=self.global_step,
            ema_state_dict=self.ema.state_dict(),
        )
