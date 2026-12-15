"""Stage 1 (GEOM-Drugs Chemical Prior) & Stage 2 (MTD2025 Multi-Target Conditioning) Trainer.

Supports:
- bf16 automatic mixed precision
- Gradient accumulation & max-norm clipping
- Exponential Moving Average (EMA) shadow weights & cross-stage checkpoint loading
- Dual CSV + optional offline WandB experiment logging
- ``torch.compile`` / DDP readiness
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn

from lamdiff.diffusion.async_scheduler import TopologyFirstScheduler
from lamdiff.diffusion.mdlm_discrete import AbsorbingMDLM
from lamdiff.diffusion.torus_flow_matching import RiemannianTorusFlowMatching
from lamdiff.models.bi_tricouple_dit import BiTriCoupleDiT
from lamdiff.representations.tokenizer_valence import TopologyTokenizer
from lamdiff.training.ema import ExponentialMovingAverage
from lamdiff.training.losses import Stage1And2Loss
from lamdiff.utils.checkpoint import load_model_checkpoint, save_training_checkpoint
from lamdiff.utils.logging import DualExperimentLogger, get_logger

logger = get_logger(__name__)


class Stage12Trainer:
    """Unified trainer for Stage 1 (unconditional 3D chemical prior) and Stage 2 (multi-target)."""

    def __init__(
        self,
        model: BiTriCoupleDiT,
        tokenizer: TopologyTokenizer,
        stage: str = "stage2_mtd2025",
        lr: float = 2.0e-4,
        weight_decay: float = 1.0e-2,
        grad_accum_steps: int = 1,
        max_grad_norm: float = 1.0,
        bf16: bool = True,
        ema_decay: float = 0.999,
        lambda_mdlm: float = 1.0,
        lambda_torus: float = 1.0,
        lambda_clash: float = 0.2,
        pretrained_ckpt: Optional[str | Path] = None,
        log_dir: str | Path = "./logs/stage2",
        ckpt_dir: str | Path = "./checkpoints/stage2",
        device: Optional[torch.device] = None,
        use_compile: bool = False,
        scheduler: Optional[TopologyFirstScheduler] = None,
        joint_uncond_drop_prob: float = 0.10,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.stage = stage
        self.is_stage1_uncond = stage == "stage1_geom"
        self.joint_uncond_drop_prob = float(joint_uncond_drop_prob)
        self.model = model.to(self.device)

        if pretrained_ckpt is not None and Path(pretrained_ckpt).exists():
            load_model_checkpoint(self.model, pretrained_ckpt, device=self.device, prefer_ema=True)
            logger.info("[%s] Initialized model from checkpoint: %s", self.stage, pretrained_ckpt)

        self.exec_model: nn.Module = torch.compile(self.model) if use_compile else self.model

        self.tokenizer = tokenizer
        self.scheduler = scheduler or TopologyFirstScheduler()
        self.mdlm = AbsorbingMDLM(tokenizer)
        self.torus_fm = RiemannianTorusFlowMatching()
        self.criterion = Stage1And2Loss(
            mdlm=self.mdlm,
            torus_fm=self.torus_fm,
            lambda_mdlm=lambda_mdlm,
            lambda_torus=lambda_torus,
            lambda_clash=lambda_clash,
        )

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.max_grad_norm = max_grad_norm
        self.use_bf16 = bool(bf16) and (
            self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
        self.ema = ExponentialMovingAverage(self.model, decay=ema_decay)

        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.logger = DualExperimentLogger(
            log_dir=log_dir,
            experiment_name=stage,
            config={
                "stage": stage,
                "lr": lr,
                "grad_accum_steps": self.grad_accum_steps,
                "bf16": self.use_bf16,
                "ema_decay": ema_decay,
                "params": self.model.count_trainable_parameters(),
            },
        )
        self.global_step = 0

    def _autocast_ctx(self):
        if self.use_bf16:
            return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
        return nullcontext()

    def train_epochs(
        self,
        dataloader: Iterable[Dict[str, torch.Tensor]],
        epochs: int = 1,
        use_cosine_lr: bool = True,
    ) -> List[Dict[str, float]]:
        """Run ``epochs`` training passes over ``dataloader`` and checkpoint the best epoch."""
        self.model.train()
        epoch_summaries: List[Dict[str, float]] = []
        best_loss = float("inf")
        num_loader_steps = len(dataloader) if hasattr(dataloader, "__len__") else 1
        total_opt_steps = max(1, (num_loader_steps // self.grad_accum_steps) * max(epochs, 1))
        lr_sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=total_opt_steps,
                eta_min=self.optimizer.param_groups[0]["lr"] * 0.05,
            )
            if use_cosine_lr and total_opt_steps > 4
            else None
        )

        for ep in range(1, epochs + 1):
            sum_total, sum_mdlm, sum_torus, sum_clash = 0.0, 0.0, 0.0, 0.0
            num_batches = 0
            self.optimizer.zero_grad(set_to_none=True)

            for b_idx, batch in enumerate(dataloader):
                z_0 = batch["token_ids"].to(self.device)
                tau_0 = batch["torsions"].to(self.device)
                tor_mask = batch["torsion_mask"].to(self.device)
                props = batch["props"].to(self.device)
                prot_emb = batch["protein_emb"].to(self.device)
                prot_mask = batch["protein_residue_mask"].to(self.device)
                tgt_active = batch["target_active_mask"].to(self.device)

                bsz = z_0.shape[0]
                t = torch.rand(bsz, device=self.device).clamp(0.02, 0.98)
                sched = self.scheduler.evaluate(t)

                z_t, _ = self.mdlm.q_sample(z_0, sched.alpha_topo)
                tau_t, v_target, _ = self.torus_fm.sample_noisy_interpolant(
                    tau_0, sched.alpha_geom
                )

                force_drop_both = self.is_stage1_uncond or (
                    self.joint_uncond_drop_prob > 0.0
                    and self.model.esmc_adapter.cond_dropout > 0.0
                    and float(torch.rand((), device="cpu").item()) < self.joint_uncond_drop_prob
                )

                with self._autocast_ctx():
                    logits_topo, v_pred = self.exec_model(
                        z_topo=z_t,
                        tau_t=tau_t,
                        t=t,
                        alpha_topo=sched.alpha_topo,
                        alpha_geom=sched.alpha_geom,
                        protein_emb=prot_emb,
                        protein_residue_mask=prot_mask,
                        target_active_mask=tgt_active,
                        props=props,
                        force_drop_targets=force_drop_both,
                        force_drop_props=force_drop_both,
                    )
                    loss_out = self.criterion(
                        logits_topo=logits_topo.float(),
                        v_pred=v_pred.float(),
                        z_0=z_0,
                        z_t=z_t,
                        tau_t=tau_t,
                        v_target=v_target,
                        torsion_mask=tor_mask,
                        target_active_mask=None if self.is_stage1_uncond else tgt_active,
                        sched=sched,
                    )
                    scaled_loss = loss_out.total / self.grad_accum_steps

                scaled_loss.backward()

                is_step = ((b_idx + 1) % self.grad_accum_steps == 0) or (
                    (b_idx + 1) == num_loader_steps
                )
                if is_step:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                    self.optimizer.step()
                    if lr_sched is not None:
                        lr_sched.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.ema.update(self.model)
                    self.global_step += 1

                sum_total += float(loss_out.total.item())
                sum_mdlm += float(loss_out.mdlm.item())
                sum_torus += float(loss_out.torus_fm.item())
                sum_clash += float(loss_out.steric_clash.item())
                num_batches += 1

            denom = max(num_batches, 1)
            row = {
                "epoch": ep,
                "global_step": self.global_step,
                "loss_total": round(sum_total / denom, 5),
                "loss_mdlm": round(sum_mdlm / denom, 5),
                "loss_torus_fm": round(sum_torus / denom, 5),
                "loss_steric_clash": round(sum_clash / denom, 5),
            }
            self.logger.log(row)
            epoch_summaries.append(row)
            logger.info(
                "[%s] Epoch %02d/%02d (step=%d) | loss_total=%.4f | mdlm=%.4f | torus_fm=%.4f | clash=%.4f",
                self.stage,
                ep,
                epochs,
                self.global_step,
                row["loss_total"],
                row["loss_mdlm"],
                row["loss_torus_fm"],
                row["loss_steric_clash"],
            )

            if row["loss_total"] <= best_loss:
                best_loss = row["loss_total"]
                self.save_checkpoint(self.ckpt_dir / "best.pt")

        self.logger.close()
        return epoch_summaries

    def save_checkpoint(self, path: str | Path) -> Path:
        """Persist current model parameters and EMA shadow weights."""
        return save_training_checkpoint(
            path=path,
            model=self.model,
            stage=self.stage,
            global_step=self.global_step,
            ema_state_dict=self.ema.state_dict(),
        )
