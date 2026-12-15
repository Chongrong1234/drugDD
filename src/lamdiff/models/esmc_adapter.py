"""Frozen ESM-C sequence embedding adapter with intra-protein positional encoding
and independent per-target Condition Dropout.

Guardrail 1 Compliance:
Accepts ONLY residue-level 1D protein sequence embeddings ``[B, K, L_p, d_esmc]``.
Applies positional encoding strictly along intra-protein residue index ``l in 0..L_p-1``,
with ZERO cross-target ordering index encoding on ``k in 0..K-1``.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor


def build_sinusoidal_1d_pe(
    length: int, dim: int, device: torch.device, dtype: torch.dtype
) -> Tensor:
    """Standard 1D intra-sequence sinusoidal positional encoding ``[length, dim]``."""
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    half = dim // 2
    div = torch.exp(
        torch.arange(half, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(half, 1))
    )
    pe = torch.zeros(length, dim, device=device, dtype=torch.float32)
    pe[:, 0 : 2 * half : 2] = torch.sin(pos * div)
    pe[:, 1 : 2 * half : 2] = torch.cos(pos * div)
    return pe.to(dtype)


class ESMCAdapter(nn.Module):
    """Lightweight LayerNorm + SiLU adapter projecting ESM-C embeddings to ``hidden_dim``."""

    def __init__(
        self,
        esmc_dim: int = 960,
        hidden_dim: int = 256,
        cond_dropout: float = 0.15,
        joint_drop_prob: float = 0.15,
    ) -> None:
        super().__init__()
        self.esmc_dim = esmc_dim
        self.hidden_dim = hidden_dim
        self.cond_dropout = cond_dropout
        self.joint_drop_prob = joint_drop_prob

        self.proj = nn.Sequential(
            nn.LayerNorm(esmc_dim),
            nn.Linear(esmc_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.null_target_emb = nn.Parameter(torch.zeros(hidden_dim))
        nn.init.normal_(self.null_target_emb, std=0.02)

    def forward(
        self,
        protein_emb: Tensor,
        protein_residue_mask: Optional[Tensor] = None,
        target_active_mask: Optional[Tensor] = None,
        force_drop_all: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Project residue-level ESM-C tensors with independent target Condition Dropout."""
        bsz, num_targets, seq_len, _ = protein_emb.shape
        device = protein_emb.device

        if protein_residue_mask is None:
            protein_residue_mask = torch.ones(
                (bsz, num_targets, seq_len), dtype=torch.bool, device=device
            )
        else:
            protein_residue_mask = protein_residue_mask.to(dtype=torch.bool, device=device)

        if target_active_mask is None:
            target_active_mask = torch.ones((bsz, num_targets), dtype=torch.bool, device=device)
        else:
            target_active_mask = target_active_mask.to(dtype=torch.bool, device=device)

        if force_drop_all:
            eff_target_mask = torch.zeros((bsz, num_targets), dtype=torch.bool, device=device)
        elif self.training and self.cond_dropout > 0.0:
            # Joint all-target dropout ensures the unconditional CFG branch is well-trained
            # even for K >= 2 (independent dropout alone only hits all-null with prob p^K).
            keep_indep = torch.rand((bsz, num_targets), device=device) >= self.cond_dropout
            if self.joint_drop_prob > 0.0:
                keep_joint = (
                    torch.rand((bsz, 1), device=device) >= self.joint_drop_prob
                ).expand(bsz, num_targets)
                eff_target_mask = target_active_mask & keep_indep & keep_joint
            else:
                eff_target_mask = target_active_mask & keep_indep
        else:
            eff_target_mask = target_active_mask

        projected = self.proj(protein_emb.to(self.null_target_emb.dtype))
        intra_pe = build_sinusoidal_1d_pe(
            seq_len, self.hidden_dim, device=device, dtype=projected.dtype
        )
        projected = projected + intra_pe.view(1, 1, seq_len, self.hidden_dim)

        null_tok = self.null_target_emb.view(1, 1, 1, self.hidden_dim).expand_as(projected)
        use_real = eff_target_mask.unsqueeze(-1) & protein_residue_mask
        h_targets = torch.where(use_real.unsqueeze(-1), projected, null_tok)

        null_anchor_mask = torch.zeros_like(protein_residue_mask)
        null_anchor_mask[:, :, 0] = True
        eff_residue_mask = torch.where(
            eff_target_mask.unsqueeze(-1), protein_residue_mask, null_anchor_mask
        )
        empty_rows = ~eff_residue_mask.any(dim=-1, keepdim=True)
        eff_residue_mask = torch.where(empty_rows, null_anchor_mask, eff_residue_mask)

        mask_f = eff_residue_mask.unsqueeze(-1).to(h_targets.dtype)
        h_pooled = (h_targets * mask_f).sum(dim=2) / mask_f.sum(dim=2).clamp_min(1.0)
        return h_targets, h_pooled, eff_residue_mask, eff_target_mask
