"""Output prediction heads for discrete molecular topology and multi-target 3D torsion velocities."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from lamdiff.representations.so2_manifold import torus_fourier_embed


class TopologyHead(nn.Module):
    """adaLN-modulated vocabulary projection head for discrete MDLM denoising."""

    def __init__(self, hidden_dim: int, vocab_size: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.ada_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )
        nn.init.zeros_(self.ada_mod[-1].weight)
        nn.init.zeros_(self.ada_mod[-1].bias)
        self.proj = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x_topo: Tensor, cond_vec: Tensor) -> Tensor:
        shift, scale = self.ada_mod(cond_vec).chunk(2, dim=-1)
        h = self.norm(x_topo) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.proj(h)


class MultiTargetTorsionHead(nn.Module):
    """Target-permutation-equivariant velocity head predicting ``K`` flexible torsion fields."""

    def __init__(
        self,
        hidden_dim: int = 256,
        max_torsions: int = 16,
        num_fourier_freqs: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_torsions = max_torsions
        self.num_fourier_freqs = num_fourier_freqs
        angle_feat_dim = 2 * num_fourier_freqs

        self.torsion_queries = nn.Parameter(torch.randn(max_torsions, hidden_dim) * 0.02)
        self.topo_cross_q = nn.Linear(hidden_dim, hidden_dim)
        self.topo_cross_kv = nn.Linear(hidden_dim, 2 * hidden_dim)

        self.angle_encoder = nn.Sequential(
            nn.Linear(angle_feat_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.target_cond_proj = nn.Linear(hidden_dim, hidden_dim)
        self.time_cond_proj = nn.Linear(hidden_dim, hidden_dim)

        self.anchor_head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )

        self.velocity_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3 + 2),
            nn.Linear(hidden_dim * 3 + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        x_topo: Tensor,
        tau_t: Tensor,
        h_target_pooled: Tensor,
        cond_vec: Tensor,
    ) -> Tensor:
        """Predict target-specific tangent velocity ``v_theta`` of shape ``[B, K, M_tor]``."""
        bsz, num_targets, num_torsions = tau_t.shape
        if num_torsions > self.max_torsions:
            raise ValueError(
                f"num_torsions {num_torsions} exceeds max_torsions {self.max_torsions}"
            )

        slot_emb = self.torsion_queries[:num_torsions].unsqueeze(0)
        q = self.topo_cross_q(slot_emb).expand(bsz, -1, -1)
        k_topo, v_topo = self.topo_cross_kv(x_topo).chunk(2, dim=-1)
        attn = torch.softmax(
            torch.matmul(q, k_topo.transpose(-2, -1)) / (self.hidden_dim ** 0.5), dim=-1
        )
        bond_topo_feat = torch.matmul(attn, v_topo) + slot_emb
        bond_topo_expanded = bond_topo_feat.unsqueeze(1).expand(
            bsz, num_targets, num_torsions, -1
        )

        ang_periodic = torus_fourier_embed(tau_t, num_frequencies=self.num_fourier_freqs)
        ang_feat = self.angle_encoder(ang_periodic)

        tgt_ctx = (
            self.target_cond_proj(h_target_pooled).unsqueeze(2)
            + self.time_cond_proj(cond_vec).view(bsz, 1, 1, -1)
        ).expand(bsz, num_targets, num_torsions, -1)

        sc_hat = self.anchor_head(torch.cat([bond_topo_expanded, tgt_ctx], dim=-1))
        sin_hat, cos_hat = sc_hat.unbind(dim=-1)
        sin_t = torch.sin(tau_t)
        cos_t = torch.cos(tau_t)
        trig_sin_diff = sin_hat * cos_t - cos_hat * sin_t
        trig_cos_diff = cos_hat * cos_t + sin_hat * sin_t
        trig_pair = torch.stack([trig_sin_diff, trig_cos_diff], dim=-1)

        fused = torch.cat([bond_topo_expanded, ang_feat, tgt_ctx, trig_pair], dim=-1)
        velocity = self.velocity_mlp(fused).squeeze(-1) + trig_sin_diff
        return velocity
