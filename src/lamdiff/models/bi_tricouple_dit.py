"""Permutation-Invariant Bidirectional Tri-Coupled Diffusion Transformer (Bi-TriCouple-DiT).

Key Architectural Guarantees:
1. Strict Target Permutation Invariance / Equivariance (< 1e-6 numerical tolerance):
   - RoPE is applied strictly inside the ligand token sequence (0..L_mol-1) and intra-protein
     positional encoding strictly inside each individual protein (0..L_p-1).
   - ZERO positional encoding across target index k in {1..K}.
   - Cross-target reductions in Set-Bottleneck Coupling and Conflict-Aware Gated Fusion use
     float64 accumulation to eliminate IEEE-754 float32 summation order drift.
2. Bi-TriCoupleBlock Three-Way Interaction:
   - Step A: Bidirectional Ligand Multi-Head Self-Attention with RoPE.
   - Step B: Set-Bottleneck Target Coupling with M=32 learnable inducing queries (O(K*L*M)).
   - Step C: Conflict-Aware Gated Target-Ligand Cross-Attention.
3. TargetContextCache:
   - Precomputes static ESMCAdapter, Set-Bottleneck shared motifs, and per-target Cross-Attn K/V
     matrices ONCE across all reverse diffusion timesteps for sub-second (<1.0 s/mol) inference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from lamdiff.models.esmc_adapter import ESMCAdapter
from lamdiff.models.heads import MultiTargetTorsionHead, TopologyHead
from lamdiff.representations.property_conditioner import MultiTaskConditioner
from lamdiff.representations.so2_manifold import torus_fourier_embed


@dataclass
class LayerTargetCache:
    """Cached static target-side projections for a single ``BiTriCoupleBlock``."""

    shared_kv: Tuple[Tensor, Tensor]
    per_target_kv: Tuple[Tensor, Tensor]


@dataclass
class TargetContextCache:
    """Full target-side cache reusable across all reverse diffusion timesteps."""

    h_targets: Tensor
    h_target_pooled: Tensor
    eff_residue_mask: Tensor
    eff_target_mask: Tensor
    layers: List[LayerTargetCache]


class RotaryEmbedding(nn.Module):
    """1D Rotary Positional Embedding (RoPE) applied strictly within single sequences."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, q: Tensor, k: Tensor) -> Tuple[Tensor, Tensor]:
        """Apply RoPE to ``q, k`` of shape ``[..., L, head_dim]``."""
        seq_len = q.shape[-2]
        t = torch.arange(seq_len, device=q.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        cos = torch.cos(freqs).to(q.dtype)
        sin = torch.sin(freqs).to(q.dtype)

        def _rotate(x: Tensor) -> Tensor:
            x1 = x[..., 0::2]
            x2 = x[..., 1::2]
            rx1 = x1 * cos - x2 * sin
            rx2 = x1 * sin + x2 * cos
            return torch.stack([rx1, rx2], dim=-1).flatten(-2)

        return _rotate(q), _rotate(k)


class SinusoidalTimeEmbedder(nn.Module):
    """Continuous diffusion time + dual async SNR ``(t, alpha_topo, alpha_geom)`` embedder."""

    def __init__(self, hidden_dim: int, freq_dim: int = 64) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def _sinusoidal(self, scalar: Tensor) -> Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=scalar.device, dtype=torch.float32)
            / max(half, 1)
        )
        args = scalar.float().unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, t: Tensor, alpha_topo: Tensor, alpha_geom: Tensor) -> Tensor:
        feat = torch.cat(
            [
                self._sinusoidal(t),
                self._sinusoidal(alpha_topo),
                self._sinusoidal(alpha_geom),
            ],
            dim=-1,
        )
        return self.mlp(feat)


class LigandBiSelfAttention(nn.Module):
    """Step A: Global bidirectional ligand self-attention with intra-ligand RoPE."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.rope = RotaryEmbedding(self.head_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = dropout

    def forward(self, x: Tensor, causal_mask: bool = False) -> Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = self.rope(q, k)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=causal_mask,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.proj(out)


class SetBottleneckTargetCoupling(nn.Module):
    """Step B: Symmetric Set-Bottleneck Target Coupling with ``M`` learnable inducing queries."""

    def __init__(self, hidden_dim: int, num_heads: int, num_inducing: int = 32) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.num_inducing = num_inducing

        self.inducing_queries = nn.Parameter(torch.randn(num_inducing, hidden_dim) * 0.02)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.kv_proj = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.out_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, h_targets: Tensor, eff_residue_mask: Tensor) -> Tensor:
        """Compute permutation-invariant shared pharmacophore bottleneck ``Z_shared [B, M, D]``."""
        bsz, num_targets, res_len, dim = h_targets.shape
        q = self.q_proj(self.inducing_queries).view(
            1, self.num_inducing, self.num_heads, self.head_dim
        )
        q = q.transpose(1, 2).expand(bsz, -1, -1, -1)

        kv = self.kv_proj(h_targets).view(
            bsz, num_targets, res_len, 2, self.num_heads, self.head_dim
        )
        k_t, v_t = kv.unbind(dim=3)
        k_t = k_t.permute(0, 1, 3, 2, 4)
        v_t = v_t.permute(0, 1, 3, 2, 4)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q.unsqueeze(1), k_t.transpose(-2, -1)) * scale
        valid_mask = eff_residue_mask.view(bsz, num_targets, 1, 1, res_len)
        neg_inf = torch.finfo(scores.dtype).min / 2.0
        scores = scores.masked_fill(~valid_mask, neg_inf)

        max_score = scores.amax(dim=(1, 4), keepdim=True)
        exp_scores_32 = torch.exp((scores - max_score).float()) * valid_mask.float()

        per_target_denom = exp_scores_32.sum(dim=-1)
        per_target_numer = torch.matmul(exp_scores_32, v_t.float())

        total_denom = (
            per_target_denom.to(torch.float64).sum(dim=1).unsqueeze(-1).clamp_min(1e-12)
        )
        total_numer = per_target_numer.to(torch.float64).sum(dim=1)
        pooled = (total_numer / total_denom).to(h_targets.dtype)

        z_shared = pooled.transpose(1, 2).contiguous().view(bsz, self.num_inducing, dim)
        return self.out_mlp(z_shared)


class ConflictAwareGatedCrossAttention(nn.Module):
    """Step C: Conflict-Aware Gated Target-Ligand Cross-Attention."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        fusion_mode: Literal["conflict_gate", "mean"] = "conflict_gate",
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.fusion_mode = fusion_mode

        self.shared_q = nn.Linear(hidden_dim, hidden_dim)
        self.shared_kv = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.shared_out = nn.Linear(hidden_dim, hidden_dim)

        self.target_q = nn.Linear(hidden_dim, hidden_dim)
        self.target_kv = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.target_delta_proj = nn.Linear(hidden_dim, hidden_dim)

        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def precompute_kv(
        self,
        z_shared: Tensor,
        h_targets: Tensor,
    ) -> Tuple[Tuple[Tensor, Tensor], Tuple[Tensor, Tensor]]:
        """Precompute static K/V projections for shared bottleneck and per-target residues."""
        bsz, num_inducing, _ = z_shared.shape
        skv = self.shared_kv(z_shared).view(bsz, num_inducing, 2, self.num_heads, self.head_dim)
        sk, sv = skv.unbind(dim=2)
        shared_kv = (sk.transpose(1, 2), sv.transpose(1, 2))

        _, num_targets, res_len, _ = h_targets.shape
        tkv = self.target_kv(h_targets).view(
            bsz, num_targets, res_len, 2, self.num_heads, self.head_dim
        )
        tk, tv = tkv.unbind(dim=3)
        per_target_kv = (tk.permute(0, 1, 3, 2, 4), tv.permute(0, 1, 3, 2, 4))
        return shared_kv, per_target_kv

    def forward(
        self,
        x: Tensor,
        cond_vec: Tensor,
        eff_residue_mask: Tensor,
        eff_target_mask: Tensor,
        shared_kv: Tuple[Tensor, Tensor],
        per_target_kv: Tuple[Tensor, Tensor],
    ) -> Tensor:
        bsz, mol_len, dim = x.shape
        num_targets, res_len = eff_residue_mask.shape[1], eff_residue_mask.shape[2]

        sq = self.shared_q(x).view(bsz, mol_len, self.num_heads, self.head_dim).transpose(1, 2)
        sk, sv = shared_kv
        shared_ctx = F.scaled_dot_product_attention(sq, sk, sv)
        shared_ctx = self.shared_out(
            shared_ctx.transpose(1, 2).contiguous().view(bsz, mol_len, dim)
        )

        tq = (
            self.target_q(x)
            .view(bsz, 1, mol_len, self.num_heads, self.head_dim)
            .transpose(2, 3)
        )
        tk, tv = per_target_kv
        scale = 1.0 / math.sqrt(self.head_dim)
        attn_scores = torch.matmul(tq, tk.transpose(-2, -1)) * scale
        res_mask = eff_residue_mask.view(bsz, num_targets, 1, 1, res_len)
        neg_inf = torch.finfo(attn_scores.dtype).min / 2.0
        attn_scores = attn_scores.masked_fill(~res_mask, neg_inf)
        attn_probs = torch.softmax(attn_scores, dim=-1)
        delta_x = torch.matmul(attn_probs, tv)
        delta_x = delta_x.transpose(2, 3).contiguous().view(bsz, num_targets, mol_len, dim)
        delta_x = self.target_delta_proj(delta_x)

        has_active = eff_target_mask.any(dim=1, keepdim=True)
        valid_k = torch.where(has_active, eff_target_mask, torch.ones_like(eff_target_mask))

        if self.fusion_mode == "mean":
            w64 = valid_k.to(torch.float64).view(bsz, num_targets, 1, 1)
            denom64 = w64.sum(dim=1).clamp_min(1.0)
            agg_delta = ((delta_x.to(torch.float64) * w64).sum(dim=1) / denom64).to(x.dtype)
        else:
            x_exp = x.unsqueeze(1).expand(bsz, num_targets, mol_len, dim)
            e_exp = cond_vec.view(bsz, 1, 1, dim).expand(bsz, num_targets, mol_len, dim)
            gate_in = torch.cat([x_exp, delta_x, e_exp], dim=-1)
            gate_logits = self.gate_mlp(gate_in).squeeze(-1)
            k_mask = valid_k.unsqueeze(-1)
            gate_logits = gate_logits.masked_fill(~k_mask, neg_inf)

            max_g = gate_logits.amax(dim=1, keepdim=True)
            exp_g64 = torch.exp((gate_logits - max_g).to(torch.float64)) * k_mask.to(torch.float64)
            denom64 = exp_g64.sum(dim=1, keepdim=True).clamp_min(1e-12)
            gates64 = (exp_g64 / denom64).unsqueeze(-1)
            agg_delta = (gates64 * delta_x.to(torch.float64)).sum(dim=1).to(x.dtype)

        return self.out_proj(shared_ctx + agg_delta)


class BiTriCoupleBlock(nn.Module):
    """Single DiT block with adaLN-Zero modulation and Tri-Coupled bidirectional interaction."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_inducing_queries: int = 32,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        fusion_mode: Literal["conflict_gate", "mean"] = "conflict_gate",
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = LigandBiSelfAttention(hidden_dim, num_heads, dropout=dropout)

        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.set_bottleneck = SetBottleneckTargetCoupling(
            hidden_dim, num_heads, num_inducing=num_inducing_queries
        )
        self.cross_couple = ConflictAwareGatedCrossAttention(
            hidden_dim, num_heads, fusion_mode=fusion_mode
        )

        self.norm3 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_dim),
        )

        self.ada_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 9 * hidden_dim),
        )
        nn.init.zeros_(self.ada_modulation[-1].weight)
        nn.init.zeros_(self.ada_modulation[-1].bias)

    @staticmethod
    def _modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
        return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def build_layer_cache(self, h_targets: Tensor, eff_residue_mask: Tensor) -> LayerTargetCache:
        z_shared = self.set_bottleneck(h_targets, eff_residue_mask)
        shared_kv, per_target_kv = self.cross_couple.precompute_kv(z_shared, h_targets)
        return LayerTargetCache(shared_kv=shared_kv, per_target_kv=per_target_kv)

    def forward(
        self,
        x: Tensor,
        cond_vec: Tensor,
        h_targets: Tensor,
        eff_residue_mask: Tensor,
        eff_target_mask: Tensor,
        layer_cache: Optional[LayerTargetCache] = None,
        causal_mask: bool = False,
    ) -> Tensor:
        g1, b1, a1, g2, b2, a2, g3, b3, a3 = self.ada_modulation(cond_vec).chunk(9, dim=-1)

        h1 = self._modulate(self.norm1(x), b1, g1)
        x = x + a1.unsqueeze(1) * self.self_attn(h1, causal_mask=causal_mask)

        cache = layer_cache if layer_cache is not None else self.build_layer_cache(h_targets, eff_residue_mask)
        h2 = self._modulate(self.norm2(x), b2, g2)
        x = x + a2.unsqueeze(1) * self.cross_couple(
            h2,
            cond_vec=cond_vec,
            eff_residue_mask=eff_residue_mask,
            eff_target_mask=eff_target_mask,
            shared_kv=cache.shared_kv,
            per_target_kv=cache.per_target_kv,
        )

        h3 = self._modulate(self.norm3(x), b3, g3)
        x = x + a3.unsqueeze(1) * self.ffn(h3)
        return x


class BiTriCoupleDiT(nn.Module):
    """Full LaMDiff Bidirectional Hybrid Discrete-Continuous Diffusion Backbone."""

    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int = 256,
        num_layers: int = 6,
        num_heads: int = 8,
        num_inducing_queries: int = 32,
        esmc_dim: int = 960,
        num_props: int = 5,
        max_torsions: int = 16,
        cond_dropout: float = 0.15,
        mlp_ratio: float = 4.0,
        dropout: float = 0.05,
        fusion_mode: Literal["conflict_gate", "mean"] = "conflict_gate",
        causal_ar_mode: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.max_torsions = max_torsions
        self.causal_ar_mode = causal_ar_mode

        self.token_emb = nn.Embedding(vocab_size, hidden_dim)
        self.esmc_adapter = ESMCAdapter(
            esmc_dim=esmc_dim, hidden_dim=hidden_dim, cond_dropout=cond_dropout
        )
        self.prop_conditioner = MultiTaskConditioner(
            num_props=num_props, hidden_dim=hidden_dim, cond_dropout=cond_dropout
        )
        self.time_embedder = SinusoidalTimeEmbedder(hidden_dim=hidden_dim)

        self.geom_feedback = nn.Sequential(
            nn.Linear(max_torsions * 8 + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.blocks = nn.ModuleList(
            [
                BiTriCoupleBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    num_inducing_queries=num_inducing_queries,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    fusion_mode=fusion_mode,
                )
                for _ in range(num_layers)
            ]
        )

        self.topo_head = TopologyHead(hidden_dim=hidden_dim, vocab_size=vocab_size)
        self.torsion_head = MultiTargetTorsionHead(
            hidden_dim=hidden_dim, max_torsions=max_torsions, num_fourier_freqs=4
        )

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def build_target_cache(
        self,
        protein_emb: Tensor,
        protein_residue_mask: Optional[Tensor] = None,
        target_active_mask: Optional[Tensor] = None,
        force_drop_targets: bool = False,
    ) -> TargetContextCache:
        """Precompute all static protein features and per-layer K/V caches once per generation call."""
        h_targets, h_pooled, eff_res_mask, eff_tgt_mask = self.esmc_adapter(
            protein_emb=protein_emb,
            protein_residue_mask=protein_residue_mask,
            target_active_mask=target_active_mask,
            force_drop_all=force_drop_targets,
        )
        layer_caches = [
            blk.build_layer_cache(h_targets, eff_res_mask) for blk in self.blocks
        ]
        return TargetContextCache(
            h_targets=h_targets,
            h_target_pooled=h_pooled,
            eff_residue_mask=eff_res_mask,
            eff_target_mask=eff_tgt_mask,
            layers=layer_caches,
        )

    def _compute_invariant_geom_summary(
        self,
        tau_t: Tensor,
        h_target_pooled: Tensor,
        eff_target_mask: Tensor,
    ) -> Tensor:
        """Compute permutation-invariant summary of ``K`` torsion conformations via float64 reduction."""
        bsz, num_targets, num_tor = tau_t.shape
        if num_tor < self.max_torsions:
            pad = torch.zeros(
                (bsz, num_targets, self.max_torsions - num_tor),
                device=tau_t.device,
                dtype=tau_t.dtype,
            )
            tau_padded = torch.cat([tau_t, pad], dim=-1)
        else:
            tau_padded = tau_t[:, :, : self.max_torsions]

        fourier_tau = torus_fourier_embed(tau_padded, num_frequencies=4).flatten(-2)
        per_k = self.geom_feedback(torch.cat([fourier_tau, h_target_pooled], dim=-1))

        has_active = eff_target_mask.any(dim=1, keepdim=True)
        valid_k = torch.where(has_active, eff_target_mask, torch.ones_like(eff_target_mask))
        w64 = valid_k.to(torch.float64).unsqueeze(-1)
        pooled64 = (per_k.to(torch.float64) * w64).sum(dim=1) / w64.sum(dim=1).clamp_min(1.0)
        return pooled64.to(per_k.dtype)

    def forward(
        self,
        z_topo: Tensor,
        tau_t: Tensor,
        t: Tensor,
        alpha_topo: Tensor,
        alpha_geom: Tensor,
        protein_emb: Optional[Tensor] = None,
        protein_residue_mask: Optional[Tensor] = None,
        target_active_mask: Optional[Tensor] = None,
        props: Optional[Tensor] = None,
        prop_mask: Optional[Tensor] = None,
        force_drop_targets: bool = False,
        force_drop_props: bool = False,
        target_cache: Optional[TargetContextCache] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Forward pass returning ``(logits_topo [B, L_mol, V], v_torsion [B, K, M_tor])``."""
        bsz = z_topo.shape[0]
        device = z_topo.device

        if target_cache is not None:
            h_targets = target_cache.h_targets
            h_pooled = target_cache.h_target_pooled
            eff_res_mask = target_cache.eff_residue_mask
            eff_tgt_mask = target_cache.eff_target_mask
            layer_caches: Optional[List[LayerTargetCache]] = target_cache.layers
        else:
            if protein_emb is None:
                raise ValueError("Either protein_emb or target_cache must be provided.")
            h_targets, h_pooled, eff_res_mask, eff_tgt_mask = self.esmc_adapter(
                protein_emb=protein_emb,
                protein_residue_mask=protein_residue_mask,
                target_active_mask=target_active_mask,
                force_drop_all=force_drop_targets,
            )
            layer_caches = None

        if props is None:
            props = torch.zeros(
                (bsz, self.prop_conditioner.num_props), device=device, dtype=tau_t.dtype
            )
            force_drop_props = True

        e_time = self.time_embedder(t, alpha_topo, alpha_geom)
        e_prop = self.prop_conditioner(
            props, prop_mask=prop_mask, force_drop_all=force_drop_props
        )
        e_geom = self._compute_invariant_geom_summary(tau_t, h_pooled, eff_tgt_mask)
        cond_vec = e_time + e_prop + e_geom

        x = self.token_emb(z_topo)
        for idx, blk in enumerate(self.blocks):
            lc = layer_caches[idx] if layer_caches is not None else None
            x = blk(
                x,
                cond_vec=cond_vec,
                h_targets=h_targets,
                eff_residue_mask=eff_res_mask,
                eff_target_mask=eff_tgt_mask,
                layer_cache=lc,
                causal_mask=self.causal_ar_mode,
            )

        logits_topo = self.topo_head(x, cond_vec)
        v_torsion = self.torsion_head(
            x, tau_t=tau_t, h_target_pooled=h_pooled, cond_vec=cond_vec
        )
        return logits_topo, v_torsion
