"""Multi-task druggability property conditioner with Fourier Feature Mapping.

Encodes ``C = [QED, SA, MW, TPSA, LogP]`` into high-frequency random Fourier features
and supports independent per-dimension condition dropout to a learned ``[NULL_COND]``
vector for subset-composable Classifier-Free Guidance.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import QED, Crippen, Descriptors, rdMolDescriptors
from torch import Tensor

PROPERTY_NAMES: Tuple[str, ...] = ("QED", "SA", "MW", "TPSA", "LogP")

PROPERTY_STATS: Dict[str, Tuple[float, float]] = {
    "QED": (0.60, 0.20),
    "SA": (3.00, 1.20),
    "MW": (380.0, 110.0),
    "TPSA": (75.0, 35.0),
    "LogP": (2.80, 1.50),
}


def estimate_sa_score(mol: Chem.Mol) -> float:
    """Fast deterministic synthetic accessibility proxy aligned to ``[1.0, 10.0]`` scale."""
    num_atoms = max(mol.GetNumHeavyAtoms(), 1)
    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    num_rings = len(atom_rings)
    macrocycles = sum(1 for ring in atom_rings if len(ring) > 8)
    spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    bridgehead = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
    chiral_centers = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    frac_csp3 = rdMolDescriptors.CalcFractionCSP3(mol)

    size_penalty = max(0.0, (num_atoms - 25) * 0.06)
    complexity = (
        1.6
        + 0.22 * num_rings
        + 0.45 * chiral_centers
        + 0.75 * (spiro + bridgehead)
        + 1.10 * macrocycles
        + 0.35 * frac_csp3
        + size_penalty
    )
    return float(min(10.0, max(1.0, complexity)))


def compute_molecule_properties(mol: Chem.Mol) -> Dict[str, float]:
    """Compute ``[QED, SA, MW, TPSA, LogP]`` dictionary for a sanitized RDKit ``Mol``."""
    return {
        "QED": float(QED.qed(mol)),
        "SA": float(estimate_sa_score(mol)),
        "MW": float(Descriptors.MolWt(mol)),
        "TPSA": float(rdMolDescriptors.CalcTPSA(mol)),
        "LogP": float(Crippen.MolLogP(mol)),
    }


def normalize_properties(prop_tensor: Tensor) -> Tensor:
    """Standardize raw ``[..., 5]`` properties ``[QED, SA, MW, TPSA, LogP]`` to ``~N(0, 1)``."""
    means = torch.tensor(
        [PROPERTY_STATS[k][0] for k in PROPERTY_NAMES],
        device=prop_tensor.device,
        dtype=prop_tensor.dtype,
    )
    stds = torch.tensor(
        [PROPERTY_STATS[k][1] for k in PROPERTY_NAMES],
        device=prop_tensor.device,
        dtype=prop_tensor.dtype,
    )
    return (prop_tensor - means) / stds


class MultiTaskConditioner(nn.Module):
    """Per-property Random Fourier Feature Mapping with independent ``[NULL_COND]`` dropout."""

    def __init__(
        self,
        num_props: int = 5,
        fourier_dim: int = 32,
        hidden_dim: int = 256,
        cond_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_props = num_props
        self.fourier_dim = fourier_dim
        self.hidden_dim = hidden_dim
        self.cond_dropout = cond_dropout

        gen = torch.Generator().manual_seed(2025)
        freqs = torch.randn(num_props, fourier_dim // 2, generator=gen) * 1.5
        self.register_buffer("fourier_freqs", freqs)

        self.per_prop_proj = nn.Sequential(
            nn.Linear(fourier_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.null_prop_emb = nn.Parameter(torch.zeros(num_props, hidden_dim))
        nn.init.normal_(self.null_prop_emb, std=0.02)

        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        props: Optional[Tensor],
        prop_mask: Optional[Tensor] = None,
        force_drop_all: bool = False,
    ) -> Tensor:
        """Encode multi-task property vector into ``[B, hidden_dim]``."""
        if props is None:
            raise ValueError(
                "Pass props tensor (can be zeros when force_drop_all=True) to infer batch_size."
            )

        bsz = props.shape[0]
        device = props.device

        if prop_mask is None:
            prop_mask = torch.ones(bsz, self.num_props, dtype=torch.bool, device=device)
        else:
            prop_mask = prop_mask.to(dtype=torch.bool, device=device)

        if force_drop_all:
            active_mask = torch.zeros(bsz, self.num_props, dtype=torch.bool, device=device)
        elif self.training and self.cond_dropout > 0.0:
            keep = torch.rand(bsz, self.num_props, device=device) >= self.cond_dropout
            active_mask = prop_mask & keep
        else:
            active_mask = prop_mask

        angles = 2.0 * math.pi * props.unsqueeze(-1) * self.fourier_freqs.unsqueeze(0)
        rff = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        emb = self.per_prop_proj(rff)

        null_expanded = self.null_prop_emb.unsqueeze(0).expand(bsz, -1, -1)
        fused = torch.where(active_mask.unsqueeze(-1), emb, null_expanded)
        pooled = fused.mean(dim=1)
        return self.out_mlp(self.out_norm(pooled))
