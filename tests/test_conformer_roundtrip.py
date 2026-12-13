"""Lossless 3D conformer internal-coordinate roundtrip and SO(2)^m Riemannian torus tests."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from lamdiff.data.conformer_torsion import (
    compute_heavy_atom_rmsd,
    decompose_conformer,
    embed_3d_template,
    get_canonical_rotatable_quads,
    reconstruct_conformer,
)
from lamdiff.representations.so2_manifold import (
    circular_mean,
    exp_map,
    geodesic_distance,
    geodesic_interpolate,
    log_map,
    smooth_geodesic_loss,
    torus_fourier_embed,
    wrap_angle,
)
from lamdiff.representations.tokenizer_valence import TopologyTokenizer

TEST_DRUG_SMILES = [
    "CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "CC(C)NCC(O)COc1cccc2ccccc12",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "O=C(CCCCCCC(=O)Nc1ccc(NC2CC2c2ccccc2)cc1)NO",
    "COc1cc2ncnc(Nc3ccc(NC(=O)C4(C(=O)Nc5ccc(F)cc5)CC4)cc3F)c2cc1OCCCN1CCOCC1",
]


def test_so2_periodic_boundary_value_and_gradient_continuity() -> None:
    """Verify -pi and +pi boundary continuity in value, gradient, and circular mean."""
    eps = 1e-7
    t_neg = torch.tensor([-math.pi + eps, 0.5], dtype=torch.float64, requires_grad=True)
    t_pos = torch.tensor([math.pi - eps, 0.5], dtype=torch.float64, requires_grad=True)
    ref = torch.tensor([math.pi, -0.3], dtype=torch.float64)

    emb_neg = torus_fourier_embed(t_neg, num_frequencies=4)
    emb_pos = torus_fourier_embed(t_pos, num_frequencies=4)
    assert torch.max(torch.abs(emb_neg - emb_pos)).item() < 1e-5

    grad_neg = torch.autograd.grad(emb_neg.sum(), t_neg)[0]
    grad_pos = torch.autograd.grad(emb_pos.sum(), t_pos)[0]
    assert torch.max(torch.abs(grad_neg - grad_pos)).item() < 1e-5

    loss_neg = smooth_geodesic_loss(t_neg, ref)
    loss_pos = smooth_geodesic_loss(t_pos, ref)
    assert abs(loss_neg.item() - loss_pos.item()) < 1e-10

    g_loss_neg = torch.autograd.grad(loss_neg, t_neg)[0]
    g_loss_pos = torch.autograd.grad(loss_pos, t_pos)[0]
    assert torch.max(torch.abs(g_loss_neg - g_loss_pos)).item() < 1e-6

    a = torch.tensor([-math.pi + 0.1], dtype=torch.float64)
    b = torch.tensor([math.pi - 0.1], dtype=torch.float64)
    dist = geodesic_distance(a, b)
    assert abs(dist.item() - 0.2) < 1e-10

    mid = geodesic_interpolate(a, b, torch.tensor([0.5], dtype=torch.float64))
    assert abs(abs(mid.item()) - math.pi) < 1e-10

    # Verify circular_mean across the +/-pi cut locus (e.g. +3.04 and -3.04 average to +/-pi, NOT 0)
    antipodal_pair = torch.tensor([[[math.pi - 0.1], [-math.pi + 0.1]]], dtype=torch.float64)
    c_mean = circular_mean(antipodal_pair, dim=1, keepdim=True)
    assert abs(abs(c_mean.item()) - math.pi) < 1e-10

    x_cross = torch.tensor(
        [math.pi - 1e-6, math.pi + 1e-6, -math.pi],
        dtype=torch.float64,
        requires_grad=True,
    )
    y_wrap = wrap_angle(x_cross)
    dy_dx = torch.autograd.grad(y_wrap.sum(), x_cross)[0]
    assert torch.allclose(dy_dx, torch.ones_like(dy_dx), atol=1e-9)

    base = torch.tensor([-2.4, 0.0, 2.9], dtype=torch.float64)
    tgt = torch.tensor([2.8, -1.7, -2.7], dtype=torch.float64)
    recon = exp_map(base, log_map(base, tgt))
    assert torch.max(geodesic_distance(recon, tgt)).item() < 1e-12


@pytest.mark.parametrize("smiles", TEST_DRUG_SMILES)
def test_lossless_internal_coordinate_conformer_roundtrip(smiles: str) -> None:
    """Decompose 3D conformer -> (tokens, torsions, torsion-zeroed local frame) -> reconstruct 3D."""
    tokenizer = TopologyTokenizer()
    tokenizer.register_smiles_corpus([smiles])

    mol_orig = embed_3d_template(smiles, seed=123)
    decomp = decompose_conformer(
        mol_orig, tokenizer=tokenizer, max_seq_len=96, max_torsions=24
    )

    mol_rebuilt = reconstruct_conformer(
        topology_input=decomp.token_ids,
        torsion_angles=decomp.torsion_angles,
        tokenizer=tokenizer,
        local_internal_coords=decomp.local_internal_coords,
    )

    assert Chem.MolToSmiles(mol_rebuilt, canonical=True) == decomp.canonical_smiles
    rmsd_exact = compute_heavy_atom_rmsd(mol_orig, mol_rebuilt)
    assert rmsd_exact < 1e-5, f"Expected lossless internal-coord RMSD < 1e-5 A, got {rmsd_exact}"

    mol_denovo = reconstruct_conformer(
        topology_input=decomp.token_ids,
        torsion_angles=decomp.torsion_angles,
        tokenizer=tokenizer,
        local_internal_coords=None,
        seed=999,
    )
    Chem.SanitizeMol(mol_denovo)
    quads = get_canonical_rotatable_quads(mol_denovo)
    conf_dn = mol_denovo.GetConformer(0)
    for r, (a, u, v, b) in enumerate(quads):
        ang_dn = rdMolTransforms.GetDihedralRad(conf_dn, a, u, v, b)
        diff = abs(
            math.atan2(
                math.sin(ang_dn - decomp.torsion_angles[r]),
                math.cos(ang_dn - decomp.torsion_angles[r]),
            )
        )
        assert diff < 1e-4, f"Torsion {r} mismatch in de novo reconstruction: {diff} rad"

    positions = np.array(conf_dn.GetPositions(), dtype=np.float64)
    for bond in mol_denovo.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bond_len = float(np.linalg.norm(positions[i] - positions[j]))
        assert 1.05 <= bond_len <= 2.25, f"Unphysical bond length {bond_len:.3f} A"
