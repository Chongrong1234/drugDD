"""Lossless bidirectional conversion between 3D molecular conformers and
``(discrete topology tokens + Riemannian SO(2)^m rotatable torsion angles)``.

Supports:
1. Exact internal-coordinate roundtrip (torsion-zeroed rigid local geometry + SO(2)^m torsions),
   achieving machine-precision (< 1e-5 A) heavy-atom Kabsch RMSD with zero broken bonds.
2. De novo 3D conformer generation from predicted (topology tokens, target-specific torsions)
   using RDKit ETKDGv3/MMFF94 local bond-length/angle priors + kinematic BFS torsion setting.
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign, rdMolTransforms

from lamdiff.representations.tokenizer_valence import TopologyTokenizer

RDLogger.DisableLog("rdApp.warning")

ROTATABLE_BOND_SMARTS = Chem.MolFromSmarts("[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]")


@dataclass
class ConformerDecomposition:
    """Decomposed hybrid discrete-continuous representation of a 3D conformer."""

    canonical_smiles: str
    token_ids: List[int]
    rotatable_quads: List[Tuple[int, int, int, int]]
    torsion_angles: np.ndarray
    padded_torsions: np.ndarray
    torsion_mask: np.ndarray
    local_internal_coords: np.ndarray


def _wrap_rad_np(angle: float) -> float:
    return float(math.atan2(math.sin(angle), math.cos(angle)))


def canonicalize_mol_atom_order(mol: Chem.Mol, remove_hs: bool = True) -> Chem.Mol:
    """Deterministically renumber heavy atoms strictly from 2D molecular topology."""
    work = Chem.RemoveHs(mol) if remove_hs else Chem.Mol(mol)
    Chem.SanitizeMol(work)
    ranks = list(Chem.CanonicalRankAtoms(work, breakTies=True))
    order = [idx for _, idx in sorted((r, i) for i, r in enumerate(ranks))]
    return Chem.RenumberAtoms(work, order)


def embed_3d_template(smiles_or_mol: Union[str, Chem.Mol], seed: int = 42) -> Chem.Mol:
    """Build a standard 3D conformer with physically valid local bond lengths & angles."""
    if isinstance(smiles_or_mol, str):
        base = Chem.MolFromSmiles(smiles_or_mol)
        if base is None:
            raise ValueError(f"Cannot parse SMILES: {smiles_or_mol}")
    else:
        base = Chem.Mol(smiles_or_mol)

    canon_2d = canonicalize_mol_atom_order(base, remove_hs=True)
    mol_h = Chem.AddHs(canon_2d)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.maxIterations = 30
    params.numThreads = 1
    params.useSmallRingTorsions = True
    status = AllChem.EmbedMolecule(mol_h, params)
    if status != 0:
        params_fallback = AllChem.ETKDGv3()
        params_fallback.randomSeed = seed
        params_fallback.useRandomCoords = True
        status = AllChem.EmbedMolecule(mol_h, params_fallback)

    if status == 0:
        try:
            if AllChem.MMFFHasAllMoleculeParams(mol_h):
                AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)
            else:
                AllChem.UFFOptimizeMolecule(mol_h, maxIters=200)
        except Exception:
            pass
    else:
        AllChem.Compute2DCoords(mol_h)

    n_heavy = canon_2d.GetNumAtoms()
    conf_h = mol_h.GetConformer(0)
    heavy_conf = Chem.Conformer(n_heavy)
    for idx in range(n_heavy):
        pt = conf_h.GetAtomPosition(idx)
        heavy_conf.SetAtomPosition(idx, (float(pt.x), float(pt.y), float(pt.z)))
    canon_2d.RemoveAllConformers()
    canon_2d.AddConformer(heavy_conf, assignId=True)
    return canon_2d


def get_canonical_rotatable_quads(
    canon_mol: Chem.Mol,
) -> List[Tuple[int, int, int, int]]:
    """Extract rotatable dihedral quadruplets ``(a, u, v, b)`` ordered top-down along a BFS tree."""
    n_atoms = canon_mol.GetNumAtoms()
    if n_atoms < 4:
        return []

    raw_matches = canon_mol.GetSubstructMatches(ROTATABLE_BOND_SMARTS)
    if not raw_matches:
        return []

    rot_pairs = {tuple(sorted((u, v))) for u, v in raw_matches}

    visited = [False] * n_atoms
    discovery_order: List[Tuple[int, int]] = []

    for start in range(n_atoms):
        if visited[start]:
            continue
        visited[start] = True
        queue = collections.deque([start])
        while queue:
            curr = queue.popleft()
            nbrs = sorted(nb.GetIdx() for nb in canon_mol.GetAtomWithIdx(curr).GetNeighbors())
            for nxt in nbrs:
                if not visited[nxt]:
                    visited[nxt] = True
                    edge_key = tuple(sorted((curr, nxt)))
                    if edge_key in rot_pairs:
                        discovery_order.append((curr, nxt))
                    queue.append(nxt)

    quads: List[Tuple[int, int, int, int]] = []
    for u, v in discovery_order:
        u_nbrs = sorted(
            nb.GetIdx() for nb in canon_mol.GetAtomWithIdx(u).GetNeighbors() if nb.GetIdx() != v
        )
        v_nbrs = sorted(
            nb.GetIdx() for nb in canon_mol.GetAtomWithIdx(v).GetNeighbors() if nb.GetIdx() != u
        )
        if u_nbrs and v_nbrs:
            quads.append((u_nbrs[0], u, v, v_nbrs[0]))
    return quads


def _canonicalize_global_pose(coords: np.ndarray) -> np.ndarray:
    """Remove global SE(3) translation & rotation from torsion-zeroed coordinates."""
    centered = coords - coords.mean(axis=0, keepdims=True)
    if centered.shape[0] >= 3:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        rot = vt.T
        if np.linalg.det(rot) < 0:
            rot[:, -1] *= -1.0
        centered = centered @ rot
    return centered


def decompose_conformer(
    mol_3d: Chem.Mol,
    tokenizer: Optional[TopologyTokenizer] = None,
    max_seq_len: int = 64,
    max_torsions: int = 16,
) -> ConformerDecomposition:
    """Decompose a 3D RDKit conformer into discrete topology tokens and ``SO(2)^m`` torsions."""
    if mol_3d.GetNumConformers() == 0:
        raise ValueError("Input molecule must contain at least one 3D conformer.")

    tok = tokenizer or TopologyTokenizer()
    canon_mol = canonicalize_mol_atom_order(mol_3d, remove_hs=True)
    can_smiles = Chem.MolToSmiles(canon_mol, canonical=True)
    token_ids = tok.encode(can_smiles, max_len=max_seq_len)

    quads = get_canonical_rotatable_quads(canon_mol)
    conf = canon_mol.GetConformer(0)

    angles: List[float] = []
    for a, u, v, b in quads:
        ang = rdMolTransforms.GetDihedralRad(conf, a, u, v, b)
        angles.append(_wrap_rad_np(ang))
    torsion_arr = np.asarray(angles, dtype=np.float64)

    zero_mol = Chem.Mol(canon_mol)
    zero_conf = zero_mol.GetConformer(0)
    for a, u, v, b in quads:
        rdMolTransforms.SetDihedralRad(zero_conf, a, u, v, b, 0.0)
    local_coords = _canonicalize_global_pose(
        np.array(zero_conf.GetPositions(), dtype=np.float64)
    )

    padded = np.zeros(max_torsions, dtype=np.float32)
    mask = np.zeros(max_torsions, dtype=bool)
    limit = min(len(angles), max_torsions)
    if limit > 0:
        padded[:limit] = torsion_arr[:limit].astype(np.float32)
        mask[:limit] = True

    return ConformerDecomposition(
        canonical_smiles=can_smiles,
        token_ids=token_ids,
        rotatable_quads=quads,
        torsion_angles=torsion_arr,
        padded_torsions=padded,
        torsion_mask=mask,
        local_internal_coords=local_coords,
    )


def reconstruct_conformer(
    topology_input: Union[Sequence[int], str],
    torsion_angles: Union[np.ndarray, Sequence[float]],
    tokenizer: Optional[TopologyTokenizer] = None,
    local_internal_coords: Optional[np.ndarray] = None,
    seed: int = 42,
    relax_mmff: bool = False,
) -> Chem.Mol:
    """Reconstruct a sanitized 3D RDKit ``Mol`` from topology tokens/SMILES + ``SO(2)^m`` torsions."""
    if isinstance(topology_input, str):
        base_mol = Chem.MolFromSmiles(topology_input)
        if base_mol is None:
            raise ValueError(f"Invalid SMILES for reconstruction: {topology_input}")
    else:
        tok = tokenizer or TopologyTokenizer()
        base_mol = tok.decode_to_mol(topology_input)
        if base_mol is None:
            raise ValueError("Decoded token sequence produced invalid molecule.")

    if local_internal_coords is not None:
        mol_3d = canonicalize_mol_atom_order(base_mol, remove_hs=True)
        n_atoms = mol_3d.GetNumAtoms()
        if local_internal_coords.shape != (n_atoms, 3):
            raise ValueError(
                f"local_internal_coords shape {local_internal_coords.shape} != ({n_atoms}, 3)"
            )
        conf = Chem.Conformer(n_atoms)
        for idx in range(n_atoms):
            x, y, z = local_internal_coords[idx]
            conf.SetAtomPosition(idx, (float(x), float(y), float(z)))
        mol_3d.RemoveAllConformers()
        mol_3d.AddConformer(conf, assignId=True)
    else:
        mol_3d = embed_3d_template(base_mol, seed=seed)

    quads = get_canonical_rotatable_quads(mol_3d)
    conf = mol_3d.GetConformer(0)
    angles_list = [float(x) for x in torsion_angles]
    for r, (a, u, v, b) in enumerate(quads):
        if r >= len(angles_list):
            break
        rdMolTransforms.SetDihedralRad(conf, a, u, v, b, _wrap_rad_np(angles_list[r]))

    if relax_mmff and local_internal_coords is None and len(quads) > 0:
        try:
            mol_h = Chem.AddHs(mol_3d, addCoords=True)
            if AllChem.MMFFHasAllMoleculeParams(mol_h):
                mm_props = AllChem.MMFFGetMoleculeProperties(mol_h)
                ff = AllChem.MMFFGetMoleculeForceField(mol_h, mm_props)
                if ff is not None:
                    for r, (a, u, v, b) in enumerate(quads):
                        if r >= len(angles_list):
                            break
                        deg = math.degrees(float(_wrap_rad_np(angles_list[r])))
                        ff.MMFFAddTorsionConstraint(a, u, v, b, False, deg - 12.0, deg + 12.0, 25.0)
                    ff.Minimize(maxIts=50)
                    mol_3d = Chem.RemoveHs(mol_h)
        except Exception:
            pass

    Chem.SanitizeMol(mol_3d)
    return mol_3d


def compute_heavy_atom_rmsd(mol_ref: Chem.Mol, mol_pred: Chem.Mol) -> float:
    """Compute optimal Kabsch-aligned heavy-atom RMSD (symmetry-aware via RDKit ``GetBestRMS``)."""
    ref_clean = canonicalize_mol_atom_order(mol_ref, remove_hs=True)
    pred_clean = canonicalize_mol_atom_order(mol_pred, remove_hs=True)
    return float(rdMolAlign.GetBestRMS(ref_clean, pred_clean))
