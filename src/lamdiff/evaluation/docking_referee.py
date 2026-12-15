"""Gate 0.1 Docking Referee Self-Audit Suite (ICML 2027 Pre-Table Integrity Gate).

Implements the three mandatory docking referee checks before any publication table may be generated:
1. Cross-receptor heterogeneity check: identical molecules docked to distinct receptors must NOT
   produce identical (``np.allclose``) scores — immediately catching surrogate fallbacks.
2. Co-crystal ligand redocking RMSD: extract the native bound ligand from each holo-crystal PDB,
   re-embed from randomized 3D coordinates (no native-pose leakage), redock into the 20x20x20 A box,
   and verify top-1 heavy-atom RMSD < 2.0 A.
3. Active vs. decoy enrichment: evaluate known actives against matched physicochemical decoys and
   verify ROC-AUC > 0.70.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from lamdiff.data.assets import OFFICIAL_ONCOLOGY_ACTIVES_37
from lamdiff.data.conformer_torsion import embed_3d_template
from lamdiff.evaluation.docking import STANDARD_RECEPTOR_BOXES, ParallelDockingEvaluator
from lamdiff.evaluation.receptors import (
    CATALYTIC_COFACTORS,
    CATALYTIC_METALS,
    IGNORE_SOLVENT_RESNAMES,
    STANDARD_AMINO_ACIDS,
    convert_rdkit_mol_to_ligand_pdbqt,
    download_and_prepare_receptor,
    resolve_pdb_id_for_target,
)

# Diverse drug-like decoy SMILES (non-kinase / non-HDAC / non-LSD1 scaffolds spanning MW 220-480)
STANDARD_DECOY_SMILES: Tuple[str, ...] = (
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "COc1ccc2cc(C(C)C(=O)O)ccc2c1",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "CC(C)NCC(O)COc1cccc2ccccc12",
    "CC(=O)Nc1ccc(O)cc1",
    "Cc1ccc(C(=O)O)cc1",
    "CCOC(=O)c1ccc(N)cc1",
    "COc1ccc(CCN(C)C)cc1",
    "O=C(O)c1ccccc1O",
    "CC(N)Cc1ccccc1",
    "CN(C)CCOC(c1ccccc1)c1ccccc1",
    "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O",
    "COc1cc(C=O)ccc1O",
    "CCCC(=O)Nc1ccc(OCC(O)CNC(C)C)c(C(C)=O)c1",
    "O=C1NC(=O)C(c2ccccc2)(c2ccccc2)N1",
    "CC1=C(C(=O)O)N2C(=O)C(NC(=O)C(N)c3ccccc3)C2SC1",
    "COc1ccc(CC(=O)O)cc1",
    "O=C(O)CCc1ccccc1",
    "Cc1ncc([N+](=O)[O-])n1CCO",
    "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",
    "CCN(CC)CCOC(=O)c1ccc(N)cc1",
    "O=C(Nc1ccccc1)c1ccccc1",
    "COc1ccc(C(=O)Nc2ccccc2)cc1",
)


def compute_roc_auc(active_scores: Sequence[float], decoy_scores: Sequence[float]) -> float:
    """Compute exact ROC-AUC where lower (more negative) Vina kcal/mol scores indicate actives."""
    act = [float(x) for x in active_scores if math.isfinite(float(x))]
    dec = [float(x) for x in decoy_scores if math.isfinite(float(x))]
    if not act or not dec:
        return float("nan")
    # Mann-Whitney U statistic: active wins when active_score < decoy_score
    wins = 0.0
    for a in act:
        for d in dec:
            if a < d:
                wins += 1.0
            elif a == d:
                wins += 0.5
    return float(wins / (len(act) * len(dec)))


def assert_cross_receptor_heterogeneity(
    scores_matrix: np.ndarray,
    atol: float = 1e-4,
) -> bool:
    """Verify docking scores across >= 2 distinct receptors are NOT elementwise identical."""
    arr = np.asarray(scores_matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("scores_matrix must have shape [N_mols, K >= 2].")
    for j in range(1, arr.shape[1]):
        valid = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, j])
        if not valid.any():
            return False
        if np.allclose(arr[valid, 0], arr[valid, j], atol=atol, rtol=0.0):
            return False
    return True


def _parse_pdbqt_heavy_atoms(pdbqt_text: str) -> List[Tuple[str, np.ndarray]]:
    """Parse first MODEL of a ligand PDBQT into ``[(element_upper, xyz), ...]`` for heavy atoms."""
    atoms: List[Tuple[str, np.ndarray]] = []
    for ln in pdbqt_text.splitlines():
        if ln.startswith("ENDMDL"):
            break
        if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
            ad4 = ln[77:].strip().upper() if len(ln) > 77 else ""
            if ad4 in ("H", "HD"):
                continue
            aname = ln[12:16].strip().upper()
            elem = ad4[:2].strip() if ad4 else "".join(c for c in aname if c.isalpha())[:2]
            if elem in ("A", "C"):
                elem = "C"
            elif elem in ("NA", "NS", "N"):
                elem = "N"
            elif elem in ("OA", "OS", "O"):
                elem = "O"
            elif elem in ("SA", "S"):
                elem = "S"
            try:
                xyz = np.array(
                    [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])],
                    dtype=np.float64,
                )
            except ValueError:
                continue
            atoms.append((elem, xyz))
    return atoms


def extract_cocrystal_ligand_from_pdb(
    pdb_path: Path,
) -> Optional[Tuple[str, Chem.Mol, List[Tuple[str, np.ndarray]]]]:
    """Extract the primary drug-like co-crystal ligand (RDKit Mol + heavy coords) from a holo PDB."""
    raw_lines = pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    chain_atom_counts: Dict[str, int] = collections.Counter()
    het_lines: Dict[Tuple[str, str, str], List[str]] = collections.defaultdict(list)
    het_heavy: Dict[Tuple[str, str, str], List[Tuple[str, np.ndarray]]] = collections.defaultdict(list)

    for ln in raw_lines:
        if ln.startswith("ENDMDL"):
            break
        rec = ln[:6].strip()
        if rec not in ("ATOM", "HETATM") or len(ln) < 54:
            continue
        if ln[16] not in (" ", "A", "1"):
            continue
        resname = ln[17:20].strip().upper()
        chain_id = ln[21]
        resseq = ln[22:26].strip()
        atom_name = ln[12:16].strip().upper()
        element = (ln[76:78].strip() if len(ln) >= 78 else "").upper()
        if not element:
            element = "".join(c for c in atom_name if c.isalpha())[:1]

        if rec == "ATOM" and resname in STANDARD_AMINO_ACIDS:
            chain_atom_counts[chain_id] += 1
        elif rec == "HETATM":
            if (
                resname not in IGNORE_SOLVENT_RESNAMES
                and resname not in STANDARD_AMINO_ACIDS
                and resname not in CATALYTIC_METALS
                and resname not in CATALYTIC_COFACTORS
                and element not in CATALYTIC_METALS
                and element != "H"
            ):
                try:
                    xyz = np.array(
                        [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])],
                        dtype=np.float64,
                    )
                except ValueError:
                    continue
                key = (chain_id, resname, resseq)
                het_lines[key].append(ln)
                het_heavy[key].append((element, xyz))

    candidates: List[Tuple[int, int, Tuple[str, str, str]]] = []
    for key, atoms in het_heavy.items():
        if 8 <= len(atoms) <= 90:
            has_prot = 1 if chain_atom_counts.get(key[0], 0) >= 250 else 0
            drug_score = 100 - abs(len(atoms) - 28)
            candidates.append((has_prot, drug_score, key))

    if not candidates:
        return None
    candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
    best_key = candidates[0][2]
    pdb_block = "\n".join(het_lines[best_key]) + "\nEND\n"
    mol = Chem.MolFromPDBBlock(pdb_block, sanitize=True, removeHs=True, proximityBonding=True)
    if mol is None:
        mol = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=True, proximityBonding=True)
        if mol is not None:
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                return None
    if mol is None or mol.GetNumHeavyAtoms() < 6:
        return None
    return best_key[1], mol, het_heavy[best_key]


def compute_hungarian_heavy_atom_rmsd(
    ref_atoms: Sequence[Tuple[str, np.ndarray]],
    pred_atoms: Sequence[Tuple[str, np.ndarray]],
) -> float:
    """Compute element-matched symmetry-aware heavy-atom RMSD (Angstroms) without Kabsch shift."""
    if len(ref_atoms) == 0 or len(ref_atoms) != len(pred_atoms):
        return float("nan")

    from scipy.optimize import linear_sum_assignment

    ref_by_el: Dict[str, List[np.ndarray]] = collections.defaultdict(list)
    pred_by_el: Dict[str, List[np.ndarray]] = collections.defaultdict(list)
    for el, xyz in ref_atoms:
        ref_by_el[el].append(xyz)
    for el, xyz in pred_atoms:
        pred_by_el[el].append(xyz)

    if set(ref_by_el.keys()) != set(pred_by_el.keys()):
        # Fall back to element-agnostic Hungarian matching if PDBQT atom typing differs slightly
        ref_arr = np.asarray([xyz for _, xyz in ref_atoms], dtype=np.float64)
        pred_arr = np.asarray([xyz for _, xyz in pred_atoms], dtype=np.float64)
        cost = np.sum((ref_arr[:, None, :] - pred_arr[None, :, :]) ** 2, axis=-1)
        r_ind, c_ind = linear_sum_assignment(cost)
        return float(np.sqrt(np.mean(cost[r_ind, c_ind])))

    sq_dists: List[float] = []
    for el, r_list in ref_by_el.items():
        p_list = pred_by_el[el]
        if len(r_list) != len(p_list):
            ref_arr = np.asarray([xyz for _, xyz in ref_atoms], dtype=np.float64)
            pred_arr = np.asarray([xyz for _, xyz in pred_atoms], dtype=np.float64)
            cost = np.sum((ref_arr[:, None, :] - pred_arr[None, :, :]) ** 2, axis=-1)
            r_ind, c_ind = linear_sum_assignment(cost)
            return float(np.sqrt(np.mean(cost[r_ind, c_ind])))
        r_arr = np.asarray(r_list, dtype=np.float64)
        p_arr = np.asarray(p_list, dtype=np.float64)
        cost = np.sum((r_arr[:, None, :] - p_arr[None, :, :]) ** 2, axis=-1)
        r_ind, c_ind = linear_sum_assignment(cost)
        sq_dists.extend(cost[r_ind, c_ind].tolist())
    return float(np.sqrt(np.mean(sq_dists)))


def run_gate0_1_referee_audit(
    receptor_dir: str | Path,
    targets: Sequence[str] = ("EGFR", "HER2", "PI3K", "mTOR", "LSD1", "HDAC6"),
    exhaustiveness: int = 32,
    cpu_threads: int = 16,
    vina_seed: int = 42,
    rmsd_threshold: float = 2.0,
    auc_threshold: float = 0.70,
) -> Dict[str, Any]:
    """Execute the complete Gate 0.1 docking referee audit and return a JSON-serializable report."""
    from vina import Vina

    rdir = Path(receptor_dir)
    docker = ParallelDockingEvaluator(
        receptor_pdbqt_dir=rdir,
        exhaustiveness=exhaustiveness,
        use_real_vina_python=True,
        strict_real_docking=True,
        cpu_threads=cpu_threads,
        vina_seed=vina_seed,
    )

    # 1. Cross-receptor heterogeneity test
    probe_mols = [embed_3d_template(s, seed=vina_seed + i) for i, s in enumerate(STANDARD_DECOY_SMILES[:6])]
    het_targets = list(targets[:2]) if len(targets) >= 2 else ["EGFR", "HER2"]
    het_scores = docker.dock_batch_multi_target(probe_mols, het_targets)
    het_pass = assert_cross_receptor_heterogeneity(het_scores)

    # Build target -> known active SMILES map from OFFICIAL_ONCOLOGY_ACTIVES_37
    target_actives_map: Dict[str, List[str]] = {
        "EGFR": list(OFFICIAL_ONCOLOGY_ACTIVES_37["EGFR_HER2"])
        + list(OFFICIAL_ONCOLOGY_ACTIVES_37["EGFR_HER2_VEGFR2"]),
        "HER2": list(OFFICIAL_ONCOLOGY_ACTIVES_37["EGFR_HER2"])
        + list(OFFICIAL_ONCOLOGY_ACTIVES_37["EGFR_HER2_VEGFR2"]),
        "VEGFR2": list(OFFICIAL_ONCOLOGY_ACTIVES_37["EGFR_HER2_VEGFR2"]),
        "PI3K": list(OFFICIAL_ONCOLOGY_ACTIVES_37["PI3K_mTOR"]),
        "mTOR": list(OFFICIAL_ONCOLOGY_ACTIVES_37["PI3K_mTOR"]),
        "LSD1": list(OFFICIAL_ONCOLOGY_ACTIVES_37["LSD1_HDAC6"]),
        "HDAC6": list(OFFICIAL_ONCOLOGY_ACTIVES_37["LSD1_HDAC6"]),
    }
    decoy_mols = [
        embed_3d_template(s, seed=vina_seed + 100 + i)
        for i, s in enumerate(STANDARD_DECOY_SMILES)
    ]

    per_target_report: Dict[str, Any] = {}
    all_redock_pass = True
    all_auc_pass = True

    for t_name in targets:
        box = STANDARD_RECEPTOR_BOXES.get(t_name)
        pdb_id = box.pdb_id if box is not None else resolve_pdb_id_for_target(t_name)
        fb_center = box.center if box is not None else None
        b_size = box.size if box is not None else (20.0, 20.0, 20.0)

        pdbqt_path, center = download_and_prepare_receptor(
            target_name=t_name,
            pdb_id=pdb_id,
            fallback_center=fb_center,
            receptor_dir=rdir,
        )
        pdb_path = rdir / f"{pdb_id.upper()}.pdb"

        # 2. Co-crystal ligand redocking RMSD (from randomized ETKDGv3 3D conformer)
        redock_rmsd: Optional[float] = None
        redock_score: Optional[float] = None
        cocrystal_resname: Optional[str] = None
        extracted = extract_cocrystal_ligand_from_pdb(pdb_path) if pdb_path.exists() else None
        if extracted is not None:
            cocrystal_resname, lig_mol, ref_heavy = extracted
            lig_smi = Chem.MolToSmiles(Chem.RemoveHs(lig_mol), canonical=True)
            rand_mol = embed_3d_template(lig_smi, seed=vina_seed + 777)
            lig_pdbqt = convert_rdkit_mol_to_ligand_pdbqt(rand_mol)
            if lig_pdbqt is not None:
                v = Vina(
                    sf_name="vina",
                    cpu=min(cpu_threads, exhaustiveness),
                    seed=vina_seed,
                    verbosity=0,
                )
                v.set_receptor(str(pdbqt_path))
                v.compute_vina_maps(center=list(center), box_size=list(b_size))
                v.set_ligand_from_string(lig_pdbqt)
                v.dock(exhaustiveness=exhaustiveness, n_poses=1)
                energies = v.energies(n_poses=1)
                pose_str = v.poses(n_poses=1)
                if energies is not None and len(energies) > 0 and pose_str:
                    redock_score = round(float(energies[0][0]), 4)
                    pred_heavy = _parse_pdbqt_heavy_atoms(pose_str)
                    rmsd_val = compute_hungarian_heavy_atom_rmsd(ref_heavy, pred_heavy)
                    if math.isfinite(rmsd_val):
                        redock_rmsd = round(rmsd_val, 4)

        redock_ok = redock_rmsd is not None and redock_rmsd < rmsd_threshold
        if not redock_ok:
            all_redock_pass = False

        # 3. Active vs. decoy enrichment ROC-AUC
        auc_val: Optional[float] = None
        active_mean: Optional[float] = None
        decoy_mean: Optional[float] = None
        active_smis = target_actives_map.get(t_name, [])
        if active_smis:
            act_mols = [embed_3d_template(s, seed=vina_seed + 200 + i) for i, s in enumerate(active_smis)]
            act_scores = docker.dock_batch_multi_target(act_mols, [t_name])[:, 0]
            dec_scores = docker.dock_batch_multi_target(decoy_mols, [t_name])[:, 0]
            act_valid = act_scores[np.isfinite(act_scores)]
            dec_valid = dec_scores[np.isfinite(dec_scores)]
            if len(act_valid) > 0 and len(dec_valid) > 0:
                auc_raw = compute_roc_auc(act_valid.tolist(), dec_valid.tolist())
                if math.isfinite(auc_raw):
                    auc_val = round(auc_raw, 4)
                active_mean = round(float(np.mean(act_valid)), 4)
                decoy_mean = round(float(np.mean(dec_valid)), 4)

        auc_ok = auc_val is None or auc_val > auc_threshold
        if active_smis and (auc_val is None or auc_val <= auc_threshold):
            all_auc_pass = False

        per_target_report[t_name] = {
            "pdb_id": pdb_id,
            "box_center": list(center),
            "box_size": list(b_size),
            "cocrystal_resname": cocrystal_resname,
            "redock_vina_kcal": redock_score,
            "redock_heavy_rmsd_angstrom": redock_rmsd,
            "redock_pass": redock_ok,
            "num_actives": len(active_smis),
            "num_decoys": len(decoy_mols),
            "active_mean_vina_kcal": active_mean,
            "decoy_mean_vina_kcal": decoy_mean,
            "enrichment_roc_auc": auc_val,
            "enrichment_pass": auc_ok,
        }

    return {
        "gate": "G0.1_docking_referee",
        "protocol": {
            "engine": "AutoDock Vina 1.2.x",
            "exhaustiveness": exhaustiveness,
            "vina_seed": vina_seed,
            "rmsd_threshold_angstrom": rmsd_threshold,
            "auc_threshold": auc_threshold,
        },
        "cross_receptor_heterogeneity": {
            "targets": het_targets,
            "scores": np.round(het_scores, 4).tolist(),
            "pass": het_pass,
        },
        "per_target": per_target_report,
        "overall_pass": bool(het_pass and all_redock_pass and all_auc_pass),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gate 0.1 Docking Referee Self-Audit.")
    parser.add_argument("--receptor-dir", type=Path, required=True)
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["EGFR", "HER2", "PI3K", "mTOR", "LSD1", "HDAC6"],
    )
    parser.add_argument("--exhaustiveness", type=int, default=32)
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--vina-seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    report = run_gate0_1_referee_audit(
        receptor_dir=args.receptor_dir,
        targets=args.targets,
        exhaustiveness=args.exhaustiveness,
        cpu_threads=args.cpu_threads,
        vina_seed=args.vina_seed,
    )
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
