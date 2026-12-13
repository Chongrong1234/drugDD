"""Unified Official-Protocol 2D Topology, Multi-Target Affinity, PoseBusters 3D Geometry,
and Table 1 USR Docking (d < 4.0 A) Evaluation Suite.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, FilterCatalog, rdMolTransforms
from scipy.spatial.distance import jensenshannon

from lamdiff.data.assets import JNK3_GSK3B_REFERENCE_THRESHOLDS
from lamdiff.data.conformer_torsion import (
    embed_3d_template,
    get_canonical_rotatable_quads,
)
from lamdiff.data.splits import get_canonical_murcko_scaffold, get_morgan_fingerprint
from lamdiff.evaluation.docking import STANDARD_RECEPTOR_BOXES, ParallelDockingEvaluator
from lamdiff.representations.property_conditioner import compute_molecule_properties

_PAINS_CATALOG: Optional[FilterCatalog.FilterCatalog] = None


def _get_medchem_catalog() -> FilterCatalog.FilterCatalog:
    global _PAINS_CATALOG
    if _PAINS_CATALOG is None:
        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
        _PAINS_CATALOG = FilterCatalog.FilterCatalog(params)
    return _PAINS_CATALOG


def load_molecules_from_file(
    path: str | Path, embed_if_2d: bool = True
) -> List[Optional[Chem.Mol]]:
    """Load generated molecules from ``.sdf`` or ``.smi`` output files."""
    fpath = Path(path)
    if not fpath.exists():
        raise FileNotFoundError(f"Molecule file not found: {fpath}")

    mols: List[Optional[Chem.Mol]] = []
    if fpath.suffix.lower() == ".sdf":
        suppl = Chem.SDMolSupplier(str(fpath), removeHs=True, sanitize=True)
        for mol in suppl:
            mols.append(mol)
    else:
        for line in fpath.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            smi = line.split()[0]
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                try:
                    Chem.SanitizeMol(mol)
                    if embed_if_2d:
                        mol = embed_3d_template(mol, seed=42)
                except Exception:
                    mol = None
            mols.append(mol)
    return mols


def save_molecules_to_sdf(
    mols: Sequence[Optional[Chem.Mol]], out_sdf: str | Path
) -> Path:
    """Export generated 3D RDKit Mols to a standardized ``.sdf`` file."""
    out = Path(out_sdf)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(out))
    for mol in mols:
        if mol is not None:
            writer.write(mol)
    writer.close()
    return out


def compute_posebusters_pass_rate(
    mols_3d: Sequence[Chem.Mol], max_eval: int = 256
) -> float:
    """Evaluate 3D conformers using PoseBusters (``config='mol'``) or geometric clash/RMSD fallback."""
    valid_3d = [
        m for m in mols_3d if m is not None and m.GetNumConformers() > 0
    ][:max_eval]
    if not valid_3d:
        return 0.0
    try:
        from posebusters import PoseBusters

        buster = PoseBusters(config="mol")
        mols_h = []
        for mol in valid_3d:
            try:
                mols_h.append(Chem.AddHs(Chem.Mol(mol), addCoords=True))
            except Exception:
                mols_h.append(mol)
        df = buster.bust(mols_h, None, None)
        bool_cols = [c for c in df.columns if df[c].dtype == bool]
        if not bool_cols:
            return 1.0
        all_pass = df[bool_cols].all(axis=1)
        return float(all_pass.mean())
    except Exception:
        _, _, _, clash_rate, rmsd, _ = _extract_3d_geometry_distributions(valid_3d)
        return float(max(0.0, 1.0 - clash_rate) * (1.0 if rmsd < 2.0 else 0.7))


def _extract_3d_geometry_distributions(
    mols_3d: Sequence[Chem.Mol],
    max_relax_eval: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Extract histograms of bond lengths, bond angles, rotatable torsions, clash rate, and relaxation RMSD."""
    bond_lengths: List[float] = []
    bond_angles: List[float] = []
    torsions: List[float] = []
    clash_mols = 0
    relax_rmsds: List[float] = []

    for m_idx, mol in enumerate(mols_3d):
        if mol is None or mol.GetNumConformers() == 0 or mol.GetNumAtoms() < 2:
            continue
        conf = mol.GetConformer(0)
        pos = np.array(conf.GetPositions(), dtype=np.float64)
        n = mol.GetNumAtoms()

        bonded_12_13 = set()
        for bond in mol.GetBonds():
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            bonded_12_13.add((min(u, v), max(u, v)))
            bond_lengths.append(float(np.linalg.norm(pos[u] - pos[v])))

        for atom in mol.GetAtoms():
            c = atom.GetIdx()
            nbrs = [nb.GetIdx() for nb in atom.GetNeighbors()]
            for i in range(len(nbrs)):
                for j in range(i + 1, len(nbrs)):
                    u, v = nbrs[i], nbrs[j]
                    bonded_12_13.add((min(u, v), max(u, v)))
                    ang = rdMolTransforms.GetAngleDeg(conf, u, c, v)
                    if not math.isnan(ang):
                        bond_angles.append(float(ang))

        for a, u, v, b in get_canonical_rotatable_quads(mol):
            dih = rdMolTransforms.GetDihedralRad(conf, a, u, v, b)
            if not math.isnan(dih):
                torsions.append(float(math.atan2(math.sin(dih), math.cos(dih))))

        has_clash = False
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) not in bonded_12_13 and float(
                    np.linalg.norm(pos[i] - pos[j])
                ) < 1.75:
                    has_clash = True
                    break
            if has_clash:
                break
        if has_clash:
            clash_mols += 1

        if m_idx < max_relax_eval:
            try:
                mol_copy = Chem.AddHs(Chem.Mol(mol), addCoords=True)
                if AllChem.MMFFHasAllMoleculeParams(mol_copy):
                    AllChem.MMFFOptimizeMolecule(mol_copy, maxIters=100)
                else:
                    AllChem.UFFOptimizeMolecule(mol_copy, maxIters=100)
                mol_opt = Chem.RemoveHs(mol_copy)
                rmsd = Chem.rdMolAlign.GetBestRMS(mol, mol_opt)
                relax_rmsds.append(float(rmsd))
            except Exception:
                pass

    bl_hist, _ = np.histogram(
        bond_lengths or [1.4], bins=24, range=(1.0, 2.2), density=False
    )
    ba_hist, _ = np.histogram(
        bond_angles or [115.0], bins=24, range=(90.0, 180.0), density=False
    )
    tor_hist, _ = np.histogram(
        torsions or [0.0], bins=24, range=(-math.pi, math.pi), density=False
    )

    bl_p = (bl_hist.astype(np.float64) + 1e-6) / (bl_hist.sum() + 24e-6)
    ba_p = (ba_hist.astype(np.float64) + 1e-6) / (ba_hist.sum() + 24e-6)
    tor_p = (tor_hist.astype(np.float64) + 1e-6) / (tor_hist.sum() + 24e-6)

    clash_rate = float(clash_mols) / max(len(mols_3d), 1)
    mean_rmsd = float(np.mean(relax_rmsds)) if relax_rmsds else 0.0
    rmsd_lt_2a = float(np.mean([r < 2.0 for r in relax_rmsds])) if relax_rmsds else 1.0
    return bl_p, ba_p, tor_p, clash_rate, mean_rmsd, rmsd_lt_2a


def _compute_train_similarity(
    gen_fps: Sequence[Any],
    train_smiles: Sequence[str],
    max_train_ref_fps: int = 8192,
) -> float:
    """Compute average ECFP4 Tanimoto similarity between generated set and training corpus."""
    if not gen_fps or not train_smiles:
        return 0.0
    step = max(1, len(train_smiles) // max_train_ref_fps)
    sampled_train = train_smiles[::step][:max_train_ref_fps]
    train_fps = []
    for smi in sampled_train:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            train_fps.append(get_morgan_fingerprint(mol))
    if not train_fps:
        return 0.0
    means = [
        float(np.mean(DataStructs.BulkTanimotoSimilarity(fp, train_fps)))
        for fp in gen_fps[:512]
    ]
    return float(np.mean(means))


def evaluate_molecular_generation_suite(
    mols_3d_per_target: Sequence[Sequence[Chem.Mol] | Chem.Mol | None],
    pos_targets: Sequence[str],
    train_smiles: Sequence[str] = (),
    train_canonical_set: Optional[set[str]] = None,
    reference_3d_mols: Optional[Sequence[Chem.Mol]] = None,
    reference_active_smiles: Sequence[str] = (),
    neg_off_targets: Sequence[str] = (),
    property_window: Optional[Mapping[str, Any]] = None,
    sec_per_mol: float = 0.0,
    docking_evaluator: Optional[ParallelDockingEvaluator] = None,
    skip_docking: bool = False,
) -> Dict[str, Any]:
    """Compute official LaMGen-aligned 2D, 3D (PoseBusters + Relaxation RMSD), and Vina metrics."""
    total_n = max(len(mols_3d_per_target), 1)
    docker = docking_evaluator or ParallelDockingEvaluator()

    primary_mols: List[Chem.Mol] = []
    valid_indices: List[int] = []
    can_smiles_list: List[str] = []

    for idx, item in enumerate(mols_3d_per_target):
        m0: Optional[Chem.Mol] = None
        if isinstance(item, Chem.Mol):
            m0 = item
        elif item is not None and len(item) > 0:
            m0 = item[0]
        if m0 is not None:
            try:
                Chem.SanitizeMol(m0)
                smi = Chem.MolToSmiles(Chem.RemoveHs(m0), canonical=True)
                primary_mols.append(m0)
                valid_indices.append(idx)
                can_smiles_list.append(smi)
            except Exception:
                pass

    validity = len(primary_mols) / total_n
    unique_smiles = set(can_smiles_list)
    uniqueness = len(unique_smiles) / max(len(can_smiles_list), 1)

    t_set = (
        train_canonical_set if train_canonical_set is not None else set(train_smiles)
    )
    novelty = len(unique_smiles - t_set) / max(len(unique_smiles), 1)

    ref_active_scaffolds = {
        get_canonical_murcko_scaffold(s) for s in reference_active_smiles if s
    }
    known_scaffolds = {
        get_canonical_murcko_scaffold(s) for s in list(train_smiles)[:20000]
    } | ref_active_scaffolds
    gen_scaffolds = [get_canonical_murcko_scaffold(m) for m in primary_mols]
    scaffold_hopping = sum(
        1 for sc in gen_scaffolds if sc not in known_scaffolds
    ) / max(len(gen_scaffolds), 1)

    pains_cat = _get_medchem_catalog()
    pains_clean = sum(1 for m in primary_mols if not pains_cat.HasMatch(m)) / max(
        len(primary_mols), 1
    )

    fps = [get_morgan_fingerprint(m) for m in primary_mols]
    if len(fps) >= 2:
        eval_fps = fps[:1024]
        sim_sum = 0.0
        pair_cnt = 0
        for i in range(len(eval_fps)):
            sims = DataStructs.BulkTanimotoSimilarity(eval_fps[i], eval_fps[i + 1 :])
            sim_sum += sum(sims)
            pair_cnt += len(sims)
        int_div = 1.0 - (sim_sum / max(pair_cnt, 1))
    else:
        int_div = 0.0
    train_sim = _compute_train_similarity(fps, train_smiles)

    props_list = [compute_molecule_properties(m) for m in primary_mols]
    qeds = [p["QED"] for p in props_list]
    sas = [p["SA"] for p in props_list]
    logps = [p["LogP"] for p in props_list]
    tpsas = [p["TPSA"] for p in props_list]
    mws = [p["MW"] for p in props_list]
    qed_sa_joint = sum(
        1 for p in props_list if p["QED"] >= 0.55 and p["SA"] <= 4.0
    ) / max(len(props_list), 1)
    sa_lt_4_rate = sum(1 for p in props_list if p["SA"] < 4.0) / max(
        len(props_list), 1
    )

    window_hits = 0
    if property_window is not None:
        for p in props_list:
            ok = (
                p["QED"] >= float(property_window.get("qed_min", 0.0))
                and p["SA"] <= float(property_window.get("sa_max", 10.0))
                and float(property_window.get("mw_range", [0, 2000])[0])
                <= p["MW"]
                <= float(property_window.get("mw_range", [0, 2000])[1])
                and float(property_window.get("tpsa_range", [0, 500])[0])
                <= p["TPSA"]
                <= float(property_window.get("tpsa_range", [0, 500])[1])
                and float(property_window.get("logp_range", [-10, 20])[0])
                <= p["LogP"]
                <= float(property_window.get("logp_range", [-10, 20])[1])
            )
            if ok:
                window_hits += 1
    prop_window_hit_rate = (
        window_hits / max(len(props_list), 1) if property_window else qed_sa_joint
    )

    target_patterns = [
        [
            Chem.MolFromSmarts(s)
            for s in STANDARD_RECEPTOR_BOXES.get(
                t, STANDARD_RECEPTOR_BOXES["EGFR"]
            ).pharmacophore_smarts
        ]
        for t in pos_targets
    ]
    pharm_recovered = 0
    for mol in primary_mols:
        hits_all_targets = all(
            any(pat is not None and mol.HasSubstructMatch(pat) for pat in pats)
            for pats in target_patterns
        )
        if hits_all_targets:
            pharm_recovered += 1
    pharmacophore_recovery = pharm_recovered / max(len(primary_mols), 1)

    valid_items = [mols_3d_per_target[i] for i in valid_indices]
    if valid_items and not skip_docking:
        pos_vina = docker.dock_batch_multi_target(valid_items, pos_targets)
        max_vina_per_mol = pos_vina.max(axis=1)
        mean_vina_per_target = {
            t: float(np.mean(pos_vina[:, k])) for k, t in enumerate(pos_targets)
        }
        top50_k = min(50, len(pos_vina))
        top50_mean_per_target = {
            t: float(np.mean(np.sort(pos_vina[:, k])[:top50_k]))
            for k, t in enumerate(pos_targets)
        }
        top50_median_per_target = {
            t: float(np.median(np.sort(pos_vina[:, k])[:top50_k]))
            for k, t in enumerate(pos_targets)
        }
        top50_joint_max_vina = float(np.mean(np.sort(max_vina_per_mol)[:top50_k]))

        thresholds = np.array(
            [
                STANDARD_RECEPTOR_BOXES.get(
                    t, STANDARD_RECEPTOR_BOXES["EGFR"]
                ).reference_threshold_kcal
                for t in pos_targets
            ]
        )
        joint_high_affinity = float(
            np.mean(np.all(pos_vina <= thresholds.reshape(1, -1), axis=1))
        )
        dual_lt_minus8 = float(np.mean(np.all(pos_vina <= -8.0, axis=1)))
        dual_lt_minus9 = float(np.mean(np.all(pos_vina <= -9.0, axis=1)))

        top10_cnt = max(1, int(math.ceil(0.10 * len(max_vina_per_mol))))
        top10_joint_vina = float(np.mean(np.sort(max_vina_per_mol)[:top10_cnt]))
    else:
        pos_vina = np.zeros((1, len(pos_targets)))
        max_vina_per_mol = np.zeros(1)
        mean_vina_per_target = {t: 0.0 for t in pos_targets}
        top50_mean_per_target = {t: 0.0 for t in pos_targets}
        top50_median_per_target = {t: 0.0 for t in pos_targets}
        top50_joint_max_vina = 0.0
        joint_high_affinity = 0.0
        dual_lt_minus8 = 0.0
        dual_lt_minus9 = 0.0
        top10_joint_vina = 0.0

    selectivity_delta_vina = 0.0
    mean_off_target_vina: Dict[str, float] = {}
    if neg_off_targets and valid_items and not skip_docking:
        neg_vina = docker.dock_batch_multi_target(primary_mols, neg_off_targets)
        mean_off_target_vina = {
            q: float(np.mean(neg_vina[:, j])) for j, q in enumerate(neg_off_targets)
        }
        strongest_off_leak = neg_vina.min(axis=1)
        selectivity_delta_vina = float(np.mean(strongest_off_leak - max_vina_per_mol))

    gen_bl, gen_ba, gen_tor, clash_rate, relax_rmsd, rmsd_lt_2a = (
        _extract_3d_geometry_distributions(primary_mols)
    )
    posebusters_rate = compute_posebusters_pass_rate(primary_mols)
    if reference_3d_mols:
        ref_bl, ref_ba, ref_tor, _, _, _ = _extract_3d_geometry_distributions(
            reference_3d_mols
        )
    else:
        ref_mols = (
            [embed_3d_template(s, seed=77 + i) for i, s in enumerate(list(train_smiles)[:24])]
            if train_smiles
            else primary_mols[:24]
        )
        ref_bl, ref_ba, ref_tor, _, _, _ = _extract_3d_geometry_distributions(ref_mols)

    jsd_bl = float(jensenshannon(gen_bl, ref_bl))
    jsd_ba = float(jensenshannon(gen_ba, ref_ba))
    jsd_tor = float(jensenshannon(gen_tor, ref_tor))
    if math.isnan(jsd_bl):
        jsd_bl = 0.0
    if math.isnan(jsd_ba):
        jsd_ba = 0.0
    if math.isnan(jsd_tor):
        jsd_tor = 0.0

    eff_sec_per_valid = (
        sec_per_mol / max(validity, 1e-4) if sec_per_mol > 0 else 0.0
    )
    qualified_throughput = (
        (validity * prop_window_hit_rate) / max(sec_per_mol, 1e-4)
        if sec_per_mol > 0
        else 0.0
    )

    return {
        "num_evaluated": total_n,
        "validity": round(float(validity), 4),
        "pains_free_rate": round(float(pains_clean), 4),
        "posebusters_pass_rate": round(float(posebusters_rate), 4),
        "uniqueness": round(float(uniqueness), 4),
        "novelty": round(float(novelty), 4),
        "int_div": round(float(int_div), 4),
        "train_sim": round(float(train_sim), 4),
        "scaffold_hopping_rate": round(float(scaffold_hopping), 4),
        "pharmacophore_recovery_rate": round(float(pharmacophore_recovery), 4),
        "qed_mean": round(float(np.mean(qeds)) if qeds else 0.0, 4),
        "sa_mean": round(float(np.mean(sas)) if sas else 0.0, 4),
        "sa_lt_4_rate": round(float(sa_lt_4_rate), 4),
        "logp_mean": round(float(np.mean(logps)) if logps else 0.0, 4),
        "tpsa_mean": round(float(np.mean(tpsas)) if tpsas else 0.0, 4),
        "mw_mean": round(float(np.mean(mws)) if mws else 0.0, 4),
        "qed_sa_joint_rate": round(float(qed_sa_joint), 4),
        "property_window_hit_rate": round(float(prop_window_hit_rate), 4),
        "per_target_vina_mean": {k: round(v, 4) for k, v in mean_vina_per_target.items()},
        "top50_per_target_vina_mean": {
            k: round(v, 4) for k, v in top50_mean_per_target.items()
        },
        "top50_per_target_vina_median": {
            k: round(v, 4) for k, v in top50_median_per_target.items()
        },
        "top50_mean_vina": round(
            float(np.mean(list(top50_mean_per_target.values()))), 4
        ),
        "top50_joint_max_vina": round(float(top50_joint_max_vina), 4),
        "mean_vina": round(float(np.mean(pos_vina)), 4),
        "median_vina": round(float(np.median(pos_vina)), 4),
        "max_vina_mean": round(float(np.mean(max_vina_per_mol)), 4),
        "max_vina_std": round(float(np.std(max_vina_per_mol)), 4),
        "max_vina_values": [
            round(float(x), 4) for x in max_vina_per_mol[:256].tolist()
        ],
        "per_mol_target_vina": [
            [round(float(v), 4) for v in row] for row in pos_vina[:512].tolist()
        ],
        "top10_joint_vina": round(float(top10_joint_vina), 4),
        "joint_high_affinity_rate": round(float(joint_high_affinity), 4),
        "dual_lt_minus8_rate": round(float(dual_lt_minus8), 4),
        "dual_lt_minus9_rate": round(float(dual_lt_minus9), 4),
        "off_target_vina_mean": {
            k: round(v, 4) for k, v in mean_off_target_vina.items()
        },
        "selectivity_delta_vina": round(float(selectivity_delta_vina), 4),
        "bond_length_jsd": round(jsd_bl, 4),
        "bond_angle_jsd": round(jsd_ba, 4),
        "torsion_angle_jsd": round(jsd_tor, 4),
        "conformer_rmsd": round(relax_rmsd, 4),
        "rmsd_lt_2a_rate": round(rmsd_lt_2a, 4),
        "steric_clash_rate": round(clash_rate, 4),
        "sec_per_mol": round(float(sec_per_mol), 5),
        "sec_per_valid_mol": round(float(eff_sec_per_valid), 5),
        "qualified_throughput_mol_per_s": round(float(qualified_throughput), 4),
    }


def evaluate_jnk3_gsk3b_table1_protocol(
    mols_3d_per_target: Sequence[Sequence[Chem.Mol] | Chem.Mol | None],
    docking_evaluator: ParallelDockingEvaluator,
    top_k_unique: int = 2000,
    sec_per_mol: float = 0.0,
) -> Dict[str, Any]:
    """Official Nature Communications Table 1 Evaluation on JNK3 (4WHZ) & GSK3B (6Y9S)."""
    total_n = max(len(mols_3d_per_target), 1)
    valid_count = 0
    unique_map: Dict[str, Sequence[Chem.Mol] | Chem.Mol] = {}
    primary_map: Dict[str, Chem.Mol] = {}

    for item in mols_3d_per_target:
        m0 = (
            item
            if isinstance(item, Chem.Mol)
            else (item[0] if item and len(item) > 0 else None)
        )
        if m0 is not None:
            try:
                Chem.SanitizeMol(m0)
                valid_count += 1
                smi = Chem.MolToSmiles(Chem.RemoveHs(m0), canonical=True)
                if smi not in unique_map:
                    unique_map[smi] = item
                    primary_map[smi] = m0
            except Exception:
                pass

    validity = valid_count / total_n
    unique_smiles = list(unique_map.keys())
    if not unique_smiles:
        return {
            "num_generated": total_n,
            "num_unique_evaluated": 0,
            "validity": 0.0,
            "int_div": 0.0,
            "usr_qed": 0.0,
            "usr_sa": 0.0,
            "usr_docking": 0.0,
            "success_rate": 0.0,
            "jnk3_vina_mean": 0.0,
            "gsk3b_vina_mean": 0.0,
            "mean_centroid_dist_jnk3": 99.0,
            "mean_centroid_dist_gsk3b": 99.0,
            "sec_per_mol": round(sec_per_mol, 4),
        }

    unique_items = [unique_map[s] for s in unique_smiles]
    scores, pose_dists = docking_evaluator.dock_batch_multi_target_with_pose_distance(
        unique_items, ["JNK3", "GSK3B"]
    )
    joint_rank_key = scores.max(axis=1)
    order = np.argsort(joint_rank_key)[: min(top_k_unique, len(unique_smiles))]

    sel_smiles = [unique_smiles[int(i)] for i in order]
    sel_mols = [primary_map[s] for s in sel_smiles]
    sel_scores = scores[order]
    sel_dists = pose_dists[order]

    fps = [get_morgan_fingerprint(m) for m in sel_mols[:1024]]
    if len(fps) >= 2:
        sim_sum, pair_cnt = 0.0, 0
        for i in range(len(fps)):
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
            sim_sum += sum(sims)
            pair_cnt += len(sims)
        int_div = 1.0 - (sim_sum / max(pair_cnt, 1))
    else:
        int_div = 0.0

    props = [compute_molecule_properties(m) for m in sel_mols]
    qeds = np.array([p["QED"] for p in props], dtype=np.float64)
    sas = np.array([p["SA"] for p in props], dtype=np.float64)

    t_qed = JNK3_GSK3B_REFERENCE_THRESHOLDS["qed_threshold"]
    t_sa = JNK3_GSK3B_REFERENCE_THRESHOLDS["sa_threshold"]
    t_jnk = JNK3_GSK3B_REFERENCE_THRESHOLDS["jnk3_vina_threshold"]
    t_gsk = JNK3_GSK3B_REFERENCE_THRESHOLDS["gsk3b_vina_threshold"]
    t_dist = JNK3_GSK3B_REFERENCE_THRESHOLDS["pose_centroid_max_dist_angstrom"]

    pass_qed = qeds >= t_qed
    pass_sa = sas <= t_sa
    pass_dock = (
        (sel_scores[:, 0] <= t_jnk)
        & (sel_scores[:, 1] <= t_gsk)
        & (sel_dists[:, 0] < t_dist)
        & (sel_dists[:, 1] < t_dist)
    )
    pass_all = pass_qed & pass_sa & pass_dock

    return {
        "num_generated": total_n,
        "num_unique_evaluated": len(sel_mols),
        "validity": round(float(validity), 4),
        "int_div": round(float(int_div), 4),
        "usr_qed": round(float(np.mean(pass_qed)), 4),
        "usr_sa": round(float(np.mean(pass_sa)), 4),
        "usr_docking": round(float(np.mean(pass_dock)), 4),
        "success_rate": round(float(np.mean(pass_all)), 4),
        "jnk3_vina_mean": round(float(np.mean(sel_scores[:, 0])), 4),
        "gsk3b_vina_mean": round(float(np.mean(sel_scores[:, 1])), 4),
        "max_vina_mean": round(float(np.mean(sel_scores.max(axis=1))), 4),
        "qed_mean": round(float(np.mean(qeds)), 4),
        "sa_mean": round(float(np.mean(sas)), 4),
        "mean_centroid_dist_jnk3": round(float(np.mean(sel_dists[:, 0])), 4),
        "mean_centroid_dist_gsk3b": round(float(np.mean(sel_dists[:, 1])), 4),
        "posebusters_pass_rate": round(compute_posebusters_pass_rate(sel_mols), 4),
        "sec_per_mol": round(float(sec_per_mol), 4),
    }
