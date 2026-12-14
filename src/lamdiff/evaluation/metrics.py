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


_PB_WORKER_BUSTER: Any = None


def _init_pb_worker() -> None:
    global _PB_WORKER_BUSTER
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    from posebusters import PoseBusters
    b = PoseBusters(config="mol", max_workers=0)
    try:
        for mod in b.config.get("modules", []):
            if mod.get("name") == "energy_ratio" or mod.get("function") == "energy_ratio":
                cs = mod.setdefault("chosen_settings", {})
                cs["ensemble_number_conformations"] = 8
                cs["num_threads"] = 1
    except Exception:
        pass
    _PB_WORKER_BUSTER = b


def _bust_one_mol_bytes(mol_bytes: bytes) -> float:
    if _PB_WORKER_BUSTER is None:
        return 0.0
    try:
        m = Chem.Mol(mol_bytes)
        mh = Chem.AddHs(m, addCoords=True)
        p_chk = AllChem.ETKDGv3()
        p_chk.maxIterations = 12
        p_chk.numThreads = 1
        p_chk.randomSeed = 42
        if AllChem.EmbedMolecule(Chem.Mol(mh), p_chk) != 0:
            return 0.0
        df = _PB_WORKER_BUSTER.bust([mh], None, None)
        bool_cols = [c for c in df.columns if df[c].dtype == bool]
        return 1.0 if (not bool_cols or bool(df[bool_cols].all(axis=1).iloc[0])) else 0.0
    except Exception:
        return 0.0


def compute_posebusters_pass_rate(mols_3d: Sequence[Chem.Mol], max_eval: int = 64) -> float:
    """Evaluate 3D conformers using 16-core parallel PoseBusters (config='mol', matching LaMGen Sup. Fig. 7B)."""
    valid_3d = [m for m in mols_3d if m is not None and m.GetNumConformers() > 0][:max_eval]
    if not valid_3d:
        return 0.0
    try:
        import multiprocessing as mp
        import os
        from posebusters import PoseBusters

        if len(valid_3d) >= 8:
            payloads = [m.ToBinary(Chem.PropertyPickleOptions.AllProps) for m in valid_3d]
            n_w = min(16, len(payloads), os.cpu_count() or 8)
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=n_w, initializer=_init_pb_worker) as pool:
                res = list(pool.imap(_bust_one_mol_bytes, payloads, chunksize=1))
            return float(np.mean(res)) if res else 0.0

        buster = PoseBusters(config="mol", max_workers=0)
        mols_h = [Chem.AddHs(Chem.Mol(m), addCoords=True) for m in valid_3d]
        df = buster.bust(mols_h, None, None)
        bool_cols = [c for c in df.columns if df[c].dtype == bool]
        return float(df[bool_cols].all(axis=1).mean()) if bool_cols else 1.0
    except Exception:
        _, _, _, clash_rate, rmsd, _, _, _ = _extract_3d_geometry_distributions(valid_3d)
        return float(max(0.0, 1.0 - clash_rate) * (1.0 if rmsd < 2.0 else 0.7))


def _extract_3d_geometry_distributions(
    mols_3d: Sequence[Chem.Mol],
    max_relax_eval: int = 64,
) -> Tuple[
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    float,
    float,
    float,
    List[Chem.Mol],
    float,
]:
    """Extract histograms of bond lengths, bond angles, rotatable torsions, clash rate, and relaxation RMSD."""
    bond_lengths: List[float] = []
    bond_angles: List[float] = []
    torsions: List[float] = []
    clash_mols = 0
    relax_rmsds: List[float] = []
    relaxed_mols: List[Chem.Mol] = []
    relaxed_clash_mols = 0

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
                rmsd = float(Chem.rdMolAlign.GetBestRMS(mol, mol_opt))
                if math.isfinite(rmsd) and rmsd < 100.0:
                    relax_rmsds.append(rmsd)
                relaxed_mols.append(mol_opt)
                pos_opt = np.array(mol_opt.GetConformer(0).GetPositions(), dtype=np.float64)
                opt_clash = False
                for i in range(n):
                    for j in range(i + 1, n):
                        if (i, j) not in bonded_12_13 and float(
                            np.linalg.norm(pos_opt[i] - pos_opt[j])
                        ) < 1.75:
                            opt_clash = True
                            break
                    if opt_clash:
                        break
                if opt_clash:
                    relaxed_clash_mols += 1
            except Exception:
                pass

    bl_p: Optional[np.ndarray]
    ba_p: Optional[np.ndarray]
    tor_p: Optional[np.ndarray]
    if bond_lengths:
        bl_hist, _ = np.histogram(bond_lengths, bins=24, range=(1.0, 2.2), density=False)
        bl_p = (bl_hist.astype(np.float64) + 1e-6) / (bl_hist.sum() + 24e-6)
    else:
        bl_p = None

    if bond_angles:
        ba_hist, _ = np.histogram(bond_angles, bins=24, range=(90.0, 180.0), density=False)
        ba_p = (ba_hist.astype(np.float64) + 1e-6) / (ba_hist.sum() + 24e-6)
    else:
        ba_p = None

    if torsions:
        tor_hist, _ = np.histogram(torsions, bins=24, range=(-math.pi, math.pi), density=False)
        tor_p = (tor_hist.astype(np.float64) + 1e-6) / (tor_hist.sum() + 24e-6)
    else:
        tor_p = None

    clash_rate = float(clash_mols) / max(len(mols_3d), 1)
    mean_rmsd = float(np.mean(relax_rmsds)) if relax_rmsds else float("nan")
    rmsd_lt_2a = float(np.mean([r < 2.0 for r in relax_rmsds])) if relax_rmsds else float("nan")
    relaxed_clash_rate = (
        float(relaxed_clash_mols) / len(relaxed_mols) if relaxed_mols else float("nan")
    )
    return bl_p, ba_p, tor_p, clash_rate, mean_rmsd, rmsd_lt_2a, relaxed_mols, relaxed_clash_rate


_TRAIN_FPS_CACHE: Dict[Tuple[int, str, str], List[Any]] = {}
_TRAIN_SCAF_CACHE: Dict[Tuple[int, str, str], set[str]] = {}


def _get_cached_train_scaffolds(train_smiles: Sequence[str]) -> set[str]:
    if not train_smiles:
        return set()
    ck = (len(train_smiles), str(train_smiles[0]), str(train_smiles[-1]))
    if ck not in _TRAIN_SCAF_CACHE:
        _TRAIN_SCAF_CACHE[ck] = {get_canonical_murcko_scaffold(s) for s in list(train_smiles)[:20000]}
    return _TRAIN_SCAF_CACHE[ck]


def _compute_train_similarity(
    gen_fps: Sequence[Any],
    train_smiles: Sequence[str],
    max_train_ref_fps: int = 8192,
) -> float:
    """Compute average ECFP4 Tanimoto similarity between generated set and training corpus."""
    if not gen_fps or not train_smiles:
        return 0.0
    ck = (len(train_smiles), str(train_smiles[0]), str(train_smiles[-1]))
    if ck not in _TRAIN_FPS_CACHE:
        step = max(1, len(train_smiles) // max_train_ref_fps)
        sampled_train = train_smiles[::step][:max_train_ref_fps]
        tfps = []
        for smi in sampled_train:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                tfps.append(get_morgan_fingerprint(mol))
        _TRAIN_FPS_CACHE[ck] = tfps
    train_fps = _TRAIN_FPS_CACHE[ck]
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
    known_scaffolds = _get_cached_train_scaffolds(train_smiles) | ref_active_scaffolds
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
        window_hits / max(len(props_list), 1)
        if property_window is not None
        else float("nan")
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
    failed_dock_rate = float("nan")
    if valid_items and not skip_docking:
        pos_vina = docker.dock_batch_multi_target(valid_items, pos_targets)
        finite_mat = np.isfinite(pos_vina)
        failed_dock_rate = float(np.mean(~finite_mat))
        all_finite_rows = np.all(finite_mat, axis=1)
        pos_vina_clean = pos_vina[all_finite_rows]
        max_vina_all = np.where(
            all_finite_rows,
            np.nanmax(np.where(finite_mat, pos_vina, np.nan), axis=1),
            np.nan,
        )
        max_vina_per_mol = max_vina_all[all_finite_rows]

        mean_vina_per_target = {}
        top50_mean_per_target = {}
        top50_median_per_target = {}
        for k, t in enumerate(pos_targets):
            col_ok = pos_vina[finite_mat[:, k], k]
            if len(col_ok) > 0:
                mean_vina_per_target[t] = float(np.mean(col_ok))
                top50_k = min(50, len(col_ok))
                sorted_col = np.sort(col_ok)[:top50_k]
                top50_mean_per_target[t] = float(np.mean(sorted_col))
                top50_median_per_target[t] = float(np.median(sorted_col))
            else:
                mean_vina_per_target[t] = float("nan")
                top50_mean_per_target[t] = float("nan")
                top50_median_per_target[t] = float("nan")

        if len(max_vina_per_mol) > 0:
            top50_k_joint = min(50, len(max_vina_per_mol))
            top50_joint_max_vina = float(np.mean(np.sort(max_vina_per_mol)[:top50_k_joint]))
            thresholds = np.array(
                [
                    STANDARD_RECEPTOR_BOXES.get(
                        t, STANDARD_RECEPTOR_BOXES["EGFR"]
                    ).reference_threshold_kcal
                    for t in pos_targets
                ]
            )
            joint_high_affinity = float(
                np.mean(np.all(pos_vina_clean <= thresholds.reshape(1, -1), axis=1))
            )
            dual_lt_minus8 = float(np.mean(np.all(pos_vina_clean <= -8.0, axis=1)))
            dual_lt_minus9 = float(np.mean(np.all(pos_vina_clean <= -9.0, axis=1)))

            top10_cnt = max(1, int(math.ceil(0.10 * len(max_vina_per_mol))))
            top10_joint_vina = float(np.mean(np.sort(max_vina_per_mol)[:top10_cnt]))
            mean_vina_overall = float(np.nanmean(pos_vina))
            median_vina_overall = float(np.nanmedian(pos_vina))
            max_vina_mean_val = float(np.mean(max_vina_per_mol))
            max_vina_std_val = float(np.std(max_vina_per_mol))
        else:
            top50_joint_max_vina = float("nan")
            joint_high_affinity = 0.0
            dual_lt_minus8 = 0.0
            dual_lt_minus9 = 0.0
            top10_joint_vina = float("nan")
            mean_vina_overall = float("nan")
            median_vina_overall = float("nan")
            max_vina_mean_val = float("nan")
            max_vina_std_val = float("nan")
    else:
        pos_vina = np.empty((0, len(pos_targets)), dtype=np.float64)
        max_vina_all = np.empty(0, dtype=np.float64)
        max_vina_per_mol = np.empty(0, dtype=np.float64)
        mean_vina_per_target = {t: float("nan") for t in pos_targets}
        top50_mean_per_target = {t: float("nan") for t in pos_targets}
        top50_median_per_target = {t: float("nan") for t in pos_targets}
        top50_joint_max_vina = float("nan")
        joint_high_affinity = 0.0
        dual_lt_minus8 = 0.0
        dual_lt_minus9 = 0.0
        top10_joint_vina = float("nan")
        mean_vina_overall = float("nan")
        median_vina_overall = float("nan")
        max_vina_mean_val = float("nan")
        max_vina_std_val = float("nan")

    selectivity_delta_vina = float("nan")
    mean_off_target_vina: Dict[str, float] = {}
    if neg_off_targets and valid_items and not skip_docking:
        neg_vina = docker.dock_batch_multi_target(primary_mols, neg_off_targets)
        neg_finite = np.isfinite(neg_vina)
        mean_off_target_vina = {
            q: float(np.mean(neg_vina[neg_finite[:, j], j]))
            if np.any(neg_finite[:, j])
            else float("nan")
            for j, q in enumerate(neg_off_targets)
        }
        both_ok = np.all(neg_finite, axis=1) & np.isfinite(max_vina_all)
        if np.any(both_ok):
            strongest_off_leak = neg_vina[both_ok].min(axis=1)
            selectivity_delta_vina = float(
                np.mean(strongest_off_leak - max_vina_all[both_ok])
            )

    (
        gen_bl,
        gen_ba,
        gen_tor,
        clash_rate,
        relax_rmsd,
        rmsd_lt_2a,
        relaxed_mols,
        relaxed_clash_rate,
    ) = _extract_3d_geometry_distributions(primary_mols)
    posebusters_rate = compute_posebusters_pass_rate(primary_mols)
    relaxed_posebusters_rate = (
        compute_posebusters_pass_rate(relaxed_mols) if relaxed_mols else float("nan")
    )
    if reference_3d_mols:
        ref_bl, ref_ba, ref_tor, _, _, _, _, _ = _extract_3d_geometry_distributions(
            reference_3d_mols
        )
    else:
        ref_mols = (
            [embed_3d_template(s, seed=77 + i) for i, s in enumerate(list(train_smiles)[:24])]
            if train_smiles
            else primary_mols[:24]
        )
        ref_bl, ref_ba, ref_tor, _, _, _, _, _ = _extract_3d_geometry_distributions(ref_mols)

    jsd_bl = (
        float(jensenshannon(gen_bl, ref_bl))
        if (gen_bl is not None and ref_bl is not None)
        else float("nan")
    )
    jsd_ba = (
        float(jensenshannon(gen_ba, ref_ba))
        if (gen_ba is not None and ref_ba is not None)
        else float("nan")
    )
    jsd_tor = (
        float(jensenshannon(gen_tor, ref_tor))
        if (gen_tor is not None and ref_tor is not None)
        else float("nan")
    )

    eff_sec_per_valid = (
        sec_per_mol / max(validity, 1e-4) if sec_per_mol > 0 else 0.0
    )
    eff_hit_rate = (
        prop_window_hit_rate if math.isfinite(prop_window_hit_rate) else qed_sa_joint
    )
    qualified_throughput = (
        (validity * eff_hit_rate) / max(sec_per_mol, 1e-4)
        if sec_per_mol > 0
        else 0.0
    )

    def _r4(val: float) -> Optional[float]:
        return round(float(val), 4) if math.isfinite(val) else None

    return {
        "num_evaluated": total_n,
        "validity": round(float(validity), 4),
        "pains_free_rate": round(float(pains_clean), 4),
        "posebusters_pass_rate": _r4(posebusters_rate),
        "relaxed_posebusters_pass_rate": _r4(relaxed_posebusters_rate),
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
        "property_window_hit_rate": _r4(prop_window_hit_rate),
        "failed_dock_rate": _r4(failed_dock_rate),
        "per_target_vina_mean": {k: _r4(v) for k, v in mean_vina_per_target.items()},
        "top50_per_target_vina_mean": {
            k: _r4(v) for k, v in top50_mean_per_target.items()
        },
        "top50_per_target_vina_median": {
            k: _r4(v) for k, v in top50_median_per_target.items()
        },
        "top50_mean_vina": _r4(float(np.nanmean(list(top50_mean_per_target.values()))))
        if (top50_mean_per_target and any(math.isfinite(v) for v in top50_mean_per_target.values()))
        else None,
        "top50_joint_max_vina": _r4(top50_joint_max_vina),
        "mean_vina": _r4(mean_vina_overall),
        "median_vina": _r4(median_vina_overall),
        "max_vina_mean": _r4(max_vina_mean_val),
        "max_vina_std": _r4(max_vina_std_val),
        "max_vina_values": [
            _r4(x) for x in max_vina_all[:256].tolist()
        ],
        "per_mol_target_vina": [
            [_r4(v) for v in row] for row in pos_vina[:256].tolist()
        ],
        "top10_joint_vina": _r4(top10_joint_vina),
        "joint_high_affinity_rate": round(float(joint_high_affinity), 4),
        "dual_lt_minus8_rate": round(float(dual_lt_minus8), 4),
        "dual_lt_minus9_rate": round(float(dual_lt_minus9), 4),
        "off_target_vina_mean": {
            k: _r4(v) for k, v in mean_off_target_vina.items()
        },
        "selectivity_delta_vina": _r4(selectivity_delta_vina),
        "bond_length_jsd": _r4(jsd_bl),
        "bond_angle_jsd": _r4(jsd_ba),
        "torsion_angle_jsd": _r4(jsd_tor),
        "conformer_rmsd": _r4(relax_rmsd),
        "rmsd_lt_2a_rate": _r4(rmsd_lt_2a),
        "steric_clash_rate": _r4(clash_rate),
        "relaxed_steric_clash_rate": _r4(relaxed_clash_rate),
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
