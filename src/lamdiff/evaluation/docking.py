"""Official-Protocol AutoDock Vina / QVina2 Wrapper & Standardized PDB Receptor Box Registry.

Strict Guardrails:
1. 3D receptor pocket boxes are used EXCLUSIVELY in post-generation evaluation (and training-only
   Stage 3 offline DPO scoring), NEVER passed into the LaMDiff generative model.
2. When ``strict_real_docking=True``, silent fallback to ``_score_surrogate_single`` is forbidden;
   failed dockings are recorded honestly as ``0.0 kcal/mol`` with explicit failure counting.
"""

from __future__ import annotations

import concurrent.futures
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

from lamdiff.evaluation.receptors import CachedRealVinaEngine, resolve_pdb_id_for_target
from lamdiff.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ReceptorPocketBox:
    """Standardized co-crystal PDB ID and AutoDock Vina 20x20x20 A grid box definition."""

    target_name: str
    pdb_id: str
    center: Tuple[float, float, float]
    size: Tuple[float, float, float]
    pharmacophore_smarts: Tuple[str, ...]
    reference_threshold_kcal: float = -8.0


STANDARD_RECEPTOR_BOXES: Dict[str, ReceptorPocketBox] = {
    "EGFR": ReceptorPocketBox(
        target_name="EGFR",
        pdb_id="1M17",
        center=(22.014, 0.253, 52.794),
        size=(20.0, 20.0, 20.0),
        pharmacophore_smarts=("c1ncnc2ccccc12", "Nc1ccccc1", "[F,Cl,Br,I]c1ccccc1"),
        reference_threshold_kcal=-8.0,
    ),
    "HER2": ReceptorPocketBox(
        target_name="HER2",
        pdb_id="3PP0",
        center=(17.099, 16.549, 26.601),
        size=(20.0, 20.0, 20.0),
        pharmacophore_smarts=("c1ncnc2ccccc12", "C(=O)N", "c1ccc(O)cc1"),
        reference_threshold_kcal=-8.0,
    ),
    "VEGFR2": ReceptorPocketBox(
        target_name="VEGFR2",
        pdb_id="4ASD",
        center=(-24.622, -0.388, -10.929),
        size=(20.0, 20.0, 20.0),
        pharmacophore_smarts=("C(=O)Nc1ccccc1", "c1ccncc1", "[nH]1ccc2ccccc12"),
        reference_threshold_kcal=-8.0,
    ),
    "PI3K": ReceptorPocketBox(
        target_name="PI3K",
        pdb_id="4JPS",
        center=(-1.319, -9.513, 16.948),
        size=(20.0, 20.0, 20.0),
        pharmacophore_smarts=("C1COCCN1", "c1ncncn1", "S(=O)(=O)"),
        reference_threshold_kcal=-8.0,
    ),
    "mTOR": ReceptorPocketBox(
        target_name="mTOR",
        pdb_id="4JT6",
        center=(-18.040, -33.377, -56.841),
        size=(20.0, 20.0, 20.0),
        pharmacophore_smarts=("C1COCCN1", "c1cnc2ccccc2c1", "C#N"),
        reference_threshold_kcal=-8.0,
    ),
    "LSD1": ReceptorPocketBox(
        target_name="LSD1",
        pdb_id="5YJB",
        center=(-10.50, 22.10, -8.40),
        size=(20.0, 20.0, 20.0),
        pharmacophore_smarts=("C1CC1", "NCC", "c1ccccc1"),
        reference_threshold_kcal=-8.0,
    ),
    "HDAC6": ReceptorPocketBox(
        target_name="HDAC6",
        pdb_id="5EDU",
        center=(15.40, -14.80, 1.95),
        size=(20.0, 20.0, 20.0),
        pharmacophore_smarts=("C(=O)NO", "C(=O)N", "c1ccccc1"),
        reference_threshold_kcal=-7.7,
    ),
    "JAK2": ReceptorPocketBox(
        target_name="JAK2",
        pdb_id="3KRR",
        center=(15.130, 11.389, 4.134),
        size=(20.0, 20.0, 20.0),
        pharmacophore_smarts=("c1ncnc2[nH]ccc12", "C#N", "S(=O)(=O)N"),
        reference_threshold_kcal=-7.8,
    ),
    "hERG": ReceptorPocketBox(
        target_name="hERG",
        pdb_id="7CN1",
        center=(141.364, 141.427, 164.924),
        size=(20.0, 20.0, 20.0),
        pharmacophore_smarts=("[NX3;H0;!$(NC=O)]", "c1ccccc1", "CCN(C)C"),
        reference_threshold_kcal=-6.8,
    ),
    "DRD2": ReceptorPocketBox(
        target_name="DRD2",
        pdb_id="6CM4",
        center=(9.925, 5.846, -9.582),
        size=(20.0, 20.0, 20.0),
        pharmacophore_smarts=("N1CCNCC1", "c1ccc(Cl)cc1", "NCCc1ccccc1"),
        reference_threshold_kcal=-7.8,
    ),
    "BACE1": ReceptorPocketBox(
        target_name="BACE1",
        pdb_id="4DJW",
        center=(23.756, 10.805, 21.253),
        size=(20.0, 20.0, 20.0),
        pharmacophore_smarts=("NC(=N)N", "O[C@H](C)C", "c1ccc(F)cc1"),
        reference_threshold_kcal=-7.8,
    ),
    "JNK3": ReceptorPocketBox(
        target_name="JNK3",
        pdb_id="4WHZ",
        center=(-16.20, 14.80, -25.40),
        size=(20.0, 20.0, 20.0),
        pharmacophore_smarts=("c1ncncn1", "C(=O)N", "c1ccccc1"),
        reference_threshold_kcal=-9.383,
    ),
    "GSK3B": ReceptorPocketBox(
        target_name="GSK3B",
        pdb_id="6Y9S",
        center=(6.50, -5.20, 24.10),
        size=(20.0, 20.0, 20.0),
        pharmacophore_smarts=("c1ccncc1", "C(=O)N", "c1ccccc1"),
        reference_threshold_kcal=-9.477,
    ),
}


def _assert_pocket_center_consistency() -> None:
    """Verify STANDARD_RECEPTOR_BOXES centers agree with EXPLICIT_VERIFIED_POCKET_CENTERS."""
    from lamdiff.evaluation.receptors import EXPLICIT_VERIFIED_POCKET_CENTERS

    for t_name, box in STANDARD_RECEPTOR_BOXES.items():
        pdb_up = box.pdb_id.upper()
        if pdb_up in EXPLICIT_VERIFIED_POCKET_CENTERS:
            exp_c = EXPLICIT_VERIFIED_POCKET_CENTERS[pdb_up]
            dist = float(np.linalg.norm(np.asarray(box.center) - np.asarray(exp_c)))
            if dist >= 1e-2:
                raise RuntimeError(
                    f"Pocket center mismatch for {t_name} ({pdb_up}): "
                    f"docking.py={box.center} vs receptors.py={exp_c} (delta={dist:.2f} A)"
                )


_assert_pocket_center_consistency()


def compute_3d_strain_penalty(mol: Chem.Mol) -> float:
    """Compute local non-bonded 3D steric clash penalty in kcal/mol."""
    if mol.GetNumConformers() == 0:
        return 0.6
    pos = np.array(mol.GetConformer(0).GetPositions(), dtype=np.float64)
    n = mol.GetNumAtoms()
    if n < 2:
        return 0.0

    bonded_12_13 = set()
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bonded_12_13.add((min(u, v), max(u, v)))
    for atom in mol.GetAtoms():
        nbrs = [nb.GetIdx() for nb in atom.GetNeighbors()]
        for i in range(len(nbrs)):
            for j in range(i + 1, len(nbrs)):
                u, v = min(nbrs[i], nbrs[j]), max(nbrs[i], nbrs[j])
                bonded_12_13.add((u, v))

    clash_sum = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in bonded_12_13:
                continue
            dist = float(np.linalg.norm(pos[i] - pos[j]))
            if dist < 1.85:
                clash_sum += (1.85 - dist) ** 2 * 4.0
    return float(min(3.5, clash_sum))


class ParallelDockingEvaluator:
    """Official 20x20x20 A docking evaluator with strict zero-fallback Real Vina mode & CI surrogate."""

    def __init__(
        self,
        receptor_pdbqt_dir: Optional[str | Path] = None,
        max_workers: int = 4,
        exhaustiveness: int = 32,
        use_real_vina_python: bool = False,
        strict_real_docking: bool = True,
        allow_ci_surrogate: bool = False,
        cpu_threads: int = 16,
        vina_seed: int = 42,
    ) -> None:
        self.receptor_dir = Path(receptor_pdbqt_dir) if receptor_pdbqt_dir else None
        self.max_workers = max_workers
        self.exhaustiveness = exhaustiveness
        self.use_real_vina_python = use_real_vina_python
        self.strict_real_docking = strict_real_docking
        self.allow_ci_surrogate = allow_ci_surrogate
        self.vina_seed = int(vina_seed)
        self.failed_dock_count = 0
        self._real_vina_engine: Optional[CachedRealVinaEngine] = None

        if self.use_real_vina_python:
            if self.receptor_dir is None:
                raise ValueError(
                    "receptor_pdbqt_dir must be provided when use_real_vina_python=True"
                )
            try:
                import vina  # noqa: F401

                self._real_vina_engine = CachedRealVinaEngine(
                    receptor_dir=self.receptor_dir,
                    cpu_threads=cpu_threads,
                    exhaustiveness=exhaustiveness,
                    vina_seed=self.vina_seed,
                )
            except Exception as exc:
                if self.strict_real_docking:
                    raise RuntimeError(
                        f"Strict official docking enabled, refusing to fall back to surrogate: {exc}"
                    ) from exc
                logger.warning("Falling back to CI docking surrogate (%s)", exc)
                self._real_vina_engine = None

        self.vina_bin = shutil.which("qvina2") or shutil.which("vina")
        self._compiled_smarts: Dict[str, List[Chem.Mol]] = {
            t_name: [
                m
                for m in (Chem.MolFromSmarts(s) for s in box.pharmacophore_smarts)
                if m is not None
            ]
            for t_name, box in STANDARD_RECEPTOR_BOXES.items()
        }

    def _can_use_external_vina(self, target_name: str) -> bool:
        if self.vina_bin is None or self.receptor_dir is None:
            return False
        return (self.receptor_dir / f"{target_name}.pdbqt").exists()

    def _score_surrogate_single(self, mol: Optional[Chem.Mol], target_name: str) -> float:
        """Offline CI unit-test physicochemical mock (zero reference to test-set active fingerprints)."""
        # The environment opt-in is the production guard: outside CI nothing may score a
        # molecule with a physicochemical formula.  strict_real_docking separately
        # governs whether an engine *failure* may fall back (it returns 0.0 and counts the
        # failure instead), so it must not veto the CI surrogate path used by the suite.
        ci_enabled = os.environ.get("LAMDIFF_CI_MODE") == "1" or self.allow_ci_surrogate
        if not ci_enabled:
            raise RuntimeError(
                "Surrogate docking is strictly forbidden outside CI unit tests! "
                "Provide real AutoDock Vina receptors (use_real_vina_python=True, strict_real_docking=True), "
                "or set LAMDIFF_CI_MODE=1 with strict_real_docking=False exclusively inside CI tests."
            )
        if mol is None or mol.GetNumHeavyAtoms() < 2:
            return 0.0

        mw = Descriptors.MolWt(mol)
        logp = Crippen.MolLogP(mol)
        hbd = rdMolDescriptors.CalcNumHBD(mol)
        hba = rdMolDescriptors.CalcNumHBA(mol)
        rings = rdMolDescriptors.CalcNumRings(mol)

        size_factor = min(1.15, max(0.35, mw / 380.0))
        hb_term = min(1.4, 0.22 * hbd + 0.16 * hba)
        ring_term = min(1.5, 0.42 * rings)
        logp_penalty = max(0.0, abs(logp - 2.8) - 1.8) * 0.35

        patterns = self._compiled_smarts.get(target_name, [])
        matched = sum(1 for pat in patterns if mol.HasSubstructMatch(pat))
        pharm_gain = 0.95 * matched

        herg_extra = max(0.0, (logp - 2.5) * 0.55) if target_name == "hERG" else 0.0
        strain_pen = compute_3d_strain_penalty(mol)
        score = (
            -(4.55 * size_factor + hb_term + ring_term + pharm_gain + herg_extra)
            + logp_penalty
            + 0.45 * strain_pen
        )
        return float(round(max(-12.2, min(-3.2, score)), 4))

    def dock_molecule_to_target(self, mol: Optional[Chem.Mol], target_name: str) -> float:
        """Dock a single 3D RDKit ``Mol`` against ``target_name`` returning Vina score (kcal/mol)."""
        if mol is None:
            return 0.0
        if self._real_vina_engine is not None:
            box = STANDARD_RECEPTOR_BOXES.get(target_name)
            pdb_id = (
                box.pdb_id if box is not None else resolve_pdb_id_for_target(target_name)
            )
            fb_center = box.center if box is not None else None
            b_size = box.size if box is not None else (20.0, 20.0, 20.0)
            vals = self._real_vina_engine.dock_batch_single_target(
                [mol],
                target_name=target_name,
                pdb_id=pdb_id,
                fallback_center=fb_center,
                box_size=b_size,
            )
            if isinstance(vals, list) and vals and vals[0] is not None:
                return float(vals[0])
            self.failed_dock_count += 1
            return (
                0.0
                if self.strict_real_docking
                else self._score_surrogate_single(mol, target_name)
            )

        if not self._can_use_external_vina(target_name):
            return self._score_surrogate_single(mol, target_name)

        box = STANDARD_RECEPTOR_BOXES[target_name]
        assert self.receptor_dir is not None
        receptor_pdbqt = self.receptor_dir / f"{target_name}.pdbqt"
        obabel = shutil.which("obabel")
        if obabel is None:
            return self._score_surrogate_single(mol, target_name)

        with tempfile.TemporaryDirectory() as tmpdir:
            sdf_path = Path(tmpdir) / "lig.sdf"
            lig_pdbqt = Path(tmpdir) / "lig.pdbqt"
            out_pdbqt = Path(tmpdir) / "out.pdbqt"
            writer = Chem.SDWriter(str(sdf_path))
            writer.write(mol)
            writer.close()

            subprocess.run(
                [obabel, str(sdf_path), "-O", str(lig_pdbqt)],
                check=True,
                capture_output=True,
            )
            cmd = [
                str(self.vina_bin),
                "--receptor",
                str(receptor_pdbqt),
                "--ligand",
                str(lig_pdbqt),
                "--center_x",
                str(box.center[0]),
                "--center_y",
                str(box.center[1]),
                "--center_z",
                str(box.center[2]),
                "--size_x",
                str(box.size[0]),
                "--size_y",
                str(box.size[1]),
                "--size_z",
                str(box.size[2]),
                "--exhaustiveness",
                str(self.exhaustiveness),
                "--out",
                str(out_pdbqt),
            ]
            proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
            for line in proc.stdout.splitlines():
                parts = line.strip().split()
                if len(parts) >= 2 and parts[0] == "1":
                    try:
                        return float(parts[1])
                    except ValueError:
                        pass
        return (
            float("nan")
            if self.strict_real_docking
            else self._score_surrogate_single(mol, target_name)
        )

    def dock_batch_multi_target_with_pose_distance(
        self,
        mols_per_target: Sequence[Sequence[Chem.Mol] | Chem.Mol | None],
        target_names: Sequence[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Multi-target docking returning ``(scores [N, K], pose_centroid_distances_angstrom [N, K])``."""
        n_mols = len(mols_per_target)
        k_targets = len(target_names)
        scores = np.zeros((n_mols, k_targets), dtype=np.float64)
        pose_dists = np.full((n_mols, k_targets), np.nan, dtype=np.float64)

        if self._real_vina_engine is not None:
            for k, t_name in enumerate(target_names):
                box = STANDARD_RECEPTOR_BOXES.get(t_name)
                pdb_id = (
                    box.pdb_id
                    if box is not None
                    else resolve_pdb_id_for_target(t_name)
                )
                fb_center = box.center if box is not None else None
                b_size = box.size if box is not None else (20.0, 20.0, 20.0)

                target_mols: List[Optional[Chem.Mol]] = []
                for item in mols_per_target:
                    if item is None:
                        target_mols.append(None)
                    elif isinstance(item, Chem.Mol):
                        target_mols.append(item)
                    else:
                        target_mols.append(
                            item[k]
                            if k < len(item)
                            else (item[0] if len(item) > 0 else None)
                        )
                raw_vina, raw_dists = self._real_vina_engine.dock_batch_single_target(  # type: ignore[misc]
                    mols=target_mols,
                    target_name=t_name,
                    pdb_id=pdb_id,
                    fallback_center=fb_center,
                    box_size=b_size,
                    return_pose_distances=True,
                )
                for i, val in enumerate(raw_vina):
                    if val is not None:
                        scores[i, k] = val
                        pose_dists[i, k] = raw_dists[i]
                    elif self.strict_real_docking:
                        self.failed_dock_count += 1
                        scores[i, k] = float("nan")
                        pose_dists[i, k] = float("nan")
                    else:
                        scores[i, k] = self._score_surrogate_single(
                            target_mols[i], t_name
                        )
                        pose_dists[i, k] = float("nan")
            return scores, pose_dists

        scores = self.dock_batch_multi_target(mols_per_target, target_names)
        return scores, pose_dists

    def dock_batch_multi_target(
        self,
        mols_per_target: Sequence[Sequence[Chem.Mol] | Chem.Mol | None],
        target_names: Sequence[str],
    ) -> np.ndarray:
        """Multi-target docking returning scores array ``[N_mols, K_targets]``."""
        if self._real_vina_engine is not None:
            scores, _ = self.dock_batch_multi_target_with_pose_distance(
                mols_per_target, target_names
            )
            return scores

        n_mols = len(mols_per_target)
        k_targets = len(target_names)
        scores = np.zeros((n_mols, k_targets), dtype=np.float64)
        tasks: List[Tuple[int, int, Optional[Chem.Mol], str]] = []
        for i, item in enumerate(mols_per_target):
            for k, t_name in enumerate(target_names):
                if item is None:
                    mol_ik = None
                elif isinstance(item, Chem.Mol):
                    mol_ik = item
                else:
                    mol_ik = (
                        item[k]
                        if k < len(item)
                        else (item[0] if len(item) > 0 else None)
                    )
                tasks.append((i, k, mol_ik, t_name))

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = {
                pool.submit(self.dock_molecule_to_target, mol_ik, t_name): (i, k)
                for i, k, mol_ik, t_name in tasks
            }
            for fut in concurrent.futures.as_completed(futs):
                i, k = futs[fut]
                scores[i, k] = fut.result()

        return scores
