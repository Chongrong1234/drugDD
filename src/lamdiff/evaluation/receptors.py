"""Official Holo-Crystal RCSB Receptor Registry, OpenBabel pH-7.4 AutoDock4 Protonation,
Active-Site Co-Crystal Ligand Centroid Calibrator, and Real C++ AutoDock Vina 1.2.7 Engine
with 3D Docked Pose Centroid Distance Tracking (d < 4.0 A for Official Table 1 USR Docking).
"""

from __future__ import annotations

import collections
import multiprocessing as mp
import os
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

OFFICIAL_RECEPTOR_PDB_MAP: Dict[str, str] = {
    "EGFR": "1M17",
    "HER2": "3PP0",
    "VEGFR2": "4ASD",
    "PI3K": "4JPS",
    "mTOR": "4JT6",
    "LSD1": "5YJB",
    "HDAC6": "5EDU",
    "JAK2": "3KRR",
    "hERG": "7CN1",
    "DRD2": "6CM4",
    "BACE1": "4DJW",
    "JNK3": "4WHZ",
    "GSK3B": "6Y9S",
    "P53779": "4WHZ",
    "P49841": "6Y9S",
    "P04626": "3PP0",
    "P42336": "4JPS",
    "P42345": "4JT6",
    "O60341": "5YJB",
    "Q9UBN7": "5EDU",
    "O60674": "3KRR",
    "Q12809": "7CN1",
    "P14416": "6CM4",
    "P56817": "4DJW",
    "O14717": "1G55",
    "O14757": "2YDJ",
    "O43451": "2QMJ",
    "O60760": "7JR8",
    "P00533": "1M17",
    "P01137": "8UDZ",
    "P02768": "2BXB",
    "P03366": "2HS1",
    "P03472": "2QWH",
    "P04150": "1NHZ",
    "P05023": "4HYT",
    "P05177": "2HI4",
    "P07550": "4LDO",
    "P07900": "3QDD",
    "P0A749": "3KQJ",
    "P0ABP8": "6XZ2",
    "P0AC13": "5U12",
    "P0AD68": "4BJP",
    "P0DP24": "8KA0",
    "P10696": "1EW2",
    "P11926": "7S3G",
    "P13637": "8D3U",
    "P14770": "3REZ",
    "P16444": "1ITU",
    "P21917": "5WIU",
    "P26358": "3SWR",
    "P27338": "2BYB",
    "P28223": "6A93",
    "P31327": "5DOU",
    "P35968": "4ASD",
    "P47870": "6X3T",
    "P48736": "3SD5",
    "P49327": "2PX6",
    "P50336": "3NKS",
    "P50859": "5JLC",
    "P51168": "6WTH",
    "P51788": "8TA2",
    "P54284": "7MIX",
    "P62136": "6ZEG",
    "P9WNL5": "3PTY",
    "P9WP31": "4C5C",
    "Q02880": "3QX3",
    "Q15125": "6OHU",
    "Q8II73": "6HY1",
    "Q969P6": "1K4T",
    "Q99808": "6OB7",
    "Q9BZX2": "1UEJ",
    "Q9NY46": "7W77",
    "Q9UBN4": "8WPL",
    "Q9UP95": "6KKR",
    "P24941": "1HCK",
    "P15056": "3OG7",
    "P00519": "2HYY",
    "P08581": "3DKF",
    "P31749": "3O96",
    "P09874": "5DS3",
    "P12931": "2SRC",
    "O14965": "2DWB",
}

EXPLICIT_VERIFIED_POCKET_CENTERS: Dict[str, Tuple[float, float, float]] = {
    "7CN1": (141.364, 141.427, 164.924),
    "1EW2": (36.524, 16.026, 10.955),
    "6WTH": (166.076, 133.958, 148.571),
}

IGNORE_SOLVENT_RESNAMES = {
    "HOH", "WAT", "DOD", "SO4", "PO4", "GOL", "EDO", "PEG", "PGE", "ACT", "ACE",
    "CL", "NA", "K", "IOD", "DMS", "BME", "TRS", "MES", "NAG", "NDG", "MAN", "BMA",
    "FUC", "GAL", "SIA", "CIT", "MPD", "FMT", "NO3", "SCN", "2PE", "P6G", "1PE", "CLR", "Y01", "OLC", "OLA", "PLM", "PC1", "3PE", "POV", "LMT", "HEZ", "CHS", "BOG", "CDL", "PAM", "MYR", "STE",
}

CATALYTIC_METALS = {"ZN", "MG", "MN", "FE", "CA"}
CATALYTIC_COFACTORS = {"FAD", "FMN", "HEM", "HEC", "NAP", "NAD", "SAM", "SAH", "PLP"}

STANDARD_AMINO_ACIDS = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "HID", "HIE", "HIP",
    "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "MSE",
}

VALID_VINA_AD4_TYPES = {
    "C", "A", "N", "NA", "NS", "OA", "OS", "F", "Mg", "MG", "P", "SA", "S",
    "Cl", "CL", "Ca", "CA", "Mn", "MN", "Fe", "FE", "Zn", "ZN", "Br", "BR", "I", "HD", "H",
}

AROMATIC_RES_ATOMS = {
    "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TRP": {"CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "HIS": {"CG", "CD2", "CE1"},
    "HID": {"CG", "CD2", "CE1"},
    "HIE": {"CG", "CD2", "CE1"},
    "HIP": {"CG", "CD2", "CE1"},
}


def resolve_pdb_id_for_target(target_name: str) -> str:
    """Resolve canonical holo-crystal RCSB PDB ID for a named target or UniProt ID."""
    key = target_name.strip()
    if key in OFFICIAL_RECEPTOR_PDB_MAP:
        return OFFICIAL_RECEPTOR_PDB_MAP[key]
    base = key.split("_", 1)[0].strip()
    if base in OFFICIAL_RECEPTOR_PDB_MAP:
        return OFFICIAL_RECEPTOR_PDB_MAP[base]
    raise KeyError(f"No verified holo-crystal PDB registered for target: {target_name}")


def _infer_ad4_receptor_atom_type(resname: str, atom_name: str, element: str) -> str:
    el = element.strip().upper()
    aname = atom_name.strip().upper()
    rname = resname.strip().upper()
    if not el:
        el = "".join(c for c in aname if c.isalpha())[:1] or "C"

    if el == "C":
        if rname in AROMATIC_RES_ATOMS and aname in AROMATIC_RES_ATOMS[rname]:
            return "A "
        return "C "
    if el == "N":
        if rname in ("HIS", "HID", "HIE") and aname in ("ND1", "NE2"):
            return "NA"
        return "N "
    if el == "O":
        return "OA"
    if el == "S":
        return "S " if rname == "MET" else "SA"
    if el == "H":
        if aname.startswith(("H", "1H", "2H", "3H")) and not aname.startswith(
            ("HA", "HB", "HG1", "HG2", "HD1", "CB")
        ):
            return "HD"
        return "H "
    for m_up, m_ad4 in [
        ("ZN", "Zn"),
        ("MG", "Mg"),
        ("FE", "Fe"),
        ("MN", "Mn"),
        ("CA", "Ca"),
        ("CL", "Cl"),
        ("BR", "Br"),
    ]:
        if el == m_up:
            return m_ad4
    if el in ("P", "F", "I"):
        return f"{el} "
    return "C "


def _convert_clean_pdb_to_protonated_pdbqt(clean_pdb_text: str) -> Optional[str]:
    """Use OpenBabel C++ kernel to add pH-7.4 polar hydrogens, Gasteiger charges, and AD4 types."""
    try:
        from openbabel import openbabel as ob

        ob.obErrorLog.SetOutputLevel(0)
        conv = ob.OBConversion()
        if not conv.SetInAndOutFormats("pdb", "pdbqt"):
            return None
        conv.AddOption("r", ob.OBConversion.OUTOPTIONS)

        mol = ob.OBMol()
        if not conv.ReadString(mol, clean_pdb_text) or mol.NumAtoms() < 20:
            return None
        mol.AddHydrogens(False, True, 7.4)

        raw_pdbqt = conv.WriteString(mol)
        valid_lines: List[str] = []
        for ln in raw_pdbqt.splitlines():
            if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 77:
                ad4_tok = ln[77:].strip().split()[0] if ln[77:].strip() else ""
                if ad4_tok == "H":
                    continue
                if ad4_tok not in VALID_VINA_AD4_TYPES:
                    ln = ln[:77] + " C "
                valid_lines.append(ln)
            elif ln.startswith("TER"):
                valid_lines.append("TER")
        if len(valid_lines) >= 25:
            return "\n".join(valid_lines) + "\nTER\n"
    except Exception:
        return None
    return None


def download_and_prepare_receptor(
    target_name: str,
    pdb_id: str,
    fallback_center: Optional[Tuple[float, float, float]],
    receptor_dir: str | Path,
) -> Tuple[Path, Tuple[float, float, float]]:
    """Download RCSB holo-crystal PDB, locate bound-ligand pocket centroid, and build pH-7.4 .pdbqt."""
    rdir = Path(receptor_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    safe_tag = re.sub(r"[^A-Za-z0-9_.-]", "_", target_name)
    pdb_path = rdir / f"{pdb_id.upper()}.pdb"
    pdbqt_path = rdir / f"{safe_tag}_{pdb_id.upper()}_v2.pdbqt"
    box_txt = rdir / f"{safe_tag}_{pdb_id.upper()}_v2_center.txt"

    if pdbqt_path.exists() and pdbqt_path.stat().st_size > 2000 and box_txt.exists():
        vals = [float(x) for x in box_txt.read_text(encoding="utf-8").strip().split(",")]
        return pdbqt_path, (vals[0], vals[1], vals[2])

    if not pdb_path.exists() or pdb_path.stat().st_size < 1000:
        url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
        req = urllib.request.Request(
            url, headers={"User-Agent": "LaMDiff-OfficialDock/2.0"}
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            pdb_path.write_bytes(resp.read())

    raw_lines = pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    chain_atom_counts: Dict[str, int] = collections.Counter()
    het_clusters: Dict[Tuple[str, str, str], List[np.ndarray]] = collections.defaultdict(list)
    cofactor_clusters: Dict[Tuple[str, str, str], List[str]] = collections.defaultdict(list)
    metal_records: List[Tuple[str, np.ndarray, str]] = []
    chain_protein_lines: Dict[str, List[str]] = collections.defaultdict(list)
    chain_ca_coords: Dict[str, List[np.ndarray]] = collections.defaultdict(list)

    for ln in raw_lines:
        if ln.startswith("ENDMDL"):
            break
        rec = ln[:6].strip()
        if rec not in ("ATOM", "HETATM") or len(ln) < 54:
            continue
        altloc = ln[16]
        if altloc not in (" ", "A", "1"):
            continue

        resname = ln[17:20].strip().upper()
        chain_id = ln[21]
        resseq = ln[22:26].strip()
        atom_name = ln[12:16].strip().upper()
        element = (ln[76:78].strip() if len(ln) >= 78 else "").upper()
        if not element:
            element = "".join(c for c in atom_name if c.isalpha())[:1]

        try:
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
        except ValueError:
            continue
        pt = np.array([x, y, z], dtype=np.float64)

        if rec == "ATOM" and resname in STANDARD_AMINO_ACIDS:
            chain_atom_counts[chain_id] += 1
            chain_protein_lines[chain_id].append(ln)
            if atom_name == "CA":
                chain_ca_coords[chain_id].append(pt)
        elif rec == "HETATM":
            if resname in CATALYTIC_METALS or element in CATALYTIC_METALS:
                metal_records.append((chain_id, pt, ln))
            elif resname in CATALYTIC_COFACTORS:
                cofactor_clusters[(chain_id, resname, resseq)].append(ln)
            elif (
                resname not in IGNORE_SOLVENT_RESNAMES
                and resname not in STANDARD_AMINO_ACIDS
                and element != "H"
            ):
                het_clusters[(chain_id, resname, resseq)].append(pt)

    lig_candidates: List[Tuple[int, int, str, np.ndarray]] = []
    for (cid, _, _), pts in het_clusters.items():
        if 6 <= len(pts) <= 110:
            has_prot = 1 if chain_atom_counts.get(cid, 0) >= 250 else 0
            drug_score = 100 - abs(len(pts) - 28)
            lig_candidates.append((has_prot, drug_score, cid, np.mean(pts, axis=0)))

    primary_chain = (
        max(chain_atom_counts.items(), key=lambda kv: kv[1])[0]
        if chain_atom_counts
        else "A"
    )
    if pdb_id.upper() in EXPLICIT_VERIFIED_POCKET_CENTERS:
        best_center = EXPLICIT_VERIFIED_POCKET_CENTERS[pdb_id.upper()]
    elif lig_candidates:
        lig_candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
        lig_chain = lig_candidates[0][2]
        if chain_atom_counts.get(lig_chain, 0) >= 200:
            primary_chain = lig_chain
        c_arr = lig_candidates[0][3]
        best_center = (
            round(float(c_arr[0]), 3),
            round(float(c_arr[1]), 3),
            round(float(c_arr[2]), 3),
        )
    elif cofactor_clusters:
        first_cof_lines = next(iter(cofactor_clusters.values()))
        c_pts = [
            np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            for line in first_cof_lines
        ]
        c_arr = np.mean(c_pts, axis=0)
        best_center = (
            round(float(c_arr[0]), 3),
            round(float(c_arr[1]), 3),
            round(float(c_arr[2]), 3),
        )
    elif fallback_center is not None:
        best_center = fallback_center
    else:
        ca_pts = chain_ca_coords.get(primary_chain, [np.zeros(3)])
        c_arr = np.mean(ca_pts, axis=0)
        best_center = (
            round(float(c_arr[0]), 3),
            round(float(c_arr[1]), 3),
            round(float(c_arr[2]), 3),
        )

    center_np = np.array(best_center, dtype=np.float64)

    kept_pdb_lines: List[str] = []
    for cid, lines in chain_protein_lines.items():
        if cid == primary_chain:
            kept_pdb_lines.extend(lines)
        else:
            cas = chain_ca_coords.get(cid, [])
            if cas and min(float(np.linalg.norm(p - center_np)) for p in cas) <= 15.0:
                kept_pdb_lines.extend(lines)

    for _, m_pt, m_ln in metal_records:
        if float(np.linalg.norm(m_pt - center_np)) <= 16.0:
            kept_pdb_lines.append(m_ln)
    for _, cof_lns in cofactor_clusters.items():
        cof_pts = [
            np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            for line in cof_lns
        ]
        min_d = min(float(np.linalg.norm(p - center_np)) for p in cof_pts)
        if 2.2 <= min_d <= 15.0:
            kept_pdb_lines.extend(cof_lns)

    clean_pdb_str = "\n".join(kept_pdb_lines) + "\nEND\n"
    pdbqt_text = _convert_clean_pdb_to_protonated_pdbqt(clean_pdb_str)

    if pdbqt_text is None:
        fallback_lines: List[str] = []
        serial = 1
        for ln in kept_pdb_lines:
            rec = ln[:6].strip()
            atom_name = ln[12:16]
            resname = ln[17:20].strip().upper()
            chain_id = ln[21]
            resseq = ln[22:26].strip()
            element = ln[76:78].strip() if len(ln) >= 78 else ""
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
            ad4 = _infer_ad4_receptor_atom_type(resname, atom_name, element)
            if ad4 == "H ":
                continue
            coord_part = (
                f"{rec:<6s}{serial:5d} {atom_name:4s} {resname:3s} "
                f"{chain_id:1s}{resseq:>4s}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
            )
            fallback_lines.append(f"{coord_part:<70s}{0.000:6.3f} {ad4:<2s}")
            serial += 1
        pdbqt_text = "\n".join(fallback_lines) + "\nTER\n"

    pdbqt_path.write_text(pdbqt_text, encoding="utf-8")
    box_txt.write_text(
        f"{best_center[0]},{best_center[1]},{best_center[2]}\n", encoding="utf-8"
    )
    return pdbqt_path, best_center


def convert_rdkit_mol_to_ligand_pdbqt(mol: Chem.Mol) -> Optional[str]:
    """Convert a sanitized 3D RDKit Mol into a verified torsion-tree ligand PDBQT string via Meeko."""
    if mol is None or mol.GetNumHeavyAtoms() < 3 or mol.GetNumHeavyAtoms() > 85:
        return None
    try:
        import meeko
        from rdkit.Chem import Descriptors

        work = Chem.Mol(mol)
        Chem.SanitizeMol(work)
        if Descriptors.NumRadicalElectrons(work) > 0:
            return None
        frags = Chem.GetMolFrags(work, asMols=True, sanitizeFrags=True)
        if len(frags) > 1:
            work = max(frags, key=lambda m: m.GetNumHeavyAtoms())
            if work.GetNumHeavyAtoms() < 3:
                return None

        if work.GetNumConformers() == 0:
            work_h = Chem.AddHs(work)
            if AllChem.EmbedMolecule(work_h, AllChem.ETKDGv3()) != 0:
                return None
        else:
            pos = np.asarray(work.GetConformer(0).GetPositions(), dtype=np.float64)
            if not np.all(np.isfinite(pos)) or np.max(np.abs(pos)) > 900.0:
                return None
            work_h = Chem.AddHs(work, addCoords=True)
            pos_h = np.asarray(work_h.GetConformer(0).GetPositions(), dtype=np.float64)
            if not np.all(np.isfinite(pos_h)):
                work_h = Chem.AddHs(Chem.RemoveHs(work))
                if AllChem.EmbedMolecule(work_h, AllChem.ETKDGv3()) != 0:
                    return None

        prep = meeko.MoleculePreparation()
        setups = prep.prepare(work_h)
        if setups:
            pdbqt_str, is_ok, _ = meeko.PDBQTWriterLegacy.write_string(setups[0])
            if is_ok and pdbqt_str and "ROOT" in pdbqt_str and "ENDROOT" in pdbqt_str:
                lines = pdbqt_str.splitlines()
                n_br = sum(1 for l in lines if l.startswith("BRANCH "))
                n_ebr = sum(1 for l in lines if l.startswith("ENDBRANCH "))
                n_root_atoms = 0
                in_root = False
                for l in lines:
                    if l.startswith("ROOT"):
                        in_root = True
                    elif l.startswith("ENDROOT"):
                        in_root = False
                    elif in_root and l.startswith(("ATOM  ", "HETATM")):
                        n_root_atoms += 1
                if n_br == n_ebr and n_root_atoms >= 1:
                    return pdbqt_str
    except Exception:
        return None
    return None


def extract_pose_centroid_from_pdbqt(pose_pdbqt: str) -> Optional[np.ndarray]:
    """Parse heavy-atom 3D coordinates of top docked Vina pose and return its ``[3]`` centroid."""
    pts: List[List[float]] = []
    for ln in pose_pdbqt.splitlines():
        if ln.startswith("ENDMDL"):
            break
        if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
            ad4 = ln[77:].strip() if len(ln) > 77 else ""
            if ad4 in ("H", "HD"):
                continue
            try:
                pts.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            except ValueError:
                continue
    if not pts:
        return None
    return np.mean(np.asarray(pts, dtype=np.float64), axis=0)


_VINA_WORKER_OBJ: Any = None
_VINA_WORKER_REF_CENTER: Optional[np.ndarray] = None
_VINA_WORKER_EXHAUST: int = 32
_VINA_WORKER_RET_DIST: bool = False


def _init_parallel_vina_worker(
    pdbqt_path_str: str,
    center: Tuple[float, float, float],
    box_size: Tuple[float, float, float],
    exhaustiveness: int,
    return_pose_distances: bool,
    vina_seed: int = 42,
) -> None:
    global _VINA_WORKER_OBJ, _VINA_WORKER_REF_CENTER, _VINA_WORKER_EXHAUST, _VINA_WORKER_RET_DIST
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    from vina import Vina

    v = Vina(sf_name="vina", cpu=1, seed=int(vina_seed), verbosity=0)
    v.set_receptor(pdbqt_path_str)
    v.compute_vina_maps(center=list(center), box_size=list(box_size))
    _VINA_WORKER_OBJ = v
    _VINA_WORKER_REF_CENTER = np.asarray(center, dtype=np.float64)
    _VINA_WORKER_EXHAUST = exhaustiveness
    _VINA_WORKER_RET_DIST = return_pose_distances


def _dock_single_mol_bytes_worker(mol_bytes: Optional[bytes]) -> Tuple[Optional[float], float]:
    if not mol_bytes or _VINA_WORKER_OBJ is None:
        return (None, 99.0)
    try:
        mol = Chem.Mol(mol_bytes)
        lig_pdbqt = convert_rdkit_mol_to_ligand_pdbqt(mol)
        if not lig_pdbqt:
            return (None, 99.0)
        _VINA_WORKER_OBJ.set_ligand_from_string(lig_pdbqt)
        _VINA_WORKER_OBJ.dock(exhaustiveness=_VINA_WORKER_EXHAUST, n_poses=1)
        energies = _VINA_WORKER_OBJ.energies(n_poses=1)
        if energies is not None and len(energies) > 0:
            val = round(float(energies[0][0]), 4)
            dist = 0.0
            if _VINA_WORKER_RET_DIST and _VINA_WORKER_REF_CENTER is not None:
                pose_str = _VINA_WORKER_OBJ.poses(n_poses=1)
                c_pose = extract_pose_centroid_from_pdbqt(pose_str) if pose_str else None
                dist = (
                    round(float(np.linalg.norm(c_pose - _VINA_WORKER_REF_CENTER)), 4)
                    if c_pose is not None
                    else 99.0
                )
            return (val, dist)
    except Exception:
        pass
    return (None, 99.0)


class CachedRealVinaEngine:
    """Caches AutoDock Vina 1.2.7 pH-7.4 receptor maps and scales across multi-core workers."""

    def __init__(
        self,
        receptor_dir: str | Path,
        cpu_threads: int = 16,
        exhaustiveness: int = 32,
        max_cached_maps: int = 12,
        vina_seed: int = 42,
    ) -> None:
        self.receptor_dir = Path(receptor_dir)
        self.cpu_threads = max(1, int(cpu_threads))
        self.exhaustiveness = exhaustiveness
        self.max_cached_maps = max_cached_maps
        self.vina_seed = int(vina_seed)
        self._vina_cache: collections.OrderedDict[str, object] = collections.OrderedDict()
        self._centers: Dict[str, Tuple[float, float, float]] = {}

    def _get_or_init_target_vina(
        self,
        target_name: str,
        pdb_id: str,
        fallback_center: Optional[Tuple[float, float, float]],
        box_size: Tuple[float, float, float],
    ):
        from vina import Vina

        cache_key = f"{target_name}::{pdb_id}"
        if cache_key in self._vina_cache:
            self._vina_cache.move_to_end(cache_key)
            return self._vina_cache[cache_key], self._centers[cache_key]

        pdbqt_path, center = download_and_prepare_receptor(
            target_name=target_name,
            pdb_id=pdb_id,
            fallback_center=fallback_center,
            receptor_dir=self.receptor_dir,
        )
        while len(self._vina_cache) >= self.max_cached_maps:
            self._vina_cache.popitem(last=False)

        v = Vina(
            sf_name="vina",
            cpu=min(self.cpu_threads, self.exhaustiveness),
            seed=self.vina_seed,
            verbosity=0,
        )
        v.set_receptor(str(pdbqt_path))
        v.compute_vina_maps(center=list(center), box_size=list(box_size))
        self._vina_cache[cache_key] = v
        self._centers[cache_key] = center
        return v, center

    def dock_batch_single_target(
        self,
        mols: Sequence[Optional[Chem.Mol]],
        target_name: str,
        pdb_id: Optional[str] = None,
        fallback_center: Optional[Tuple[float, float, float]] = None,
        box_size: Tuple[float, float, float] = (20.0, 20.0, 20.0),
        return_pose_distances: bool = False,
    ) -> List[Optional[float]] | Tuple[List[Optional[float]], List[float]]:
        """Dock a batch of 3D molecules against a crystal target pocket using AutoDock Vina 1.2.7."""
        resolved_pdb = pdb_id or resolve_pdb_id_for_target(target_name)
        if len(mols) >= 8 and self.cpu_threads >= 4:
            mol_payloads: List[Optional[bytes]] = [
                m.ToBinary(Chem.PropertyPickleOptions.AllProps) if m is not None else None for m in mols
            ]
            pdbqt_path, ref_center = download_and_prepare_receptor(
                target_name=target_name,
                pdb_id=resolved_pdb,
                fallback_center=fallback_center,
                receptor_dir=self.receptor_dir,
            )
            n_workers = min(self.cpu_threads, len(mols), os.cpu_count() or 16)
            ctx = mp.get_context("spawn")
            with ctx.Pool(
                processes=n_workers,
                initializer=_init_parallel_vina_worker,
                initargs=(
                    str(pdbqt_path),
                    ref_center,
                    box_size,
                    self.exhaustiveness,
                    return_pose_distances,
                    self.vina_seed,
                ),
            ) as pool:
                chunk = max(1, len(mol_payloads) // (n_workers * 2))
                results = list(
                    pool.imap(_dock_single_mol_bytes_worker, mol_payloads, chunksize=chunk)
                )
            scores = [r[0] for r in results]
            pose_dists = [r[1] for r in results]
            if return_pose_distances:
                return scores, pose_dists
            return scores

        lig_pdbqts: List[Optional[str]] = [convert_rdkit_mol_to_ligand_pdbqt(m) if m is not None else None for m in mols]
        v, ref_center = self._get_or_init_target_vina(
            target_name, resolved_pdb, fallback_center, box_size
        )
        ref_center_np = np.asarray(ref_center, dtype=np.float64)

        scores = []
        pose_dists = []

        for lig_pdbqt in lig_pdbqts:
            if lig_pdbqt is None:
                scores.append(None)
                pose_dists.append(99.0)
                continue
            try:
                v.set_ligand_from_string(lig_pdbqt)
                v.dock(exhaustiveness=self.exhaustiveness, n_poses=1)
                energies = v.energies(n_poses=1)
                if energies is not None and len(energies) > 0:
                    val = float(energies[0][0])
                    scores.append(round(val, 4))
                    if return_pose_distances:
                        pose_str = v.poses(n_poses=1)
                        c_pose = (
                            extract_pose_centroid_from_pdbqt(pose_str) if pose_str else None
                        )
                        if c_pose is not None:
                            pose_dists.append(
                                round(float(np.linalg.norm(c_pose - ref_center_np)), 4)
                            )
                        else:
                            pose_dists.append(99.0)
                    else:
                        pose_dists.append(0.0)
                else:
                    scores.append(None)
                    pose_dists.append(99.0)
            except Exception:
                scores.append(None)
                pose_dists.append(99.0)

        if return_pose_distances:
            return scores, pose_dists
        return scores
