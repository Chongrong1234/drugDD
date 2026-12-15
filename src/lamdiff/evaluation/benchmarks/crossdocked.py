"""CrossDocked2020 adapter (K=1 SBDD entrance benchmark).

Task definition contract
------------------------
Because the raw CrossDocked2020 release is large and its on-disk layout differs between
re-releases, this adapter does not guess.  It accepts an explicit, human-auditable task
table and turns it into :class:`GenerationTask` objects:

    data/crossdocked2020/test_pairs.csv   (UTF-8, header required)
        target_id,sequence,pdb_path,ligand_path,cx,cy,cz[,box,reference_smiles]

    * ``target_id``      unique id used as the conditioning key (e.g. ``1abc_A``)
    * ``sequence``       full-length protein sequence (drives the ESM-C embedding)
    * ``pdb_path``       receptor structure, absolute or relative to the CSV's directory
    * ``ligand_path``    co-crystal ligand (SDF/MOL2) used to centre the docking box
    * ``cx,cy,cz``       optional pocket centre; computed from the ligand when omitted
    * ``box``            optional cubic box edge in Angstrom (default 20.0)
    * ``reference_smiles`` optional SMILES override for the reference ligand

The first call validates everything and writes a cached bundle
``processed_crossdocked100_<hash>.pt``; later calls load that cache.

If the CSV is absent the adapter raises :class:`DatasetUnavailableError` listing the exact
expected location — it never falls back to synthetic tasks.
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem

from lamdiff.data.registry import DatasetUnavailableError, get_spec
from lamdiff.evaluation.benchmarks.task import GenerationTask
from lamdiff.utils.logging import get_logger
from lamdiff.utils.paths import get_data_root

logger = get_logger(__name__)

BUNDLE_SCHEMA_VERSION = 1
PAIR_TABLE_NAME = "test_pairs.csv"
BUNDLE_GLOB = "processed_crossdocked100_*.pt"

REQUIRED_COLUMNS: Tuple[str, ...] = ("target_id", "sequence", "pdb_path", "ligand_path")
OPTIONAL_COLUMNS: Tuple[str, ...] = ("cx", "cy", "cz", "box", "reference_smiles", "pdb_id")


@dataclass(frozen=True)
class CrossDockedEntry:
    """One CrossDocked2020 test complex."""

    target_id: str
    sequence: str
    pdb_path: str
    ligand_path: str
    center: Tuple[float, float, float]
    box: float = 20.0
    reference_smiles: str = ""
    pdb_id: str = ""

    def to_task(
        self,
        molecules: int = 100,
        dock_molecules: Optional[int] = None,
        seed: int = 42,
        seq_len: int = 72,
        sample_temp: float = 0.62,
    ) -> GenerationTask:
        return GenerationTask(
            task_id=self.target_id,
            targets=(self.target_id,),
            molecules=molecules,
            dock_molecules=dock_molecules,
            reference_active_smiles=(
                (self.reference_smiles,) if self.reference_smiles else ()
            ),
            seed=seed,
            seq_len=seq_len,
            sample_temp=sample_temp,
            tags=("crossdocked2020", "k1"),
        )


def _ligand_center(ligand_path: Path) -> Tuple[float, float, float]:
    """Centroid of the co-crystal ligand heavy atoms."""
    suffix = ligand_path.suffix.lower()
    if suffix in (".sdf", ".mol", ".mol2"):
        suppliers = (
            [Chem.SDMolSupplier(str(ligand_path), sanitize=False)]
            if suffix == ".sdf"
            else []
        )
        mol: Optional[Chem.Mol] = None
        if suppliers:
            for cand in suppliers[0]:
                if cand is not None:
                    mol = cand
                    break
        else:
            mol = Chem.MolFromMolFile(str(ligand_path), sanitize=False)
        if mol is None:
            raise ValueError(f"cannot parse ligand {ligand_path}")
        conf = mol.GetConformer()
        pts = np.array(
            [
                list(conf.GetAtomPosition(i))
                for i in range(mol.GetNumAtoms())
                if mol.GetAtomWithIdx(i).GetAtomicNum() > 1
            ]
        )
        if pts.size == 0:
            raise ValueError(f"ligand {ligand_path} has no heavy atoms")
        centre = pts.mean(axis=0)
        return (float(centre[0]), float(centre[1]), float(centre[2]))
    raise ValueError(
        f"unsupported ligand format {suffix!r} for {ligand_path}; expected .sdf/.mol/.mol2"
    )


def _parse_row(
    row: Mapping[str, str],
    base_dir: Path,
    row_idx: int,
) -> CrossDockedEntry:
    missing = [c for c in REQUIRED_COLUMNS if not (row.get(c) or "").strip()]
    if missing:
        raise ValueError(f"row {row_idx}: missing required column(s) {missing}")

    target_id = row["target_id"].strip()
    pdb_path = Path(row["pdb_path"].strip())
    lig_path = Path(row["ligand_path"].strip())
    if not pdb_path.is_absolute():
        pdb_path = base_dir / pdb_path
    if not lig_path.is_absolute():
        lig_path = base_dir / lig_path
    for path in (pdb_path, lig_path):
        if not path.exists():
            raise ValueError(f"row {row_idx} ({target_id}): file not found: {path}")

    centre_cols = [row.get(c) for c in ("cx", "cy", "cz")]
    if all(c not in (None, "") for c in centre_cols):
        centre = (float(centre_cols[0]), float(centre_cols[1]), float(centre_cols[2]))
    else:
        centre = _ligand_center(lig_path)
        logger.debug(
            "row %d (%s): computed pocket centre %s from %s", row_idx, target_id, centre, lig_path
        )

    box = float(row.get("box") or 20.0)
    if box <= 0:
        raise ValueError(f"row {row_idx} ({target_id}): box must be positive, got {box}")

    pdb_id = (row.get("pdb_id") or "").strip().upper()
    if not pdb_id:
        # Derive from the receptor file name, falling back to the target id prefix.
        pdb_id = re.sub(r"[^A-Za-z0-9]", "", Path(pdb_path).stem).upper()[:4]
    if not pdb_id:
        raise ValueError(f"row {row_idx} ({target_id}): cannot derive a PDB id")

    return CrossDockedEntry(
        target_id=target_id,
        sequence=row["sequence"].strip(),
        pdb_path=str(pdb_path),
        ligand_path=str(lig_path),
        center=centre,
        box=box,
        reference_smiles=(row.get("reference_smiles") or "").strip(),
        pdb_id=pdb_id,
    )


def read_pair_table(csv_path: Path) -> List[CrossDockedEntry]:
    """Parse and validate the task table."""
    if not csv_path.exists():
        raise DatasetUnavailableError(
            f"CrossDocked2020 task table not found: {csv_path}\n"
            f"Expected a UTF-8 CSV with header {', '.join(REQUIRED_COLUMNS)}\n"
            f"and optional columns {', '.join(OPTIONAL_COLUMNS)}.\n"
            f"Provide the standard 100-target test split, then re-run."
        )
    entries: List[CrossDockedEntry] = []
    seen: set[str] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = set(reader.fieldnames or [])
        missing = [c for c in REQUIRED_COLUMNS if c not in header]
        if missing:
            raise ValueError(
                f"{csv_path}: header is missing required column(s) {missing}; got {sorted(header)}"
            )
        for idx, row in enumerate(reader, start=2):
            entry = _parse_row(row, csv_path.parent, idx)
            if entry.target_id in seen:
                raise ValueError(
                    f"{csv_path}: duplicate target_id {entry.target_id!r} at row {idx}"
                )
            seen.add(entry.target_id)
            entries.append(entry)
    if not entries:
        raise ValueError(f"{csv_path}: no task rows found")
    logger.info("Loaded %d CrossDocked2020 task(s) from %s", len(entries), csv_path)
    return entries


def _bundle_path(data_dir: Path, entries: Sequence[CrossDockedEntry]) -> Path:
    digest = hashlib.sha1(
        "|".join(f"{e.target_id}:{e.pdb_path}:{e.box}" for e in entries).encode()
    ).hexdigest()[:10]
    return data_dir / f"processed_crossdocked100_{digest}.pt"


def load_or_build_bundle(data_dir: Optional[Path] = None) -> List[CrossDockedEntry]:
    """Load the cached bundle, building it from the pair table on first use."""
    root = Path(data_dir) if data_dir is not None else get_data_root() / "crossdocked2020"
    cached = sorted(root.glob(BUNDLE_GLOB)) if root.is_dir() else []
    if cached:
        payload = torch.load(cached[0], map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and payload.get("schema") == BUNDLE_SCHEMA_VERSION:
            logger.info("Loaded cached CrossDocked2020 bundle: %s", cached[0])
            return [CrossDockedEntry(**rec) for rec in payload["entries"]]

    table = root / PAIR_TABLE_NAME
    entries = read_pair_table(table)
    bundle = _bundle_path(root, entries)
    payload = {
        "schema": BUNDLE_SCHEMA_VERSION,
        "entries": [
            {**asdict(e), "center": list(e.center)} for e in entries
        ],
    }
    try:
        root.mkdir(parents=True, exist_ok=True)
        torch.save(payload, bundle)
        logger.info("Cached CrossDocked2020 bundle -> %s", bundle)
    except OSError as exc:  # pragma: no cover - filesystem dependent
        logger.warning("Could not cache bundle (%s); continuing without cache", exc)
    return entries


def build_crossdocked_tasks(
    molecules_per_task: int = 100,
    dock_molecules: Optional[int] = None,
    seed: int = 42,
    seq_len: int = 72,
    sample_temp: float = 0.62,
    data_dir: Optional[Path] = None,
    limit: Optional[int] = None,
) -> List[GenerationTask]:
    """Build K=1 tasks for every CrossDocked2020 test complex."""
    entries = load_or_build_bundle(data_dir)
    if limit is not None:
        entries = entries[: int(limit)]
    return [
        e.to_task(
            molecules=molecules_per_task,
            dock_molecules=dock_molecules,
            seed=seed + i,
            seq_len=seq_len,
            sample_temp=sample_temp,
        )
        for i, e in enumerate(entries)
    ]


def ensure_embeddings(
    entries: Sequence[CrossDockedEntry],
    cache_path: Path,
    max_keep_residues: int = 1536,
) -> Dict[str, torch.Tensor]:
    """Return ESM-C embeddings for the test proteins, computing them on first use.

    Reuses the same full-length uncropped ESM-C 600M extractor as the MTD2025 pipeline so
    the conditioning representation is identical across datasets.
    """
    if cache_path.exists():
        logger.info("Loading cached CrossDocked2020 embeddings: %s", cache_path)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    tid_to_seq = {e.target_id: e.sequence for e in entries if e.sequence}
    if not tid_to_seq:
        raise DatasetUnavailableError(
            "CrossDocked2020 entries carry no protein sequences; add a 'sequence' column "
            "to the task table so conditioning embeddings can be computed."
        )

    from lamdiff.data.prepare_mtd2025 import compute_uncropped_esmc_600m_embeddings

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    return compute_uncropped_esmc_600m_embeddings(
        tid_to_seq, cache_path, max_keep_residues=max_keep_residues
    )


def preflight(data_dir: Optional[Path] = None) -> Dict[str, object]:
    """Report readiness without doing any heavy work (used by ``--list-datasets``)."""
    spec = get_spec("crossdocked2020")
    avail = spec.check()
    root = Path(data_dir) if data_dir is not None else get_data_root() / "crossdocked2020"
    table = root / PAIR_TABLE_NAME
    return {
        "dataset": spec.name,
        "registry_available": avail.ok,
        "missing_assets": list(avail.missing),
        "pair_table": str(table),
        "pair_table_present": table.exists(),
        "hint": (
            "Provide test_pairs.csv with columns "
            + ", ".join(REQUIRED_COLUMNS + OPTIONAL_COLUMNS)
        ),
    }
