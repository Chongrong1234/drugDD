"""CrossDocked2020 K=1 arena runner.

This is the second dataset family wired into the pipeline (after MTD2025).  It reuses the
same sampler, the same metric suite, the same docking engine and the same statistic-aligned
comparison layer as the MTD2025 arenas — only the task definitions differ, which is exactly
the property that makes "run any registered dataset" possible.

Receptor wiring
---------------
``ParallelDockingEvaluator`` resolves a target to a holo PDB id via
``lamdiff.evaluation.receptors.OFFICIAL_RECEPTOR_PDB_MAP`` and then looks for
``<PDB_ID>.pdb`` inside its receptor directory.  For CrossDocked the receptor is the complex
shipped with the dataset, so :func:`register_crossdocked_receptors` materialises those files
and injects the ``target_id -> PDB id`` mapping.  No change to the docking engine is needed,
and Vina's box centre still comes from the bound-ligand centroid, which is the same ligand
the task table used to compute its centre — so the two stay consistent.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from rdkit import Chem

from lamdiff.data.registry import get_spec
from lamdiff.evaluation.baselines import BaselineStore
from lamdiff.evaluation.benchmarks.crossdocked import (
    CrossDockedEntry,
    build_crossdocked_tasks,
    ensure_embeddings,
    load_or_build_bundle,
)
from lamdiff.evaluation.benchmarks.task import (
    compare_with_baselines,
    run_generation_task,
    summarise_task_results,
)
from lamdiff.evaluation.docking import ParallelDockingEvaluator
from lamdiff.evaluation.receptors import OFFICIAL_RECEPTOR_PDB_MAP
from lamdiff.sampling.composable_cfg_sampler import ComposableCFGSampler
from lamdiff.utils.logging import get_logger

logger = get_logger(__name__)


class ReceptorRegistrationError(RuntimeError):
    """Raised when a CrossDocked receptor cannot be exposed to the docking engine."""


def register_crossdocked_receptors(
    entries: Sequence[CrossDockedEntry],
    receptor_dir: str | Path,
) -> Dict[str, str]:
    """Expose every complex receptor to the Vina engine and register its target id.

    Returns the ``target_id -> pdb_id`` mapping that was installed.
    """
    rdir = Path(receptor_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    mapping: Dict[str, str] = {}
    for entry in entries:
        if not entry.pdb_id:
            raise ReceptorRegistrationError(
                f"{entry.target_id}: no PDB id available (add a 'pdb_id' column)"
            )
        src = Path(entry.pdb_path)
        if not src.exists():
            raise ReceptorRegistrationError(f"{entry.target_id}: receptor not found: {src}")
        dest = rdir / f"{entry.pdb_id.upper()}.pdb"
        if not dest.exists() or dest.stat().st_size != src.stat().st_size:
            try:
                if dest.exists() or dest.is_symlink():
                    dest.unlink()
                os.symlink(src, dest)
            except OSError:
                shutil.copyfile(src, dest)
        mapping[entry.target_id] = entry.pdb_id.upper()
        # Also register the bare PDB id so target ids that equal the PDB id resolve too.
        OFFICIAL_RECEPTOR_PDB_MAP.setdefault(entry.target_id, entry.pdb_id.upper())
        OFFICIAL_RECEPTOR_PDB_MAP.setdefault(entry.pdb_id.upper(), entry.pdb_id.upper())
    logger.info(
        "Registered %d CrossDocked2020 receptor(s) into %s", len(mapping), rdir
    )
    return mapping


def run_arena_crossdocked(
    *,
    sampler: ComposableCFGSampler,
    geom_empirical_lengths: Sequence[int],
    full_train_smiles_list: Sequence[str],
    full_train_canonical_set: Optional[set],
    ref_3d_sample: Sequence[Chem.Mol],
    real_vina_docker: ParallelDockingEvaluator,
    receptor_dir: str | Path,
    data_dir: Optional[str | Path],
    max_seq_len: int,
    molecules_per_task: int = 100,
    dock_per_task: Optional[int] = 100,
    sample_temp: float = 0.62,
    device: torch.device | str = "cpu",
    limit: Optional[int] = None,
    cpu_threads: int = 16,
    seed: int = 42,
    baseline_store: Optional[BaselineStore] = None,
    max_keep_residues: int = 1536,
    num_steps: int = 60,
) -> Dict[str, Any]:
    """Run the K=1 SBDD arena over the registered CrossDocked2020 test complexes."""
    ddir = Path(data_dir) if data_dir is not None else None
    entries = load_or_build_bundle(ddir)
    if limit is not None:
        entries = entries[: int(limit)]

    mapping = register_crossdocked_receptors(entries, receptor_dir)

    cache = (
        (ddir / f"esmc_crossdocked_L{max_keep_residues}.pt")
        if ddir is not None
        else Path(receptor_dir) / f"esmc_crossdocked_L{max_keep_residues}.pt"
    )
    esmc_embeddings = ensure_embeddings(entries, cache, max_keep_residues)
    missing = [e.target_id for e in entries if e.target_id not in esmc_embeddings]
    if missing:
        raise ValueError(
            f"{len(missing)} CrossDocked2020 target(s) have no ESM-C embedding: {missing[:5]}"
        )

    tasks = build_crossdocked_tasks(
        molecules_per_task=molecules_per_task,
        dock_molecules=dock_per_task,
        seed=seed,
        seq_len=max_seq_len,
        sample_temp=sample_temp,
        data_dir=ddir,
        limit=limit,
    )

    spec = get_spec("crossdocked2020")
    store = baseline_store
    results: List[Dict[str, Any]] = []
    for idx, task in enumerate(tasks):
        logger.info(
            "[CrossDocked %03d/%03d] target=%s pdb=%s",
            idx + 1,
            len(tasks),
            task.task_id,
            mapping.get(task.targets[0], "?"),
        )
        res = run_generation_task(
            task,
            sampler=sampler,
            esmc_embeddings=esmc_embeddings,
            empirical_lengths=geom_empirical_lengths,
            train_smiles=full_train_smiles_list,
            train_canonical_set=full_train_canonical_set,
            reference_3d_mols=ref_3d_sample,
            docking_evaluator=real_vina_docker,
            device=torch.device(device) if isinstance(device, str) else device,
            cpu_threads=cpu_threads,
        )
        pool = res.pop("_pool", None)
        if pool is not None:
            res["comparisons"] = compare_with_baselines(
                pool, spec=spec, store=store, targets=task.targets
            )
        results.append(res)

    aggregate = summarise_task_results(results)
    return {
        "dataset": "crossdocked2020",
        "task_kind": "single_target",
        "num_tasks": len(results),
        "receptor_mapping": mapping,
        "protocol": {
            "molecules_per_task": molecules_per_task,
            "docked_per_task": dock_per_task,
            "num_steps": num_steps,
            "sample_temp": sample_temp,
            "seed": seed,
            "vina": {
                "engine": "vina-python 1.2.7",
                "box_center": "bound-ligand centroid from the receptor PDB",
                "box_size_angstrom": [20.0, 20.0, 20.0],
            },
            "note": (
                "Vina Dock (with search) is reported; do not mix it with Vina Score "
                "(single-pose scoring) from other papers."
            ),
        },
        "aggregate": aggregate,
        "per_task": results,
    }
