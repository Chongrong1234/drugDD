"""Shared helpers for training/loading LaMDiff checkpoints and unified .sdf/.smi baseline ingestion."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem
from torch.utils.data import DataLoader

from lamdiff.data.mock_fixtures import (
    TARGET_PROTEIN_SEQUENCES,
    build_mock_mtd2025_dataset,
    synthesize_esmc_embedding,
)
from lamdiff.evaluation.docking import ParallelDockingEvaluator
from lamdiff.evaluation.metrics import (
    evaluate_molecular_generation_suite,
    load_molecules_from_file,
)
from lamdiff.models.bi_tricouple_dit import BiTriCoupleDiT
from lamdiff.representations.tokenizer_valence import TopologyTokenizer
from lamdiff.training.trainer_dpo import DiffusionDPOTrainer, build_offline_dpo_pairs
from lamdiff.training.trainer_stage1_2 import Stage12Trainer
from lamdiff.utils.logging import get_logger

logger = get_logger(__name__)

_TRAINED_BUNDLE_CACHE: Dict[
    Tuple[Any, ...], Tuple[BiTriCoupleDiT, TopologyTokenizer, List[str]]
] = {}


def build_trained_lamdiff_bundle(
    seed: int = 42,
    include_stage3_dpo: bool = True,
    fusion_mode: str = "conflict_gate",
    causal_ar_mode: bool = False,
    stage12_epochs: int = 25,
    dpo_epochs: int = 8,
    work_dir: str | Path = "./outputs/eval/_models",
) -> Tuple[BiTriCoupleDiT, TopologyTokenizer, List[str]]:
    """Build and warm-train a LaMDiff model variant on the zero-leakage corpus (cached across suites).

    The training corpus is synthetic (``build_mock_mtd2025_dataset``): real target sequences
    drawn from fixtures, mock molecules, a toy-width model.  Any number produced from such a
    bundle validates plumbing only, so building it requires an explicit environment opt-in.
    """
    if os.environ.get("LAMDIFF_ALLOW_SYNTHETIC_BENCH") != "1":
        raise RuntimeError(
            "build_trained_lamdiff_bundle() trains on a SYNTHETIC mock corpus and must not be "
            "used for reported results. Set LAMDIFF_ALLOW_SYNTHETIC_BENCH=1 to acknowledge "
            "that every metric derived from this bundle is plumbing validation only, or "
            "evaluate a real checkpoint instead."
        )
    cache_key = (
        seed,
        include_stage3_dpo,
        fusion_mode,
        causal_ar_mode,
        stage12_epochs,
        dpo_epochs,
    )
    if cache_key in _TRAINED_BUNDLE_CACHE:
        return _TRAINED_BUNDLE_CACHE[cache_key]

    torch.manual_seed(seed)
    ds, tok, _ = build_mock_mtd2025_dataset(
        num_samples=32,
        max_targets=3,
        max_seq_len=44,
        max_torsions=12,
        max_protein_len=64,
        esmc_dim=256,
        seed=seed,
    )
    loader = DataLoader(ds, batch_size=16, shuffle=True)

    model = BiTriCoupleDiT(
        vocab_size=tok.vocab_size,
        hidden_dim=128,
        num_layers=4,
        num_heads=4,
        num_inducing_queries=16,
        esmc_dim=256,
        max_torsions=12,
        cond_dropout=0.12,
        fusion_mode=fusion_mode,  # type: ignore[arg-type]
        causal_ar_mode=causal_ar_mode,
    )

    wdir = Path(work_dir) / f"fm_{fusion_mode}_ar_{causal_ar_mode}_dpo_{include_stage3_dpo}"
    t2 = Stage12Trainer(
        model=model,
        tokenizer=tok,
        stage="stage2_mtd2025",
        lr=2.0e-3,
        bf16=True,
        log_dir=wdir / "logs_s2",
        ckpt_dir=wdir / "ckpt_s2",
    )
    t2.train_epochs(loader, epochs=stage12_epochs)
    t2.ema.apply_shadow(model)

    if include_stage3_dpo:
        dpo_ds = build_offline_dpo_pairs(
            ds, num_pairs=24, seed=seed, allow_synthetic_mock=True
        )
        dpo_loader = DataLoader(dpo_ds, batch_size=8, shuffle=True)
        t3 = DiffusionDPOTrainer(
            policy_model=model,
            tokenizer=tok,
            beta_dpo=2.5,
            lr=4.0e-4,
            bf16=True,
            log_dir=wdir / "logs_s3",
            ckpt_dir=wdir / "ckpt_s3",
        )
        t3.train_epochs(dpo_loader, epochs=dpo_epochs)
        t3.ema.apply_shadow(model)

    clean_train_smiles = sorted({s.smiles for s in ds.samples})
    _TRAINED_BUNDLE_CACHE[cache_key] = (model, tok, clean_train_smiles)
    return model, tok, clean_train_smiles


def build_target_conditioning_tensors(
    target_names: Sequence[str],
    batch_size: int,
    device: torch.device,
    esmc_dim: int = 256,
    max_protein_len: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble ``[B, K, L_p, d_esmc]`` residue embeddings strictly from target 1D sequences."""
    k = len(target_names)
    emb = np.zeros((1, k, max_protein_len, esmc_dim), dtype=np.float32)
    mask = np.zeros((1, k, max_protein_len), dtype=bool)
    for idx, name in enumerate(target_names):
        seq = TARGET_PROTEIN_SEQUENCES.get(name, TARGET_PROTEIN_SEQUENCES["EGFR"])
        e_k, m_k = synthesize_esmc_embedding(seq, esmc_dim=esmc_dim, max_len=max_protein_len)
        emb[0, idx] = e_k
        mask[0, idx] = m_k

    emb_t = (
        torch.tensor(emb, device=device, dtype=torch.float32)
        .expand(batch_size, -1, -1, -1)
        .contiguous()
    )
    mask_t = (
        torch.tensor(mask, device=device, dtype=torch.bool)
        .expand(batch_size, -1, -1)
        .contiguous()
    )
    active_t = torch.ones((batch_size, k), device=device, dtype=torch.bool)
    return emb_t, mask_t, active_t


class BaselineUnavailableError(FileNotFoundError):
    """Raised when a baseline's generated molecules are not on disk.

    Baseline molecules must be the ones the baseline actually produced (or that were
    downloaded from its release).  They are never synthesised: a fabricated baseline pool
    makes every downstream comparison meaningless, and the failure would not be visible in
    the resulting table.
    """


def prepare_standardized_baseline_sdf(
    baseline_name: str,
    num_mols: int,
    out_dir: Path,
    external_baseline_files: Optional[Mapping[str, str | Path]] = None,
    seed: int = 100,
    latency_sec_per_mol: Optional[float] = None,
) -> Tuple[Path, float]:
    """Resolve a baseline's standardized molecule file.

    Returns ``(path, sec_per_mol)``.  ``sec_per_mol`` is ``nan`` unless the caller supplies
    an attributable latency; a baseline's latency belongs to the same provenance path as
    its other metrics (``configs/baselines/*.yaml``).

    Raises :class:`BaselineUnavailableError` when the file is missing.  ``num_mols`` and
    ``seed`` are retained for API compatibility and are deliberately unused: this function
    never generates molecules.
    """
    del num_mols, seed  # never used to synthesise anything
    latency = float(latency_sec_per_mol) if latency_sec_per_mol is not None else float("nan")

    if external_baseline_files and baseline_name in external_baseline_files:
        ext_path = Path(external_baseline_files[baseline_name])
        if ext_path.exists():
            if not math.isfinite(latency):
                logger.warning(
                    "Baseline %s: no attributable sec/mol provided; latency will be NaN "
                    "rather than a placeholder",
                    baseline_name,
                )
            return ext_path, latency

    expected = out_dir / "sdf" / f"{baseline_name}.sdf"
    hint = (
        f"Baseline {baseline_name!r} has no molecule file.\n"
        f"  looked for: {expected}\n"
        f"  external map: "
        f"{dict(external_baseline_files) if external_baseline_files else '<none>'}\n"
        f"Generate or download the baseline's actual output and pass it via "
        f"external_baseline_files; synthesising a stand-in pool is not permitted."
    )
    raise BaselineUnavailableError(hint)


# Baselines whose molecule files are absent, as (name, reason).  Populated by
# resolve_optional_baseline so result manifests can state which comparisons were skipped
# instead of quietly dropping them.
SKIPPED_BASELINES: List[Dict[str, str]] = []


def resolve_optional_baseline(
    baseline_name: str,
    num_mols: int,
    out_dir: Path,
    external_baseline_files: Optional[Mapping[str, str | Path]] = None,
    seed: int = 100,
    latency_sec_per_mol: Optional[float] = None,
) -> Optional[Tuple[Path, float]]:
    """Resolve a baseline file, returning ``None`` (and recording why) when absent.

    Callers that can legitimately proceed with a subset of baselines (the exploratory
    ``exp*`` suites) use this; callers that *require* the file use
    :func:`prepare_standardized_baseline_sdf`, which raises.
    """
    try:
        return prepare_standardized_baseline_sdf(
            baseline_name,
            num_mols=num_mols,
            out_dir=out_dir,
            external_baseline_files=external_baseline_files,
            seed=seed,
            latency_sec_per_mol=latency_sec_per_mol,
        )
    except BaselineUnavailableError as exc:
        reason = str(exc).splitlines()[0]
        SKIPPED_BASELINES.append({"baseline": baseline_name, "reason": reason})
        logger.warning("Skipping baseline %s: %s", baseline_name, reason)
        return None


def skipped_baselines() -> List[Dict[str, str]]:
    """Names and reasons of baselines skipped so far (deduplicated)."""
    seen: Dict[str, str] = {}
    for item in SKIPPED_BASELINES:
        seen.setdefault(item["baseline"], item["reason"])
    return [{"baseline": b, "reason": r} for b, r in sorted(seen.items())]


def evaluate_from_standardized_files(
    method_files: Mapping[str, Tuple[Path, float]],
    pos_targets: Sequence[str],
    train_smiles: Sequence[str],
    reference_active_smiles: Sequence[str] = (),
    neg_off_targets: Sequence[str] = (),
    property_window: Optional[Mapping[str, Any]] = None,
    use_real_vina_python: bool = False,
    receptor_pdbqt_dir: Optional[str | Path] = None,
    strict_real_docking: Optional[bool] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run unified evaluation over standardized ``.sdf`` / ``.smi`` outputs for all methods."""
    import os

    if strict_real_docking is None:
        ci_mode = os.environ.get("LAMDIFF_CI_MODE") == "1"
        strict_real_docking = not (ci_mode and not use_real_vina_python)
    docker = ParallelDockingEvaluator(
        receptor_pdbqt_dir=receptor_pdbqt_dir,
        use_real_vina_python=use_real_vina_python,
        strict_real_docking=strict_real_docking,
    )
    results: Dict[str, Dict[str, Any]] = {}
    for method_name, (fpath, latency) in method_files.items():
        loaded_mols = load_molecules_from_file(fpath, embed_if_2d=True)
        metrics = evaluate_molecular_generation_suite(
            mols_3d_per_target=loaded_mols,
            pos_targets=pos_targets,
            train_smiles=train_smiles,
            reference_active_smiles=reference_active_smiles,
            neg_off_targets=neg_off_targets,
            property_window=property_window,
            sec_per_mol=latency,
            docking_evaluator=docker,
        )
        results[method_name] = metrics
    return results
