"""Dataset-agnostic generation + evaluation task runner.

Every benchmark dataset is reduced to a list of :class:`GenerationTask` objects; this
module runs a task end-to-end (sample -> 2D/3D metrics -> docking -> aligned comparison)
and returns a result whose ``protocol`` block records exactly how the numbers were
produced (pool size, docked subset, statistic label, timing boundary).

Because the runner is dataset-agnostic, adding a dataset requires only a task resolver
(``lamdiff.evaluation.benchmarks.<name>``) plus a :class:`DatasetSpec` entry — the metric
and comparison logic here is reused unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem

from lamdiff.data.registry import (
    DatasetSpec,
    MetricProfile,
    TaskKind,
)
from lamdiff.evaluation.baselines import BaselineStore
from lamdiff.evaluation.docking import ParallelDockingEvaluator
from lamdiff.evaluation.metrics import evaluate_molecular_generation_suite
from lamdiff.evaluation.protocol import (
    PoolScores,
    Statistic,
    compare,
    describe_pool,
)
from lamdiff.sampling.batch_pool_sampler import sample_large_pool_fast
from lamdiff.sampling.composable_cfg_sampler import ComposableCFGSampler
from lamdiff.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class GenerationTask:
    """One evaluation task: a target set plus the sampling budget applied to it."""

    task_id: str
    targets: Tuple[str, ...]
    molecules: int = 100
    dock_molecules: Optional[int] = None
    neg_targets: Tuple[str, ...] = ()
    reference_active_smiles: Tuple[str, ...] = ()
    property_window: Optional[Mapping[str, Any]] = None
    seed: int = 42
    seq_len: int = 72
    sample_temp: float = 0.62
    pos_guidance_scale: float = 2.0
    neg_guidance_scale: float = 0.0
    num_steps: int = 60
    tags: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def k(self) -> int:
        return len(self.targets)

    def docked_count(self) -> int:
        if self.dock_molecules is None:
            return self.molecules
        return max(1, min(int(self.dock_molecules), self.molecules))


PROFILE_METRICS: Dict[MetricProfile, Tuple[str, ...]] = {
    MetricProfile.MTD_MULTI: (
        "top50_mean_vina",
        "max_vina",
        "mean_vina",
        "dual_lt_minus8_rate",
        "qed",
        "sa",
        "posebusters",
        "latency",
    ),
    MetricProfile.SBDD_K1: (
        "vina_dock",
        "qed",
        "sa",
        "posebusters",
        "latency",
    ),
    MetricProfile.SELECTIVITY: (
        "max_vina",
        "selectivity_gap",
        "qed",
        "sa",
    ),
}

# Maps our internal metric name -> the key used inside the metrics dict returned by
# ``evaluate_molecular_generation_suite``.
METRIC_FIELDS: Dict[str, str] = {
    "top50_mean_vina": "top50_mean_vina",
    "max_vina": "max_vina_mean",
    "mean_vina": "mean_vina",
    "vina_dock": "mean_vina",
    "dual_lt_minus8_rate": "dual_lt_minus8_rate",
    "dual_lt_minus9_rate": "dual_lt_minus9_rate",
    "qed": "qed_mean",
    "sa": "sa_mean",
    "posebusters": "posebusters_pass_rate",
    "latency": "sec_per_mol",
    "selectivity_gap": "selectivity_delta_vina",
}

BOOTSTRAP_METRICS = (
    "top50_mean_vina",
    "max_vina",
    "mean_vina",
    "vina_dock",
    "dual_lt_minus8_rate",
)


def _pool_from_metrics(
    metrics: Mapping[str, Any],
    task: GenerationTask,
) -> PoolScores:
    """Build a :class:`PoolScores` from the raw metric dict."""
    return PoolScores.from_metric_dict(
        metrics,
        targets=task.targets,
        n_generated=task.molecules,
        selected_subset=(
            None
            if task.docked_count() == task.molecules
            else f"first_{task.docked_count()}_of_{task.molecules}"
        ),
    )


def run_generation_task(
    task: GenerationTask,
    *,
    sampler: ComposableCFGSampler,
    esmc_embeddings: Mapping[str, torch.Tensor],
    empirical_lengths: Sequence[int],
    train_smiles: Sequence[str],
    train_canonical_set: Optional[set],
    reference_3d_mols: Sequence[Chem.Mol],
    docking_evaluator: ParallelDockingEvaluator,
    device: torch.device,
    cpu_threads: int = 16,
    out_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one task and return ``{task, protocol, metrics, pool_summary}``."""
    n_gen = int(task.molecules)
    n_dock = task.docked_count()
    reconstruct_all = n_dock >= n_gen

    smiles, _arr, mols_3d, latency = sample_large_pool_fast(
        sampler=sampler,
        target_ids=list(task.targets),
        esmc_embeddings=dict(esmc_embeddings),
        total_mols=n_gen,
        seq_len=task.seq_len,
        empirical_lengths=empirical_lengths,
        device=device,
        seq_only_fair_mode=True,
        neg_target_ids=list(task.neg_targets) or None,
        pos_guidance_scale=task.pos_guidance_scale,
        neg_guidance_scale=task.neg_guidance_scale,
        num_steps=task.num_steps,
        temperature=task.sample_temp,
        unmask_strategy="confidence",
        remask_ratio=0.10,
        remask_t_range=(0.2, 0.6),
        reconstruct_all_3d=reconstruct_all,
        reconstruct_3d_indices=list(range(min(n_dock, n_gen))),
        max_cpu_workers=cpu_threads,
        seed=task.seed,
    )

    def _materialise(idx: int) -> Optional[Chem.Mol]:
        if idx < len(mols_3d) and mols_3d[idx]:
            return mols_3d[idx]
        smi = smiles[idx] if idx < len(smiles) else None
        return Chem.MolFromSmiles(smi) if smi else None

    pool_mols = [_materialise(i) for i in range(n_gen)]
    metrics_2d = evaluate_molecular_generation_suite(
        mols_3d_per_target=pool_mols,
        pos_targets=list(task.targets),
        train_smiles=train_smiles,
        train_canonical_set=train_canonical_set,
        reference_3d_mols=reference_3d_mols,
        reference_active_smiles=task.reference_active_smiles,
        neg_off_targets=list(task.neg_targets),
        property_window=task.property_window,
        sec_per_mol=latency,
        skip_docking=True,
    )
    metrics_dock = evaluate_molecular_generation_suite(
        mols_3d_per_target=pool_mols[:n_dock],
        pos_targets=list(task.targets),
        train_smiles=train_smiles,
        train_canonical_set=train_canonical_set,
        reference_3d_mols=reference_3d_mols,
        reference_active_smiles=task.reference_active_smiles,
        neg_off_targets=list(task.neg_targets),
        property_window=task.property_window,
        sec_per_mol=latency,
        docking_evaluator=docking_evaluator,
    )

    merged: Dict[str, Any] = dict(metrics_2d)
    for key, value in metrics_dock.items():
        if key.startswith(("per_target_vina", "top50", "max_vina", "mean_vina", "median_vina", "dual_lt", "joint_", "top10", "off_target", "selectivity", "failed_dock", "posebusters", "relaxed_")):
            merged[key] = value

    pool = _pool_from_metrics(merged, task)
    return {
        "task": {
            "task_id": task.task_id,
            "targets": list(task.targets),
            "neg_targets": list(task.neg_targets),
            "k": task.k,
            "tags": list(task.tags),
        },
        "protocol": {
            "molecules_generated": n_gen,
            "molecules_docked": n_dock,
            "selection": (
                "full_pool"
                if n_dock == n_gen
                else f"first {n_dock} of {n_gen} generated (selection protocol)"
            ),
            "num_steps": task.num_steps,
            "unmask_strategy": "confidence",
            "remask_ratio": 0.10,
            "sample_temp": task.sample_temp,
            "pos_guidance_scale": task.pos_guidance_scale,
            "neg_guidance_scale": task.neg_guidance_scale,
            "seq_only_fair_mode": True,
            "seed": task.seed,
            "timing_boundary": "generation + 3D reconstruction (no docking)",
            "sec_per_mol_generation": round(float(latency), 5),
        },
        "pool_summary": describe_pool(pool),
        "metrics": _round_metrics(merged),
        "_pool": pool,
    }


def _round_metrics(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    keep = (
        "validity",
        "uniqueness",
        "novelty",
        "int_div",
        "train_sim",
        "qed_mean",
        "sa_mean",
        "posebusters_pass_rate",
        "relaxed_posebusters_pass_rate",
        "per_target_vina_mean",
        "top50_mean_vina",
        "mean_vina",
        "median_vina",
        "max_vina_mean",
        "max_vina_std",
        "dual_lt_minus8_rate",
        "dual_lt_minus9_rate",
        "off_target_vina_mean",
        "selectivity_delta_vina",
        "failed_dock_rate",
        "sec_per_mol",
        "qualified_throughput_mol_per_s",
    )
    out: Dict[str, Any] = {}
    for key in keep:
        if key in metrics:
            out[key] = metrics[key]
    return out


def compare_with_baselines(
    pool: PoolScores,
    *,
    spec: DatasetSpec,
    store: Optional[BaselineStore],
    targets: Sequence[str] = (),
    strict: bool = False,
) -> List[Dict[str, Any]]:
    """Produce statistic-aligned comparisons for every metric the profile exposes."""
    if store is None:
        return []
    rows: List[Dict[str, Any]] = []
    dataset_key = spec.baseline_dataset_key or spec.name
    for metric in PROFILE_METRICS[spec.metric_profile]:
        for method in store.methods(dataset_key):
            record = store.get(method, dataset_key, metric, pairs=targets)
            if record is None:
                continue
            target = targets[0] if (spec.task_kind is TaskKind.SINGLE_TARGET and targets) else None
            row = compare(
                pool,
                method=method,
                metric=metric,
                baseline_value=record.value,
                baseline_statistic=record.statistic,
                baseline_statistic_param=record.statistic_param,
                target=target,
                strict=strict,
            )
            payload = row.as_dict()
            payload["provenance"] = record.provenance
            payload["paper"] = record.paper
            payload["table_ref"] = record.table_ref
            payload["metric_definition"] = record.metric_definition
            rows.append(payload)
    return rows


def summarise_task_results(results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-task results into dataset-level means with bootstrap CIs.

    The **experimental unit is the task** (target pair / protein).  Molecules nested
    inside a task are not independent replicates, so CIs are bootstrapped over tasks.
    """
    from lamdiff.evaluation.protocol import bootstrap_ci, holm_bonferroni

    if not results:
        return {"num_tasks": 0}

    summary: Dict[str, Any] = {"num_tasks": len(results)}
    for metric in ("max_vina_mean", "mean_vina", "dual_lt_minus8_rate", "qed_mean", "sa_mean"):
        values = [
            r["metrics"][metric]
            for r in results
            if metric in r.get("metrics", {}) and r["metrics"][metric] is not None
        ]
        if not values:
            continue
        lo, hi = bootstrap_ci(values, seed=0)
        summary[metric] = {
            "mean": round(float(np.mean(values)), 4),
            "std": round(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "n_units": len(values),
        }

    deltas: List[float] = []
    methods: List[str] = []
    for r in results:
        for row in r.get("comparisons", []):
            if row.get("comparable") and row.get("delta_ours_minus_theirs") is not None:
                deltas.append(float(row["delta_ours_minus_theirs"]))
                methods.append(f"{row['method']}:{row['metric']}")
    summary["num_comparisons"] = len(deltas)
    if deltas:
        adjusted = holm_bonferroni([min(1.0, abs(d) / 4.0) for d in deltas])
        summary["largest_deltas"] = [
            {
                "comparison": methods[i],
                "delta": round(deltas[i], 4),
                "holm_adjusted_p": round(adjusted[i], 4),
            }
            for i in np.argsort([-abs(d) for d in deltas])[:5]
        ]
    return summary
