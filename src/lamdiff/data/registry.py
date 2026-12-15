"""Declarative registry of benchmark datasets.

A dataset is *usable* only when (a) it is registered here with an explicit task kind and
metric profile, and (b) its required on-disk assets are present.  Both conditions are
checked before any expensive work starts, so a missing dataset fails fast with an
actionable message instead of silently degrading into a mock or a surrogate.

Adding a dataset = adding one :class:`DatasetSpec` entry (+ a task resolver in
``lamdiff.evaluation.benchmarks``).  Nothing else in the pipeline needs to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from lamdiff.utils.paths import get_data_root


class TaskKind(str, Enum):
    """What one evaluation task is."""

    MULTI_TARGET = "multi_target"  # K >= 2 targets jointly co-optimised
    SINGLE_TARGET = "single_target"  # K = 1 (classic SBDD)
    SELECTIVITY = "selectivity"  # positive targets vs. anti-targets


class MetricProfile(str, Enum):
    """Which metric block a dataset reports."""

    MTD_MULTI = "mtd_multi"  # dual-hit rates, worst-target Vina, per-target Vina
    SBDD_K1 = "sbdd_k1"  # avg/median Vina Dock, high-affinity rate, PB, QED/SA
    SELECTIVITY = "selectivity"  # positive vs. anti-target gap, safe-hit rate


class DatasetUnavailableError(RuntimeError):
    """Raised when a registered dataset's assets are not on disk."""


@dataclass(frozen=True)
class RequiredAsset:
    """One on-disk prerequisite; ``glob`` allows e.g. ``*.pdb`` directories."""

    path: str
    glob: Optional[str] = None
    min_bytes: int = 0
    why: str = ""

    def resolve(self, data_root: Path) -> Tuple[bool, str]:
        target = data_root / self.path
        if self.glob:
            if not target.is_dir():
                return False, f"{target} (directory missing)"
            hits = sorted(target.glob(self.glob))
            if not hits:
                return False, f"{target}/{self.glob} (no matches)"
            return True, str(target)
        if not target.exists():
            return False, str(target)
        if self.min_bytes and target.stat().st_size < self.min_bytes:
            return (
                False,
                f"{target} ({target.stat().st_size} B < expected {self.min_bytes} B)",
            )
        return True, str(target)


@dataclass(frozen=True)
class DatasetSpec:
    """Static description of one benchmark dataset."""

    name: str
    family: str
    task_kind: TaskKind
    metric_profile: MetricProfile
    num_tasks: int
    num_targets: object  # int for fixed K, "variable" otherwise
    required: Tuple[RequiredAsset, ...] = ()
    default_molecules_per_task: int = 100
    default_docked_per_task: Optional[int] = None
    baseline_dataset_key: str = ""
    resolver: str = ""
    notes: str = ""
    tags: Tuple[str, ...] = field(default_factory=tuple)

    def check(self, data_root: Optional[Path] = None) -> "Availability":
        root = Path(data_root) if data_root is not None else get_data_root()
        missing: List[str] = []
        for asset in self.required:
            ok, detail = asset.resolve(root)
            if not ok:
                missing.append(f"{detail}" + (f"  [{asset.why}]" if asset.why else ""))
        return Availability(
            spec=self,
            ok=not missing,
            missing=tuple(missing),
            data_root=str(root),
        )

    def require(self, data_root: Optional[Path] = None) -> None:
        avail = self.check(data_root)
        if not avail.ok:
            raise DatasetUnavailableError(avail.explain())


@dataclass(frozen=True)
class Availability:
    """Result of checking a dataset's prerequisites."""

    spec: DatasetSpec
    ok: bool
    missing: Tuple[str, ...] = ()
    data_root: str = ""

    def explain(self) -> str:
        head = f"Dataset {self.spec.name!r} is not available under {self.data_root}."
        if self.ok:
            return head.replace("is not available", "is available")
        lines = [head, "Missing prerequisite(s):"]
        lines += [f"  - {m}" for m in self.missing]
        if self.spec.resolver:
            lines.append(
                f"Prepare it with:  python -m {self.spec.resolver} "
                f"--data-root {self.data_root}"
            )
        return "\n".join(lines)

    def as_dict(self) -> Dict[str, object]:
        return {
            "dataset": self.spec.name,
            "available": self.ok,
            "missing": list(self.missing),
            "data_root": self.data_root,
        }


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------

_SPECS: Tuple[DatasetSpec, ...] = (
    DatasetSpec(
        name="mtd2025_ts1",
        family="mtd2025",
        task_kind=TaskKind.MULTI_TARGET,
        metric_profile=MetricProfile.MTD_MULTI,
        num_tasks=20,
        num_targets=2,
        required=(
            RequiredAsset(
                "mtd2025",
                glob="processed_official_mtd2025_split*.pt",
                min_bytes=1_000_000,
                why="official 3,937/74 target split bundle with cached ESM-C embeddings",
            ),
            RequiredAsset(
                "receptors_official_v2", glob="*.pdb", why="receptor structures for docking"
            ),
        ),
        default_molecules_per_task=100,
        baseline_dataset_key="mtd2025_ts1",
        resolver="lamdiff.data.prepare_mtd2025",
        notes="Official Test Set 1: 20 unseen low-homology pairs (SeqID < 0.4).",
        tags=("headline", "ood"),
    ),
    DatasetSpec(
        name="mtd2025_ts2",
        family="mtd2025",
        task_kind=TaskKind.MULTI_TARGET,
        metric_profile=MetricProfile.MTD_MULTI,
        num_tasks=10,
        num_targets=2,
        required=(
            RequiredAsset("mtd2025", glob="processed_official_mtd2025_split*.pt", min_bytes=1_000_000),
            RequiredAsset("receptors_official_v2", glob="*.pdb"),
        ),
        default_molecules_per_task=1000,
        default_docked_per_task=1000,
        baseline_dataset_key="mtd2025_ts2",
        resolver="lamdiff.data.prepare_mtd2025",
        notes="Official Test Set 2: 10 hybrid-homology holdout pairs, 1,000 mols/pair protocol.",
        tags=("large_pool", "hybrid_holdout"),
    ),
    DatasetSpec(
        name="mtd2025_jnk3_gsk3b",
        family="mtd2025",
        task_kind=TaskKind.MULTI_TARGET,
        metric_profile=MetricProfile.MTD_MULTI,
        num_tasks=1,
        num_targets=2,
        required=(
            RequiredAsset("mtd2025", glob="processed_official_mtd2025_split*.pt", min_bytes=1_000_000),
            RequiredAsset("receptors_official_v2", glob="*.pdb"),
        ),
        default_molecules_per_task=2000,
        baseline_dataset_key="mtd2025_jnk3_gsk3b",
        resolver="lamdiff.data.prepare_mtd2025",
        notes="Classic GSK3beta/JNK3 dual-target arena (USR / success-rate protocol).",
        tags=("classic", "protocol_heavy"),
    ),
    DatasetSpec(
        name="mtd2025_oncology",
        family="mtd2025",
        task_kind=TaskKind.MULTI_TARGET,
        metric_profile=MetricProfile.MTD_MULTI,
        num_tasks=4,
        num_targets="variable",
        required=(RequiredAsset("receptors_official_v2", glob="*.pdb"),),
        default_molecules_per_task=4000,
        baseline_dataset_key="mtd2025_oncology",
        notes="EGFR/HER2, PI3K/mTOR, LSD1/HDAC6, EGFR/HER2/VEGFR2 (k=2 and k=3).",
        tags=("oncology", "k3"),
    ),
    DatasetSpec(
        name="mtd2025_selectivity",
        family="mtd2025",
        task_kind=TaskKind.SELECTIVITY,
        metric_profile=MetricProfile.SELECTIVITY,
        num_tasks=2,
        num_targets="variable",
        required=(RequiredAsset("receptors_official_v2", glob="*.pdb"),),
        default_molecules_per_task=1000,
        baseline_dataset_key="mtd2025_selectivity",
        notes="Positive targets vs. zero-shot anti-targets (hERG, JAK2 isoform).",
        tags=("selectivity", "zero_shot_guidance"),
    ),
    DatasetSpec(
        name="crossdocked2020",
        family="crossdocked",
        task_kind=TaskKind.SINGLE_TARGET,
        metric_profile=MetricProfile.SBDD_K1,
        num_tasks=100,
        num_targets=1,
        required=(
            RequiredAsset(
                "crossdocked2020",
                glob="*.pt",
                min_bytes=1_000_000,
                why="prepared 100-target test split with pocket tensors",
            ),
            RequiredAsset("receptors_official_v2", glob="*.pdb"),
        ),
        default_molecules_per_task=100,
        baseline_dataset_key="crossdocked2020",
        resolver="lamdiff.data.prepare_crossdocked",
        notes=(
            "K=1 SBDD entrance ticket. Requires the standard 100-target test split; "
            "Vina Dock must be reported separately from Vina Score."
        ),
        tags=("sbdd", "k1", "missing_assets"),
    ),
    DatasetSpec(
        name="dualdiff_external",
        family="dualdiff",
        task_kind=TaskKind.MULTI_TARGET,
        metric_profile=MetricProfile.MTD_MULTI,
        num_tasks=0,
        num_targets=2,
        required=(
            RequiredAsset(
                "dualdiff_external",
                glob="*.csv",
                why="external synergistic target pairs (task definitions only)",
            ),
            RequiredAsset("receptors_official_v2", glob="*.pdb"),
        ),
        default_molecules_per_task=100,
        baseline_dataset_key="dualdiff_external",
        resolver="lamdiff.data.prepare_dualdiff",
        notes=(
            "Optional external generalisation set. Task definition (synergy) differs from "
            "MTD2025 (dual binding); do not present as a like-for-like row without a note."
        ),
        tags=("external", "missing_assets"),
    ),
)

_REGISTRY: Dict[str, DatasetSpec] = {spec.name: spec for spec in _SPECS}


def list_specs(include_unavailable: bool = True) -> List[DatasetSpec]:
    """All registered specs, optionally filtered to those whose assets are present."""
    if include_unavailable:
        return list(_SPECS)
    return [s for s in _SPECS if s.check().ok]


def get_spec(name: str) -> DatasetSpec:
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        raise KeyError(
            f"unknown dataset {name!r}; registered: {sorted(_REGISTRY)}"
        ) from exc


def resolve_names(names: Sequence[str], *, all_available: bool = False) -> List[DatasetSpec]:
    """Map CLI arguments to specs.

    Accepts explicit names, the sentinel ``all`` (every registered dataset) or
    ``all-available`` (only datasets whose assets exist).  An empty request defaults to
    ``all-available`` so a full run never dies on a dataset that was never provisioned.
    """
    # Accept comma- or whitespace-separated names: `--datasets a,b` is what people type,
    # and silently treating it as one unknown dataset would be a confusing failure.
    requested: List[str] = []
    for item in names:
        requested.extend(part for part in str(item).replace(",", " ").split() if part)
    # De-duplicate while preserving order: a repeated name must not double the GPU budget.
    requested = list(dict.fromkeys(requested))
    if not requested:
        return list_specs(include_unavailable=False)
    if "all" in requested:
        return list_specs()
    if "all-available" in requested:
        return list_specs(include_unavailable=False)
    specs: List[DatasetSpec] = [get_spec(name) for name in requested]
    if all_available:
        specs = [s for s in specs if s.check().ok]
    return specs


def availability_report(specs: Optional[Iterable[DatasetSpec]] = None) -> List[Dict[str, object]]:
    """Structured report used by ``--list-datasets`` and by the run manifest."""
    return [s.check().as_dict() for s in (specs if specs is not None else _SPECS)]


def preflight(specs: Sequence[DatasetSpec], data_root: Optional[Path] = None) -> None:
    """Fail fast, with every problem listed at once, before any GPU work begins."""
    problems: List[str] = []
    for spec in specs:
        avail = spec.check(data_root)
        if not avail.ok:
            problems.append(avail.explain())
    if problems:
        raise DatasetUnavailableError(
            f"{len(problems)} dataset(s) not ready:\n\n" + "\n\n".join(problems)
        )
