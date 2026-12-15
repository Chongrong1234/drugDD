"""Provenance-tracked baseline registry.

Every baseline number used in a table must be loadable through this module, which
enforces two rules at load time:

1.  **Traceability.**  A ``reported`` record must name the paper and the exact table/column
    it came from.  A ``remeasured`` record must name the run id and the docking
    configuration that produced it.  Records that satisfy neither are rejected — this is
    what structurally prevents hand-typed constants from entering a results table.
2.  **Statistic annotation.**  Every record declares *which aggregate* it is (pool mean,
    top-50 mean, single best molecule, ...), so comparisons can be aligned by
    :mod:`lamdiff.evaluation.protocol` instead of silently mixing aggregates.

Baselines live in ``configs/baselines/*.yaml`` so adding or correcting one is a data edit,
not a code change.  :func:`load_store` validates the whole file up front and raises
:class:`BaselineProvenanceError` on any violation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from lamdiff.evaluation.protocol import Statistic
from lamdiff.utils.paths import get_default_config_dir

try:  # PyYAML is a hard dependency of the training stack, but keep import defensive.
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]


class BaselineProvenanceError(ValueError):
    """Raised when a baseline record cannot be traced to a source."""


ALLOWED_PROVENANCE = {"reported", "remeasured"}
ALLOWED_METRIC_DEFINITIONS = {
    "VinaDock",
    "VinaScore",
    "QED",
    "SA",
    "PoseBusters",
    "SuccessRate",
    "Latency",
    "Other",
}


@dataclass(frozen=True)
class BaselineRecord:
    """One baseline number, with the metadata required to justify using it."""

    method: str
    dataset: str
    metric: str
    metric_definition: str
    statistic: Optional[Statistic]
    statistic_param: Optional[float]
    value: Optional[float]
    provenance: str
    paper: Optional[str] = None
    table_ref: Optional[str] = None
    protocol_note: str = ""
    run_id: Optional[str] = None
    docking_config: Optional[str] = None
    pairs: Tuple[str, ...] = ()
    unavailable_reason: Optional[str] = None
    extra: Mapping[str, object] = field(default_factory=dict)

    def key(self) -> Tuple[str, str, str, Tuple[str, ...]]:
        return (self.method, self.dataset, self.metric, tuple(sorted(self.pairs)))

    def validate(self) -> None:
        if self.provenance not in ALLOWED_PROVENANCE:
            raise BaselineProvenanceError(
                f"{self.method}/{self.dataset}/{self.metric}: provenance must be one of "
                f"{sorted(ALLOWED_PROVENANCE)}, got {self.provenance!r}"
            )
        if self.metric_definition not in ALLOWED_METRIC_DEFINITIONS:
            raise BaselineProvenanceError(
                f"{self.method}/{self.dataset}/{self.metric}: unknown metric_definition "
                f"{self.metric_definition!r}; allowed {sorted(ALLOWED_METRIC_DEFINITIONS)}"
            )
        if self.provenance == "reported":
            missing = [
                name
                for name, val in (
                    ("paper", self.paper),
                    ("table_ref", self.table_ref),
                    ("statistic", self.statistic),
                )
                if val in (None, "")
            ]
            if missing:
                raise BaselineProvenanceError(
                    f"{self.method}/{self.dataset}/{self.metric}: reported baseline is "
                    f"missing {missing}; every quoted number must cite paper, table_ref "
                    f"and the statistic it reports"
                )
        else:  # remeasured
            missing = [
                name
                for name, val in (
                    ("run_id", self.run_id),
                    ("docking_config", self.docking_config),
                    ("statistic", self.statistic),
                )
                if val in (None, "")
            ]
            if missing:
                raise BaselineProvenanceError(
                    f"{self.method}/{self.dataset}/{self.metric}: remeasured baseline is "
                    f"missing {missing}"
                )
        if self.value is None and not self.unavailable_reason:
            raise BaselineProvenanceError(
                f"{self.method}/{self.dataset}/{self.metric}: value is null but no "
                f"unavailable_reason was given"
            )
        if (
            self.statistic is Statistic.TOP_K_MEAN
            and not self.statistic_param
            and self.value is not None
        ):
            raise BaselineProvenanceError(
                f"{self.method}/{self.dataset}/{self.metric}: top_k_mean requires "
                f"statistic_param (the k)"
            )


def _parse_record(raw: Mapping[str, object], source: Path) -> BaselineRecord:
    stat_raw = raw.get("statistic")
    statistic: Optional[Statistic] = None
    if stat_raw:
        try:
            statistic = Statistic(str(stat_raw))
        except ValueError as exc:
            raise BaselineProvenanceError(
                f"{source.name}: unknown statistic {stat_raw!r}; "
                f"allowed {[s.value for s in Statistic]}"
            ) from exc

    pairs_raw = raw.get("pairs") or ()
    if isinstance(pairs_raw, str):
        pairs_raw = (pairs_raw,)

    return BaselineRecord(
        method=str(raw["method"]),
        dataset=str(raw["dataset"]),
        metric=str(raw["metric"]),
        metric_definition=str(raw.get("metric_definition", "VinaDock")),
        statistic=statistic,
        statistic_param=(
            float(raw["statistic_param"]) if raw.get("statistic_param") is not None else None
        ),
        value=float(raw["value"]) if raw.get("value") is not None else None,
        provenance=str(raw.get("provenance", "reported")),
        paper=raw.get("paper"),
        table_ref=raw.get("table_ref"),
        protocol_note=str(raw.get("protocol_note", "")),
        run_id=raw.get("run_id"),
        docking_config=raw.get("docking_config"),
        pairs=tuple(str(p) for p in pairs_raw),
        unavailable_reason=raw.get("unavailable_reason"),
        extra={
            k: v
            for k, v in raw.items()
            if k
            not in {
                "method",
                "dataset",
                "metric",
                "metric_definition",
                "statistic",
                "statistic_param",
                "value",
                "provenance",
                "paper",
                "table_ref",
                "protocol_note",
                "run_id",
                "docking_config",
                "pairs",
                "unavailable_reason",
            }
        },
    )


@dataclass
class BaselineStore:
    """Validated collection of :class:`BaselineRecord`."""

    records: List[BaselineRecord] = field(default_factory=list)
    sources: Tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        index: Dict[Tuple[str, str, str, Tuple[str, ...]], BaselineRecord] = {}
        for rec in self.records:
            rec.validate()
            if rec.key() in index:
                raise BaselineProvenanceError(
                    f"duplicate baseline record for {rec.key()} "
                    f"(method/dataset/metric/pairs must be unique)"
                )
            index[rec.key()] = rec
        self._index = index

    def get(
        self,
        method: str,
        dataset: str,
        metric: str,
        pairs: Sequence[str] = (),
    ) -> Optional[BaselineRecord]:
        """Look up a record; a pair-specific record wins over the aggregate one."""
        if pairs:
            rec = self._index.get((method, dataset, metric, tuple(sorted(pairs))))
            if rec is not None:
                return rec
        return self._index.get((method, dataset, metric, ()))

    def methods(self, dataset: str) -> List[str]:
        return sorted(
            {r.method for r in self.records if r.dataset == dataset and r.value is not None}
        )

    def for_dataset(self, dataset: str) -> List[BaselineRecord]:
        return [r for r in self.records if r.dataset == dataset]

    def to_dict(self) -> Dict[str, object]:
        return {
            "sources": [str(p) for p in self.sources],
            "num_records": len(self.records),
            "records": [
                {
                    "method": r.method,
                    "dataset": r.dataset,
                    "metric": r.metric,
                    "metric_definition": r.metric_definition,
                    "statistic": r.statistic.value if r.statistic else None,
                    "statistic_param": r.statistic_param,
                    "value": r.value,
                    "provenance": r.provenance,
                    "paper": r.paper,
                    "table_ref": r.table_ref,
                    "protocol_note": r.protocol_note,
                    "pairs": list(r.pairs),
                }
                for r in self.records
            ],
        }


def load_store(paths: Optional[Iterable[Path]] = None) -> BaselineStore:
    """Load and validate every ``configs/baselines/*.yaml`` file."""
    if yaml is None:  # pragma: no cover
        raise RuntimeError("PyYAML is required to load baseline configs")
    if paths is None:
        base = get_default_config_dir() / "baselines"
        paths = sorted(base.glob("*.yaml")) if base.is_dir() else []
    resolved = [Path(p) for p in paths]
    records: List[BaselineRecord] = []
    for path in resolved:
        if not path.exists():
            raise BaselineProvenanceError(f"baseline config not found: {path}")
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(payload, dict) or "records" not in payload:
            raise BaselineProvenanceError(
                f"{path.name}: expected a mapping with a top-level 'records' list"
            )
        raw_records = payload["records"]
        if not isinstance(raw_records, list):
            raise BaselineProvenanceError(f"{path.name}: 'records' must be a list")
        for raw in raw_records:
            if not isinstance(raw, dict):
                raise BaselineProvenanceError(
                    f"{path.name}: each record must be a mapping, got {type(raw).__name__}"
                )
            records.append(_parse_record(raw, path))
    return BaselineStore(records=records, sources=tuple(resolved))
