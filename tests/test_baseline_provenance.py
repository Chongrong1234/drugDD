"""Tests for the provenance-tracked baseline registry.

The registry exists so that no number reaches a table without a citation or a run id.
These tests pin that contract.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from lamdiff.evaluation.baselines import (
    BaselineProvenanceError,
    load_store,
)
from lamdiff.evaluation.protocol import Statistic

REPO_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "baselines" / "lamgen.yaml"


def _write(tmp_path: Path, records: list) -> Path:
    path = tmp_path / "test_baselines.yaml"
    path.write_text(yaml.safe_dump({"records": records}), encoding="utf-8")
    return path


BASE_RECORD = {
    "method": "LaMGen",
    "dataset": "mtd2025_ts1",
    "metric": "top50_mean_vina",
    "metric_definition": "VinaDock",
    "statistic": "top_k_mean",
    "statistic_param": 50,
    "value": -8.63,
    "provenance": "reported",
    "paper": "LaMGen, Nat. Commun. 2026",
    "table_ref": "Official Test Set 1 summary",
}


# --------------------------------------------------------------------------------------
# Real config must load and carry the statistic annotations we rely on
# --------------------------------------------------------------------------------------
def test_repo_config_loads_and_validates():
    store = load_store([REPO_CONFIG])
    assert len(store.records) > 0
    assert "LaMGen" in store.methods("mtd2025_ts1")


def test_ts2_aggregate_and_per_pair_carry_different_statistics():
    """The exact situation that produced the spurious 4 kcal/mol gap."""
    store = load_store([REPO_CONFIG])

    aggregate = store.get("LaMGen", "mtd2025_ts2", "max_vina")
    assert aggregate is not None
    assert aggregate.statistic is Statistic.MEAN_ALL
    assert aggregate.value == pytest.approx(-8.69)

    per_pair = store.get("LaMGen", "mtd2025_ts2", "max_vina", pairs=["P21917_WT", "P47870_WT"])
    assert per_pair is not None
    assert per_pair.statistic is Statistic.TOP1_BEST
    assert per_pair.value == pytest.approx(-8.90)

    # A pair-specific lookup must win over the aggregate.
    assert per_pair.statistic is not aggregate.statistic


def test_pair_specific_lookup_falls_back_to_aggregate():
    store = load_store([REPO_CONFIG])
    rec = store.get("LaMGen", "mtd2025_ts2", "qed", pairs=["P21917_WT", "P47870_WT"])
    assert rec is not None
    assert rec.value == pytest.approx(0.549)


# --------------------------------------------------------------------------------------
# Validation must reject untraceable numbers
# --------------------------------------------------------------------------------------
def test_reported_record_without_paper_is_rejected(tmp_path):
    bad = dict(BASE_RECORD)
    bad.pop("paper")
    path = _write(tmp_path, [bad])
    with pytest.raises(BaselineProvenanceError, match="paper"):
        load_store([path])


def test_reported_record_without_statistic_is_rejected(tmp_path):
    bad = dict(BASE_RECORD)
    bad.pop("statistic")
    path = _write(tmp_path, [bad])
    with pytest.raises(BaselineProvenanceError, match="statistic"):
        load_store([path])


def test_remeasured_record_requires_run_id_and_docking_config(tmp_path):
    rec = dict(BASE_RECORD)
    rec["provenance"] = "remeasured"
    rec.pop("paper")
    rec.pop("table_ref")
    path = _write(tmp_path, [rec])
    with pytest.raises(BaselineProvenanceError, match="run_id"):
        load_store([path])

    rec["run_id"] = "run-123"
    rec["docking_config"] = "vina1.2.7 exhaustiveness=32 box=20"
    path = _write(tmp_path, [rec])
    store = load_store([path])
    assert store.records[0].run_id == "run-123"


def test_unknown_provenance_is_rejected(tmp_path):
    rec = dict(BASE_RECORD)
    rec["provenance"] = "vibes"
    with pytest.raises(BaselineProvenanceError, match="provenance"):
        load_store([_write(tmp_path, [rec])])


def test_unknown_statistic_is_rejected(tmp_path):
    rec = dict(BASE_RECORD)
    rec["statistic"] = "mean_of_whatever"
    with pytest.raises(BaselineProvenanceError, match="unknown statistic"):
        load_store([_write(tmp_path, [rec])])


def test_unknown_metric_definition_is_rejected(tmp_path):
    rec = dict(BASE_RECORD)
    rec["metric_definition"] = "VinaVibes"
    with pytest.raises(BaselineProvenanceError, match="metric_definition"):
        load_store([_write(tmp_path, [rec])])


def test_null_value_requires_reason(tmp_path):
    rec = dict(BASE_RECORD)
    rec["value"] = None
    with pytest.raises(BaselineProvenanceError, match="unavailable_reason"):
        load_store([_write(tmp_path, [rec])])

    rec["unavailable_reason"] = "not reported in source"
    store = load_store([_write(tmp_path, [rec])])
    assert store.records[0].value is None


def test_top_k_mean_requires_param(tmp_path):
    rec = dict(BASE_RECORD)
    rec.pop("statistic_param")
    with pytest.raises(BaselineProvenanceError, match="statistic_param"):
        load_store([_write(tmp_path, [rec])])


def test_duplicate_records_are_rejected(tmp_path):
    path = _write(tmp_path, [BASE_RECORD, dict(BASE_RECORD)])
    with pytest.raises(BaselineProvenanceError, match="duplicate"):
        load_store([path])


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(BaselineProvenanceError, match="not found"):
        load_store([tmp_path / "nope.yaml"])


def test_store_serialises_for_manifest(tmp_path):
    store = load_store([REPO_CONFIG])
    payload = store.to_dict()
    assert payload["num_records"] == len(store.records)
    assert all("provenance" in rec for rec in payload["records"])
