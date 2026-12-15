"""Tests for the dataset registry: every dataset must resolve, and missing assets must
fail fast with an actionable message rather than degrading silently.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lamdiff.data.registry import (
    DatasetSpec,
    DatasetUnavailableError,
    MetricProfile,
    RequiredAsset,
    TaskKind,
    availability_report,
    get_spec,
    list_specs,
    preflight,
    resolve_names,
)


def test_every_registered_spec_is_well_formed():
    specs = list_specs()
    assert specs, "registry must not be empty"
    for spec in specs:
        assert spec.name
        assert isinstance(spec.task_kind, TaskKind)
        assert isinstance(spec.metric_profile, MetricProfile)
        assert spec.baseline_dataset_key or spec.name
        assert spec.num_tasks >= 0
        if spec.task_kind is TaskKind.SINGLE_TARGET:
            assert spec.num_targets == 1


def test_mtd2025_datasets_are_registered_with_expected_shapes():
    ts1 = get_spec("mtd2025_ts1")
    assert ts1.num_tasks == 20
    assert ts1.num_targets == 2
    assert ts1.metric_profile is MetricProfile.MTD_MULTI

    onc = get_spec("mtd2025_oncology")
    assert onc.num_targets == "variable"
    assert "k3" in onc.tags

    sbdd = get_spec("crossdocked2020")
    assert sbdd.task_kind is TaskKind.SINGLE_TARGET
    assert sbdd.metric_profile is MetricProfile.SBDD_K1


def test_unknown_dataset_raises_with_registered_names():
    with pytest.raises(KeyError, match="unknown dataset"):
        get_spec("imagenet")


def test_resolve_names_defaults_to_available_only(tmp_path, monkeypatch):
    monkeypatch.setenv("LAMDIFF_DATA_ROOT", str(tmp_path))
    specs = resolve_names([])  # nothing on disk -> empty, but must not raise
    assert isinstance(specs, list)


def test_resolve_names_all_and_explicit(monkeypatch, tmp_path):
    monkeypatch.setenv("LAMDIFF_DATA_ROOT", str(tmp_path))
    assert {s.name for s in resolve_names(["all"])} == {s.name for s in list_specs()}
    assert [s.name for s in resolve_names(["mtd2025_ts1"])] == ["mtd2025_ts1"]


def test_availability_reports_missing_assets_with_hint(tmp_path):
    spec = DatasetSpec(
        name="toy",
        family="toy",
        task_kind=TaskKind.SINGLE_TARGET,
        metric_profile=MetricProfile.SBDD_K1,
        num_tasks=1,
        num_targets=1,
        required=(RequiredAsset("toy", glob="*.pt", why="prepared bundle"),),
        resolver="lamdiff.data.prepare_toy",
    )
    avail = spec.check(tmp_path)
    assert avail.ok is False
    text = avail.explain()
    assert "not available" in text
    assert "prepare_toy" in text
    assert "prepared bundle" in text


def test_spec_with_satisfied_assets_is_available(tmp_path):
    (tmp_path / "toydata").mkdir()
    (tmp_path / "toydata" / "bundle.pt").write_bytes(b"x" * 2048)
    spec = DatasetSpec(
        name="toy2",
        family="toy",
        task_kind=TaskKind.SINGLE_TARGET,
        metric_profile=MetricProfile.SBDD_K1,
        num_tasks=1,
        num_targets=1,
        required=(RequiredAsset("toydata", glob="*.pt", min_bytes=1024),),
    )
    assert spec.check(tmp_path).ok is True
    assert "is available" in spec.check(tmp_path).explain()


def test_require_raises_unavailable_error(tmp_path):
    spec = DatasetSpec(
        name="toy3",
        family="toy",
        task_kind=TaskKind.SINGLE_TARGET,
        metric_profile=MetricProfile.SBDD_K1,
        num_tasks=1,
        num_targets=1,
        required=(RequiredAsset("absent", glob="*.pt"),),
    )
    with pytest.raises(DatasetUnavailableError):
        spec.require(tmp_path)


def test_preflight_lists_all_problems_at_once(tmp_path, monkeypatch):
    monkeypatch.setenv("LAMDIFF_DATA_ROOT", str(tmp_path))
    specs = [get_spec("crossdocked2020"), get_spec("dualdiff_external")]
    with pytest.raises(DatasetUnavailableError) as excinfo:
        preflight(specs, tmp_path)
    message = str(excinfo.value)
    assert "crossdocked2020" in message
    assert "dualdiff_external" in message


def test_availability_report_is_json_serialisable(tmp_path, monkeypatch):
    monkeypatch.setenv("LAMDIFF_DATA_ROOT", str(tmp_path))
    report = availability_report()
    assert len(report) == len(list_specs())
    for row in report:
        assert set(row) == {"dataset", "available", "missing", "data_root"}
        assert isinstance(row["missing"], list)


def test_real_data_root_state_is_reported_not_crashed():
    """On a machine with no data the registry must still answer, not explode."""
    rows = {r["dataset"]: r for r in availability_report()}
    assert "mtd2025_ts1" in rows
    assert isinstance(rows["mtd2025_ts1"]["available"], bool)


def test_resolve_names_accepts_comma_separated_arguments():
    names = [s.name for s in resolve_names(["mtd2025_ts1,mtd2025_ts2"])]
    assert names == ["mtd2025_ts1", "mtd2025_ts2"]


def test_resolve_names_accepts_mixed_separators_and_duplicates():
    names = [s.name for s in resolve_names(["mtd2025_ts1", "mtd2025_ts2, mtd2025_ts1"])]
    assert names == ["mtd2025_ts1", "mtd2025_ts2"]
