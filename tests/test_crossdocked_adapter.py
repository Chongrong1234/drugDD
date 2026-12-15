"""Tests for the CrossDocked2020 adapter.

The adapter must (a) turn an auditable CSV into K=1 tasks, (b) compute the pocket centre
from the co-crystal ligand when not supplied, and (c) fail loudly — never synthesise
placeholder tasks — when the data is absent.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from lamdiff.data.registry import DatasetUnavailableError
from lamdiff.evaluation.benchmarks.crossdocked import (
    BUNDLE_SCHEMA_VERSION,
    CrossDockedEntry,
    build_crossdocked_tasks,
    load_or_build_bundle,
    preflight,
    read_pair_table,
)

HEADER = "target_id,sequence,pdb_path,ligand_path,cx,cy,cz,box\n"


def _write_ligand(path: Path) -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1O"))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    mol = Chem.RemoveHs(mol)
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()


def _write_pdb(path: Path) -> None:
    path.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n",
        encoding="utf-8",
    )


def _make_table(tmp_path: Path, rows: list[str]) -> Path:
    (tmp_path / "rec.pdb").write_text("", encoding="utf-8")
    (tmp_path / "lig.sdf").write_text("", encoding="utf-8")
    _write_pdb(tmp_path / "rec.pdb")
    _write_ligand(tmp_path / "lig.sdf")
    csv_path = tmp_path / "test_pairs.csv"
    csv_path.write_text(HEADER + "".join(rows), encoding="utf-8")
    return csv_path


# --------------------------------------------------------------------------------------
def test_read_pair_table_with_explicit_centre(tmp_path):
    csv_path = _make_table(
        tmp_path,
        ["1abc_A,MSKGEELFT,rec.pdb,lig.sdf,1.0,2.0,3.0,22\n"],
    )
    entries = read_pair_table(csv_path)
    assert len(entries) == 1
    entry = entries[0]
    assert entry.target_id == "1abc_A"
    assert entry.sequence == "MSKGEELFT"
    assert entry.center == (1.0, 2.0, 3.0)
    assert entry.box == pytest.approx(22.0)


def test_centre_is_computed_from_ligand_when_absent(tmp_path):
    csv_path = _make_table(
        tmp_path,
        ["1abc_A,MSKGEELFT,rec.pdb,lig.sdf,,,\n"],
    )
    entries = read_pair_table(csv_path)
    centre = entries[0].center
    assert all(isinstance(c, float) for c in centre)
    assert any(abs(c) > 1e-6 for c in centre), "centroid must come from the ligand, not zeros"


def test_default_box_is_twenty_angstrom(tmp_path):
    csv_path = _make_table(tmp_path, ["1abc_A,MSK,rec.pdb,lig.sdf,0,0,0\n"])
    assert read_pair_table(csv_path)[0].box == pytest.approx(20.0)


def test_missing_required_column_raises(tmp_path):
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("target_id,sequence\n1abc_A,MSK\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required column"):
        read_pair_table(csv_path)


def test_duplicate_target_id_raises(tmp_path):
    csv_path = _make_table(
        tmp_path,
        [
            "1abc_A,MSK,rec.pdb,lig.sdf,0,0,0\n",
            "1abc_A,MSK,rec.pdb,lig.sdf,0,0,0\n",
        ],
    )
    with pytest.raises(ValueError, match="duplicate target_id"):
        read_pair_table(csv_path)


def test_missing_file_in_row_raises(tmp_path):
    csv_path = tmp_path / "t.csv"
    csv_path.write_text(HEADER + "x,MSK,nope.pdb,nope.sdf,0,0,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="file not found"):
        read_pair_table(csv_path)


def test_absent_table_raises_dataset_unavailable_with_hint():
    with pytest.raises(DatasetUnavailableError, match="test_pairs.csv"):
        read_pair_table(Path("/nonexistent/dir/test_pairs.csv"))


def test_bundle_roundtrip_and_cache(tmp_path):
    csv_path = _make_table(tmp_path, ["1abc_A,MSK,rec.pdb,lig.sdf,0,0,0\n"])
    assert csv_path.parent == tmp_path
    first = load_or_build_bundle(tmp_path)
    assert len(first) == 1
    bundles = sorted(tmp_path.glob("processed_crossdocked100_*.pt"))
    assert bundles, "first load must write a cached bundle"

    second = load_or_build_bundle(tmp_path)
    assert [e.target_id for e in second] == [e.target_id for e in first]


def test_build_tasks_produces_k1_generation_tasks(tmp_path):
    _make_table(
        tmp_path,
        [
            "t1,MSK,rec.pdb,lig.sdf,0,0,0\n",
            "t2,MST,rec.pdb,lig.sdf,0,0,0\n",
        ],
    )
    tasks = build_crossdocked_tasks(
        molecules_per_task=50, dock_molecules=20, data_dir=tmp_path, seed=100
    )
    assert len(tasks) == 2
    for i, task in enumerate(tasks):
        assert task.k == 1
        assert task.targets == (f"t{i + 1}",)
        assert task.molecules == 50
        assert task.docked_count() == 20
        assert task.seed == 100 + i
        assert "k1" in task.tags


def test_build_tasks_limit(tmp_path):
    _make_table(tmp_path, [f"t{i},MSK,rec.pdb,lig.sdf,0,0,0\n" for i in range(5)])
    tasks = build_crossdocked_tasks(data_dir=tmp_path, limit=2)
    assert len(tasks) == 2


def test_entry_to_task_carries_reference_smiles():
    entry = CrossDockedEntry(
        target_id="t",
        sequence="MSK",
        pdb_path="p.pdb",
        ligand_path="l.sdf",
        center=(0.0, 0.0, 0.0),
        reference_smiles="CCO",
    )
    task = entry.to_task(molecules=10, dock_molecules=5)
    assert task.reference_active_smiles == ("CCO",)
    assert task.docked_count() == 5


def test_preflight_reports_missing_state_without_raising(tmp_path):
    info = preflight(tmp_path)
    assert info["dataset"] == "crossdocked2020"
    assert info["pair_table_present"] is False
    assert "test_pairs.csv" in info["hint"]
    assert BUNDLE_SCHEMA_VERSION == 1
