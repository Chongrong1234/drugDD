"""Zero Data Leakage audit tests (SeqID stratification, Murcko scaffold exclusion, Tanimoto < 0.6)."""

from __future__ import annotations

import json
from pathlib import Path

from rdkit import Chem, DataStructs

from lamdiff.data.mock_fixtures import (
    GOLD_STANDARD_ONCOLOGY_ACTIVES,
    MOCK_DRUGLIKE_POOL_SMILES,
    TARGET_PROTEIN_SEQUENCES,
)
from lamdiff.data.splits import (
    compute_pairwise_seq_identity,
    filter_training_corpus_zero_leakage,
    get_canonical_murcko_scaffold,
    get_morgan_fingerprint,
    stratify_target_pairs_by_seqid,
)


def test_37_gold_standard_actives_and_leakage_filter(tmp_path: Path) -> None:
    """Verify all 37 oncology gold-standard actives are valid and 100% filtered on leak injection."""
    total_refs = sum(len(v) for v in GOLD_STANDARD_ONCOLOGY_ACTIVES.values())
    assert total_refs == 37, f"Expected 37 gold-standard actives, got {total_refs}"

    exact_leak = GOLD_STANDARD_ONCOLOGY_ACTIVES["EGFR_HER2"][0]
    pi3k_active = GOLD_STANDARD_ONCOLOGY_ACTIVES["PI3K_mTOR"][1]
    same_scaffold_leak = pi3k_active.replace("CC1=C(", "CCC1=C(")
    aee788 = GOLD_STANDARD_ONCOLOGY_ACTIVES["EGFR_HER2_VEGFR2"][0]
    high_tanimoto_leak = aee788.replace("CCN1CCN(CC1)", "CCN1CCCN(CC1)")
    invalid_smiles = "INVALID_SMILES_TOKEN((("

    contaminated_train = list(MOCK_DRUGLIKE_POOL_SMILES) + [
        exact_leak,
        same_scaffold_leak,
        high_tanimoto_leak,
        invalid_smiles,
    ]

    audit_file = tmp_path / "logs" / "data_leakage_audit.json"
    result = filter_training_corpus_zero_leakage(
        train_smiles=contaminated_train,
        reference_actives_by_system=GOLD_STANDARD_ONCOLOGY_ACTIVES,
        tanimoto_cutoff=0.6,
        audit_log_path=audit_file,
    )

    assert audit_file.exists()
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    assert audit["audit_passed"] is True
    assert audit["total_reference_actives"] == 37
    assert audit["removed_by_exact_match"] >= 1
    assert audit["removed_by_murcko_scaffold"] >= 1
    assert audit["invalid_smiles_count"] >= 1
    assert (
        audit["initial_train_count"]
        == audit["retained_train_count"]
        + audit["removed_total_count"]
        + audit["invalid_smiles_count"]
    )
    assert audit["post_filter_scaffold_overlap_count"] == 0
    assert audit["post_filter_max_tanimoto"] < 0.6

    ref_scaffolds = set()
    ref_fps = []
    for smi_list in GOLD_STANDARD_ONCOLOGY_ACTIVES.values():
        for smi in smi_list:
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None
            ref_scaffolds.add(get_canonical_murcko_scaffold(mol))
            ref_fps.append(get_morgan_fingerprint(mol))

    for clean_smi in result.clean_smiles:
        mol = Chem.MolFromSmiles(clean_smi)
        assert mol is not None
        assert get_canonical_murcko_scaffold(mol) not in ref_scaffolds
        sims = DataStructs.BulkTanimotoSimilarity(get_morgan_fingerprint(mol), ref_fps)
        assert max(sims) < 0.6


def test_protein_seqid_stratification() -> None:
    """Verify protein pair stratification into SeqID < 0.4 unseen and SeqID > 0.8 homologs."""
    train_targets = {
        "EGFR": TARGET_PROTEIN_SEQUENCES["EGFR"],
        "PI3K": TARGET_PROTEIN_SEQUENCES["PI3K"],
    }
    eval_targets = {
        "EGFR": TARGET_PROTEIN_SEQUENCES["EGFR"],
        "HER2": TARGET_PROTEIN_SEQUENCES["HER2"],
        "mTOR": TARGET_PROTEIN_SEQUENCES["mTOR"],
        "DRD2": TARGET_PROTEIN_SEQUENCES["DRD2"],
        "BACE1": TARGET_PROTEIN_SEQUENCES["BACE1"],
        "HDAC6": TARGET_PROTEIN_SEQUENCES["HDAC6"],
    }

    assert compute_pairwise_seq_identity(eval_targets["EGFR"], eval_targets["HER2"]) > 0.80
    assert compute_pairwise_seq_identity(eval_targets["EGFR"], eval_targets["DRD2"]) < 0.40
    assert compute_pairwise_seq_identity(train_targets["PI3K"], eval_targets["BACE1"]) < 0.40

    buckets = stratify_target_pairs_by_seqid(
        train_target_sequences=train_targets,
        eval_target_sequences=eval_targets,
        candidate_pairs=[
            ("DRD2", "BACE1"),
            ("DRD2", "HDAC6"),
            ("HER2", "mTOR"),
        ],
        low_cutoff=0.4,
        high_cutoff=0.8,
    )

    lt_04_pairs = [tuple(x["pair"]) for x in buckets["seqid_lt_04"]]
    gt_08_pairs = [tuple(x["pair"]) for x in buckets["seqid_gt_08"]]

    assert ("DRD2", "BACE1") in lt_04_pairs
    assert ("DRD2", "HDAC6") in lt_04_pairs
    assert ("HER2", "mTOR") in gt_08_pairs
