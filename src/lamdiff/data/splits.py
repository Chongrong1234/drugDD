"""Zero-Data-Leakage split builder and Murcko/Tanimoto decontamination filter.

Implements Guardrail 2:
1. Protein sequence similarity stratification (SeqID < 0.4 unseen vs SeqID > 0.8 homologs).
2. Strict removal of any Stage 1 / Stage 2 training molecule sharing a Bemis-Murcko
   scaffold OR having Morgan fingerprint (radius=2, 2048 bits) Tanimoto >= 0.6 with any
   benchmark reference active ligand, emitting ``data_leakage_audit.json`` with exact
   row-level accounting (including ``invalid_smiles_count``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold


@dataclass
class DecontaminationResult:
    """Result container for training corpus decontamination and leakage audit."""

    clean_smiles: List[str]
    removed_records: List[Dict[str, Any]]
    audit_report: Dict[str, Any]


def compute_pairwise_seq_identity(seq_a: str, seq_b: str) -> float:
    """Compute exact global Needleman-Wunsch sequence identity normalized by shorter length."""
    a = seq_a.strip().upper()
    b = seq_b.strip().upper()
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    n, m = len(a), len(b)
    scores = np.zeros((n + 1, m + 1), dtype=np.int32)
    matches = np.zeros((n + 1, m + 1), dtype=np.int32)

    for i in range(1, n + 1):
        scores[i, 0] = -i
    for j in range(1, m + 1):
        scores[0, j] = -j

    for i in range(1, n + 1):
        ca = a[i - 1]
        for j in range(1, m + 1):
            is_match = 1 if ca == b[j - 1] else 0
            diag_score = scores[i - 1, j - 1] + (2 if is_match else -1)
            up_score = scores[i - 1, j] - 1
            left_score = scores[i, j - 1] - 1

            if diag_score >= up_score and diag_score >= left_score:
                scores[i, j] = diag_score
                matches[i, j] = matches[i - 1, j - 1] + is_match
            elif up_score >= left_score:
                scores[i, j] = up_score
                matches[i, j] = matches[i - 1, j]
            else:
                scores[i, j] = left_score
                matches[i, j] = matches[i, j - 1]

    ident = float(matches[n, m]) / float(min(n, m))
    return float(min(1.0, max(0.0, ident)))


def stratify_target_pairs_by_seqid(
    train_target_sequences: Mapping[str, str],
    eval_target_sequences: Mapping[str, str],
    candidate_pairs: Sequence[Tuple[str, str]],
    low_cutoff: float = 0.4,
    high_cutoff: float = 0.8,
) -> Dict[str, List[Dict[str, Any]]]:
    """Stratify evaluation target pairs into ``SeqID < 0.4``, ``[0.4, 0.8]``, and ``> 0.8`` buckets."""
    cache: Dict[str, float] = {}
    for t_name, t_seq in eval_target_sequences.items():
        if not train_target_sequences:
            cache[t_name] = 0.0
        else:
            cache[t_name] = max(
                compute_pairwise_seq_identity(t_seq, tr_seq)
                for tr_seq in train_target_sequences.values()
            )

    buckets: Dict[str, List[Dict[str, Any]]] = {
        "seqid_lt_04": [],
        "seqid_mid_04_08": [],
        "seqid_gt_08": [],
    }
    for p1, p2 in candidate_pairs:
        s1 = cache[p1]
        s2 = cache[p2]
        pair_max_seqid = max(s1, s2)
        pair_min_seqid = min(s1, s2)
        entry = {
            "pair": [p1, p2],
            "seqid_p1": round(s1, 4),
            "seqid_p2": round(s2, 4),
            "max_train_seqid": round(pair_max_seqid, 4),
            "min_train_seqid": round(pair_min_seqid, 4),
        }
        if pair_max_seqid < low_cutoff:
            buckets["seqid_lt_04"].append(entry)
        elif pair_min_seqid > high_cutoff:
            buckets["seqid_gt_08"].append(entry)
        else:
            buckets["seqid_mid_04_08"].append(entry)
    return buckets


def get_canonical_murcko_scaffold(mol_or_smiles: Union[str, Chem.Mol]) -> str:
    """Return canonical Bemis-Murcko scaffold SMILES (falls back to ``ACYCLIC::<smiles>`` if acyclic)."""
    mol = (
        Chem.MolFromSmiles(mol_or_smiles)
        if isinstance(mol_or_smiles, str)
        else mol_or_smiles
    )
    if mol is None:
        return ""
    mol = Chem.RemoveHs(mol)
    Chem.SanitizeMol(mol)
    scaf = MurckoScaffold.GetScaffoldForMol(mol)
    scaf_smi = (
        Chem.MolToSmiles(scaf, canonical=True)
        if scaf is not None and scaf.GetNumAtoms() > 0
        else ""
    )
    if not scaf_smi:
        return f"ACYCLIC::{Chem.MolToSmiles(mol, canonical=True)}"
    return scaf_smi


def get_morgan_fingerprint(mol: Chem.Mol, radius: int = 2, fp_size: int = 2048):
    """Compute RDKit Morgan bit-vector fingerprint."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
    return gen.GetFingerprint(mol)


def filter_training_corpus_zero_leakage(
    train_smiles: Sequence[str],
    reference_actives_by_system: Mapping[str, Sequence[str]],
    tanimoto_cutoff: float = 0.6,
    audit_log_path: Optional[Union[str, Path]] = None,
) -> DecontaminationResult:
    """Filter Stage 1 & Stage 2 training SMILES against benchmark active ligands."""
    ref_records: List[Tuple[str, str, str, Any]] = []
    ref_scaffolds: Dict[str, str] = {}
    ref_can_smiles: set[str] = set()
    per_system_counts: Dict[str, int] = {}

    for sys_name, smi_list in reference_actives_by_system.items():
        valid_cnt = 0
        for smi in smi_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            mol = Chem.RemoveHs(mol)
            Chem.SanitizeMol(mol)
            can = Chem.MolToSmiles(mol, canonical=True)
            scaf = get_canonical_murcko_scaffold(mol)
            fp = get_morgan_fingerprint(mol)
            ref_records.append((sys_name, can, scaf, fp))
            ref_can_smiles.add(can)
            if scaf not in ref_scaffolds:
                ref_scaffolds[scaf] = f"{sys_name}:{can}"
            valid_cnt += 1
        per_system_counts[sys_name] = valid_cnt

    ref_fps = [r[3] for r in ref_records]

    clean_smiles: List[str] = []
    removed_records: List[Dict[str, Any]] = []
    removed_exact = 0
    removed_scaffold = 0
    removed_tanimoto = 0
    invalid_smiles_count = 0
    post_filter_max_sim = 0.0

    for raw_smi in train_smiles:
        mol = Chem.MolFromSmiles(raw_smi)
        if mol is None:
            invalid_smiles_count += 1
            continue
        try:
            mol = Chem.RemoveHs(mol)
            Chem.SanitizeMol(mol)
        except Exception:
            invalid_smiles_count += 1
            continue
        can = Chem.MolToSmiles(mol, canonical=True)
        scaf = get_canonical_murcko_scaffold(mol)
        fp = get_morgan_fingerprint(mol)

        sims = DataStructs.BulkTanimotoSimilarity(fp, ref_fps) if ref_fps else []
        max_sim = float(max(sims)) if sims else 0.0
        best_idx = int(np.argmax(sims)) if sims else -1
        matched_ref = (
            f"{ref_records[best_idx][0]}:{ref_records[best_idx][1]}" if best_idx >= 0 else ""
        )

        if can in ref_can_smiles:
            removed_exact += 1
            removed_records.append(
                {
                    "smiles": can,
                    "reason": "exact_match",
                    "max_tanimoto": round(max_sim, 4),
                    "matched_ref": matched_ref,
                }
            )
            continue

        if scaf in ref_scaffolds:
            removed_scaffold += 1
            removed_records.append(
                {
                    "smiles": can,
                    "reason": "murcko_scaffold_match",
                    "scaffold": scaf,
                    "max_tanimoto": round(max_sim, 4),
                    "matched_ref": ref_scaffolds[scaf],
                }
            )
            continue

        if max_sim >= tanimoto_cutoff:
            removed_tanimoto += 1
            removed_records.append(
                {
                    "smiles": can,
                    "reason": f"tanimoto_ge_{tanimoto_cutoff}",
                    "max_tanimoto": round(max_sim, 4),
                    "matched_ref": matched_ref,
                }
            )
            continue

        clean_smiles.append(can)
        if max_sim > post_filter_max_sim:
            post_filter_max_sim = max_sim

    clean_scaffolds = {get_canonical_murcko_scaffold(s) for s in clean_smiles}
    scaffold_overlap = len(clean_scaffolds.intersection(ref_scaffolds.keys()))
    audit_passed = (scaffold_overlap == 0) and (post_filter_max_sim < tanimoto_cutoff)

    audit_report: Dict[str, Any] = {
        "policy": "Zero Data Leakage Policy (Murcko Scaffold + Morgan Tanimoto < 0.6)",
        "tanimoto_cutoff": tanimoto_cutoff,
        "total_reference_actives": len(ref_records),
        "per_benchmark_reference_counts": per_system_counts,
        "initial_train_count": len(train_smiles),
        "retained_train_count": len(clean_smiles),
        "invalid_smiles_count": invalid_smiles_count,
        "removed_total_count": len(removed_records),
        "removed_by_exact_match": removed_exact,
        "removed_by_murcko_scaffold": removed_scaffold,
        "removed_by_tanimoto_cutoff": removed_tanimoto,
        "post_filter_scaffold_overlap_count": scaffold_overlap,
        "post_filter_max_tanimoto": round(post_filter_max_sim, 4),
        "audit_passed": audit_passed,
    }

    if audit_log_path is not None:
        out_path = Path(audit_log_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(audit_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return DecontaminationResult(
        clean_smiles=clean_smiles,
        removed_records=removed_records,
        audit_report=audit_report,
    )
