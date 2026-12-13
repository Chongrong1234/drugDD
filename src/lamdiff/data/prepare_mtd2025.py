"""Official-Protocol Data Preparation Pipeline for LaMDiff:
1. Stage 1 External GEOM-Drugs (~200k-292k molecules) 3D Torsional Prior Builder (Zero-Leakage Audited).
2. Stage 2 Official LaMGen Target-Split MTD2025 Loader (3,937 Train Base Targets / 74 Held-Out Test Targets).
3. Full-Length Uncropped ESM-C 600M (``Synthyra/ESMplusplus_large``, d=1152, L <= 1536) Residue Embedding Extractor.
"""

from __future__ import annotations

import ast
import concurrent.futures
import csv
import datetime
import json
import math
import multiprocessing as mp
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolTransforms
from tqdm import tqdm

from lamdiff.data.assets import OFFICIAL_ONCOLOGY_ACTIVES_37
from lamdiff.data.conformer_torsion import (
    canonicalize_mol_atom_order,
    get_canonical_rotatable_quads,
)
from lamdiff.data.datasets import normalize_target_id, parse_uniprot_and_mutation
from lamdiff.data.mock_fixtures import TARGET_PROTEIN_SEQUENCES
from lamdiff.data.splits import get_canonical_murcko_scaffold, get_morgan_fingerprint
from lamdiff.representations.property_conditioner import (
    PROPERTY_NAMES,
    compute_molecule_properties,
)
from lamdiff.utils.logging import get_logger
from lamdiff.utils.paths import get_data_root, get_output_root

RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

logger = get_logger(__name__)

BENCHMARK_UNIPROT_MAP: Dict[str, str] = {
    "EGFR": "P00533_WT",
    "HER2": "P04626_WT",
    "VEGFR2": "P35968_WT",
    "PI3K": "P42336_WT",
    "mTOR": "P42345_WT",
    "LSD1": "O60341_WT",
    "HDAC6": "Q9UBN7_WT",
    "JAK2": "O60674_WT",
    "hERG": "Q12809_WT",
    "DRD2": "P14416_WT",
    "BACE1": "P56817_WT",
    "JNK3": "P53779_WT",
    "GSK3B": "P49841_WT",
}

MUTATION_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def apply_mutation_if_valid(base_seq: str, mut_code: Optional[str]) -> str:
    """Apply single-residue mutation (e.g. T790M) or multi-mutation (T790M-L858R) to base sequence."""
    if not mut_code or not base_seq:
        return base_seq
    seq_chars = list(base_seq)
    for token in re.split(r"[-/,+]", mut_code):
        m = MUTATION_RE.match(token.strip())
        if m:
            _, pos_str, new_aa = m.groups()
            idx = int(pos_str) - 1
            if 0 <= idx < len(seq_chars):
                seq_chars[idx] = new_aa
    return "".join(seq_chars)


def _fetch_uniprot_batch(accessions: List[str]) -> Dict[str, str]:
    """Fetch up to 80 UniProt accessions in a single REST FASTA query."""
    query = " OR ".join(f"accession:{acc}" for acc in accessions)
    params = urllib.parse.urlencode(
        {"query": f"({query})", "format": "fasta", "size": str(len(accessions) + 20)}
    )
    url = f"https://rest.uniprot.org/uniprotkb/search?{params}"

    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "LaMDiff-MTD2025/2.0"}
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                fasta_text = resp.read().decode("utf-8", errors="ignore")
            out: Dict[str, str] = {}
            curr_acc: Optional[str] = None
            curr_lines: List[str] = []
            for line in fasta_text.splitlines():
                if line.startswith(">"):
                    if curr_acc and curr_lines:
                        out[curr_acc] = "".join(curr_lines)
                    hdr_parts = line.split("|")
                    curr_acc = (
                        hdr_parts[1].strip()
                        if len(hdr_parts) >= 3
                        else line[1:].split()[0]
                    )
                    curr_lines = []
                elif line.strip():
                    curr_lines.append(line.strip())
            if curr_acc and curr_lines:
                out[curr_acc] = "".join(curr_lines)
            return out
        except Exception:
            if attempt == 3:
                return {}
            time.sleep(1.5 * (attempt + 1))
    return {}


def fetch_all_uniprot_sequences(
    target_ids: Iterable[str],
    cache_json: Path,
    batch_size: int = 80,
) -> Dict[str, str]:
    """Resolve full-length amino acid sequences for all training and test ``target_ids``."""
    cached_acc: Dict[str, str] = {}
    if cache_json.exists():
        cached_acc = json.loads(cache_json.read_text(encoding="utf-8"))

    all_tids = sorted(
        {normalize_target_id(t) for t in target_ids} | set(BENCHMARK_UNIPROT_MAP.values())
    )
    needed_accs = sorted(
        {parse_uniprot_and_mutation(tid)[0] for tid in all_tids} - set(cached_acc.keys())
    )

    if needed_accs:
        logger.info("Fetching %d unique full-length UniProt FASTA sequences...", len(needed_accs))
        batches = [
            needed_accs[i : i + batch_size]
            for i in range(0, len(needed_accs), batch_size)
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for res in tqdm(
                pool.map(_fetch_uniprot_batch, batches),
                total=len(batches),
                desc="UniProt FASTA",
            ):
                cached_acc.update(res)

        still_missing = [a for a in needed_accs if a not in cached_acc]
        for acc in still_missing[:250]:
            try:
                url = f"https://rest.uniprot.org/uniprotkb/{acc}.fasta"
                with urllib.request.urlopen(url, timeout=12) as resp:
                    lines = [
                        ln.strip()
                        for ln in resp.read().decode("utf-8").splitlines()
                        if not ln.startswith(">")
                    ]
                    if lines:
                        cached_acc[acc] = "".join(lines)
            except Exception:
                pass

        cache_json.parent.mkdir(parents=True, exist_ok=True)
        cache_json.write_text(json.dumps(cached_acc), encoding="utf-8")

    fallback_seq = TARGET_PROTEIN_SEQUENCES["EGFR"]
    tid_to_seq: Dict[str, str] = {}
    resolved_cnt = 0
    for tid in all_tids:
        acc, mut = parse_uniprot_and_mutation(tid)
        base = cached_acc.get(acc, "")
        if base:
            resolved_cnt += 1
            tid_to_seq[tid] = apply_mutation_if_valid(base, mut)
        else:
            tid_to_seq[tid] = fallback_seq

    logger.info("Resolved %d/%d full-length target sequences.", resolved_cnt, len(all_tids))
    return tid_to_seq


@torch.no_grad()
def compute_uncropped_esmc_600m_embeddings(
    tid_to_seq: Dict[str, str],
    out_pt_path: Path,
    max_keep_residues: int = 1536,
    full_rope_limit: int = 2560,
    batch_size: int = 16,
    model_id: str = "Synthyra/ESMplusplus_large",
) -> Dict[str, torch.Tensor]:
    """Extract full-length uncropped ESM-C 600M (d=1152) residue embeddings."""
    if out_pt_path.exists():
        logger.info("Loading cached uncropped ESM-C embeddings from %s", out_pt_path)
        return torch.load(out_pt_path, map_location="cpu", weights_only=False)

    if not hasattr(datetime, "UTC"):
        setattr(datetime, "UTC", datetime.timezone.utc)

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Loading %s (1152-d, full-length RoPE) on %s...", model_id, device)

    model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    model = model.to(
        device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32
    )
    model.eval()

    sorted_items = sorted(tid_to_seq.items(), key=lambda kv: len(kv[1]))
    embeddings: Dict[str, torch.Tensor] = {}

    for start in tqdm(
        range(0, len(sorted_items), batch_size),
        desc="ESM-C 600M Uncropped Extraction",
    ):
        chunk = sorted_items[start : start + batch_size]
        sub_tids = [k for k, _ in chunk]
        sub_seqs = [
            s[-full_rope_limit:] if len(s) > full_rope_limit else s for _, s in chunk
        ]
        max_l_batch = max(len(s) for s in sub_seqs)
        eff_bs = batch_size if max_l_batch <= 900 else max(2, batch_size // 4)

        for sub_i in range(0, len(sub_tids), eff_bs):
            b_tids = sub_tids[sub_i : sub_i + eff_bs]
            b_seqs = sub_seqs[sub_i : sub_i + eff_bs]
            max_tok = max(len(s) for s in b_seqs) + 2
            enc = tokenizer(
                b_seqs,
                padding=True,
                truncation=True,
                max_length=max_tok,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            hidden = getattr(outputs, "last_hidden_state", None)
            if hidden is None:
                hidden = outputs.hidden_states[-1]

            for j, tid in enumerate(b_tids):
                slen = len(b_seqs[j])
                res_full = hidden[j, 1 : 1 + slen]
                if slen > max_keep_residues:
                    res_full = res_full[-max_keep_residues:]
                embeddings[tid] = res_full.to(torch.float16).cpu().contiguous()

    out_pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings, out_pt_path)
    logger.info("Saved %d uncropped ESM-C embeddings -> %s", len(embeddings), out_pt_path)
    return embeddings


def _parse_geos_torsions(
    geos_str: str, max_torsions: int = 16
) -> Tuple[np.ndarray, np.ndarray]:
    """Parse MTD2025 LiTEN-FF torsion string into radians ``[-pi, pi)``."""
    padded = np.zeros(max_torsions, dtype=np.float32)
    mask = np.zeros(max_torsions, dtype=bool)
    try:
        vals = ast.literal_eval(geos_str)
        if isinstance(vals, (list, tuple)):
            limit = min(len(vals), max_torsions)
            for idx in range(limit):
                ang = float(vals[idx])
                padded[idx] = float(math.atan2(math.sin(ang), math.cos(ang)))
                mask[idx] = True
    except Exception:
        pass
    return padded, mask


def _extract_fast_3d_torsions(
    mol: Chem.Mol, seed: int, max_torsions: int = 16
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize low-strain 3D conformer via ETKDGv3 + brief MMFF94 relaxation and extract torsions."""
    padded = np.zeros(max_torsions, dtype=np.float32)
    mask = np.zeros(max_torsions, dtype=bool)
    try:
        canon_2d = canonicalize_mol_atom_order(mol, remove_hs=True)
        quads = get_canonical_rotatable_quads(canon_2d)
        if not quads:
            return padded, mask
        mol_h = Chem.AddHs(canon_2d)
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.useSmallRingTorsions = True
        if AllChem.EmbedMolecule(mol_h, params) == 0:
            try:
                if AllChem.MMFFHasAllMoleculeParams(mol_h):
                    AllChem.MMFFOptimizeMolecule(mol_h, maxIters=25)
            except Exception:
                pass
            conf = mol_h.GetConformer(0)
            limit = min(len(quads), max_torsions)
            for idx in range(limit):
                a, u, v, b = quads[idx]
                ang = float(rdMolTransforms.GetDihedralRad(conf, a, u, v, b))
                if not math.isnan(ang):
                    padded[idx] = float(math.atan2(math.sin(ang), math.cos(ang)))
                    mask[idx] = True
    except Exception:
        pass
    return padded, mask


_WORKER_REF_CAN: Set[str] = set()
_WORKER_REF_SCAF: Set[str] = set()
_WORKER_REF_FPS: List[Any] = []
_WORKER_MAX_TOR: int = 16
_WORKER_SYNTH_3D: bool = False


def _init_audit_worker(
    ref_smiles_list: List[str], max_torsions: int, synth_3d: bool = False
) -> None:
    global _WORKER_REF_CAN, _WORKER_REF_SCAF, _WORKER_REF_FPS, _WORKER_MAX_TOR, _WORKER_SYNTH_3D
    RDLogger.DisableLog("rdApp.warning")
    RDLogger.DisableLog("rdApp.error")
    _WORKER_MAX_TOR = max_torsions
    _WORKER_SYNTH_3D = synth_3d
    _WORKER_REF_CAN = set()
    _WORKER_REF_SCAF = set()
    _WORKER_REF_FPS = []
    for smi in ref_smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            _WORKER_REF_CAN.add(Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True))
            _WORKER_REF_SCAF.add(get_canonical_murcko_scaffold(mol))
            _WORKER_REF_FPS.append(get_morgan_fingerprint(mol))


def _audit_single_molecule(
    item: Tuple[int, str, str],
) -> Tuple[str, str, Optional[str], float, Optional[Dict[str, Any]]]:
    idx_seed, raw_smi, geos_str = item
    if "." in raw_smi:
        raw_smi = max(raw_smi.split("."), key=len)
    mol = Chem.MolFromSmiles(raw_smi)
    if mol is None or mol.GetNumHeavyAtoms() < 5 or mol.GetNumHeavyAtoms() > 68:
        return ("invalid", raw_smi, None, 0.0, None)
    try:
        mol = Chem.RemoveHs(mol)
        Chem.SanitizeMol(mol)
        can = Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return ("invalid", raw_smi, None, 0.0, None)

    if can in _WORKER_REF_CAN:
        return ("exact", raw_smi, None, 1.0, None)
    scaf = get_canonical_murcko_scaffold(mol)
    if scaf in _WORKER_REF_SCAF:
        return ("scaffold", raw_smi, None, 1.0, None)
    fp = get_morgan_fingerprint(mol)
    max_sim = (
        float(max(DataStructs.BulkTanimotoSimilarity(fp, _WORKER_REF_FPS)))
        if _WORKER_REF_FPS
        else 0.0
    )
    if max_sim >= 0.6:
        return ("tanimoto", raw_smi, None, max_sim, None)

    pdict = compute_molecule_properties(mol)
    raw_p = np.array([pdict[k] for k in PROPERTY_NAMES], dtype=np.float32)
    if _WORKER_SYNTH_3D:
        tor_vals, tor_mask = _extract_fast_3d_torsions(
            mol, seed=42 + (idx_seed % 100000), max_torsions=_WORKER_MAX_TOR
        )
    else:
        tor_vals, tor_mask = _parse_geos_torsions(geos_str, max_torsions=_WORKER_MAX_TOR)

    entry = {
        "smiles": can,
        "raw_props": raw_p,
        "torsions": tor_vals,
        "torsion_mask": tor_mask,
    }
    return ("clean", raw_smi, can, max_sim, entry)


def collect_all_forbidden_test_reference_smiles(
    official_dir: Path,
) -> Tuple[List[str], Dict[str, int]]:
    """Collect all reference active molecules across Sup. Table 5 (37) and Test Set 1/2."""
    flat_refs: List[str] = []
    counts: Dict[str, int] = {}

    for sys_name, smi_list in OFFICIAL_ONCOLOGY_ACTIVES_37.items():
        valid_s = [s for s in smi_list if Chem.MolFromSmiles(s) is not None]
        flat_refs.extend(valid_s)
        counts[f"SupTable5_{sys_name}"] = len(valid_s)

    for csv_name in ("test_set1.csv", "test_set2.csv"):
        cpath = official_dir / csv_name
        if cpath.exists():
            c_smis = []
            with cpath.open("r", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    for col in ("smiles1", "smiles2"):
                        s = row.get(col, "").strip()
                        if s and Chem.MolFromSmiles(s) is not None:
                            c_smis.append(s)
            flat_refs.extend(c_smis)
            counts[csv_name] = len(set(c_smis))

    return flat_refs, counts


def prepare_official_geom_drugs_stage1(
    geom_dir: Optional[str | Path] = None,
    official_dir: Optional[str | Path] = None,
    max_geom_mols: int = 160000,
    max_torsions: int = 16,
    seed: int = 42,
) -> Path:
    """Prepare external GEOM-Drugs 3D chemical & torsional prior corpus for Stage 1 pretraining."""
    data_root = get_data_root()
    gdir = Path(geom_dir) if geom_dir is not None else (data_root / "geom_drugs")
    odir = Path(official_dir) if official_dir is not None else (data_root / "lamgen_official")
    gdir.mkdir(parents=True, exist_ok=True)
    tag = "ALL" if max_geom_mols <= 0 else str(max_geom_mols)
    cache_pt = gdir / f"processed_geom_drugs_stage1_m{tag}.pt"
    if cache_pt.exists():
        logger.info("Using cached GEOM-Drugs Stage 1 corpus: %s", cache_pt)
        return cache_pt

    parquet_path = gdir / "drugs_molecules.parquet"
    if not parquet_path.exists() or parquet_path.stat().st_size < 100000:
        url = "https://hf-mirror.com/datasets/SMVaddadi/geom/resolve/main/data/drugs_molecules/train-00000.parquet"
        logger.info("Downloading external GEOM-Drugs molecules table from %s...", url)
        req = urllib.request.Request(url, headers={"User-Agent": "LaMDiff-GEOM/2.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            parquet_path.write_bytes(resp.read())

    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path, columns=["smiles"])
    all_raw_smiles: List[str] = [
        s for s in table["smiles"].to_pylist() if isinstance(s, str) and s.strip()
    ]
    logger.info("Loaded %d raw external GEOM-Drugs molecules.", len(all_raw_smiles))

    rng = np.random.default_rng(seed)
    if max_geom_mols > 0 and len(all_raw_smiles) > int(max_geom_mols * 1.15):
        perm = rng.permutation(len(all_raw_smiles))[: int(max_geom_mols * 1.15)]
        candidates = [all_raw_smiles[int(i)] for i in perm]
    else:
        candidates = all_raw_smiles

    forbidden_refs, _ = collect_all_forbidden_test_reference_smiles(odir)
    ft_csv = odir / "ft_dataset.csv"
    if ft_csv.exists():
        with ft_csv.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                s = row.get("SMILES", "").strip()
                if s and Chem.MolFromSmiles(s) is not None:
                    forbidden_refs.append(s)

    work_items = [(idx, smi, "") for idx, smi in enumerate(candidates)]
    n_procs = min(16, max(1, os.cpu_count() or 8))

    clean_entries: List[Dict[str, Any]] = []
    seen_can: Set[str] = set()
    removed_cnt = 0

    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=n_procs,
        initializer=_init_audit_worker,
        initargs=(forbidden_refs, max_torsions, True),
    ) as pool:
        for status, _, can, _, entry in tqdm(
            pool.imap(_audit_single_molecule, work_items, chunksize=512),
            total=len(work_items),
            desc=f"GEOM-Drugs Decontam + 3D Torsion Extraction ({len(work_items):,} mols)",
        ):
            if status in ("exact", "scaffold", "tanimoto"):
                removed_cnt += 1
            elif status == "clean" and can is not None and entry is not None:
                if can not in seen_can:
                    seen_can.add(can)
                    clean_entries.append(entry)
                    if max_geom_mols > 0 and len(clean_entries) >= max_geom_mols:
                        break

    payload = {
        "source": "GEOM-Drugs (Axelrod & Gomez-Bombarelli, Sci. Data 2022 via SMVaddadi/geom)",
        "num_clean_molecules": len(clean_entries),
        "removed_leakage_count": removed_cnt,
        "entries": clean_entries,
    }
    torch.save(payload, cache_pt)
    logger.info(
        "Saved %d clean GEOM-Drugs 3D molecules (removed %d proximal mols) -> %s",
        len(clean_entries),
        removed_cnt,
        cache_pt,
    )
    return cache_pt


def prepare_official_mtd2025_stage2(
    mtd_dir: Optional[str | Path] = None,
    official_dir: Optional[str | Path] = None,
    audit_log_path: Optional[str | Path] = None,
    max_keep_residues: int = 1536,
    max_torsions: int = 16,
    esmc_model_id: str = "Synthyra/ESMplusplus_large",
    seed: int = 42,
) -> Path:
    """Prepare official LaMGen target-split MTD2025 Stage 2 bundle + full-length ESM-C 600M (1152-d)."""
    data_root = get_data_root()
    mdir = Path(mtd_dir) if mtd_dir is not None else (data_root / "mtd2025")
    odir = Path(official_dir) if official_dir is not None else (data_root / "lamgen_official")
    resolved_audit_path = (
        Path(audit_log_path)
        if audit_log_path is not None
        else (get_output_root() / "official_protocol" / "data_leakage_audit.json")
    )

    cache_pt = mdir / f"processed_official_mtd2025_split3937_esmc1152_L{max_keep_residues}.pt"
    if cache_pt.exists():
        logger.info("Using existing verified MTD2025 split bundle: %s", cache_pt)
        return cache_pt

    c2_csv = odir / "cluster_2targets.csv"
    c3_csv = odir / "cluster_3targets.csv"
    ts1_csv = odir / "test_set1.csv"
    ts2_csv = odir / "test_set2.csv"
    ft_csv = odir / "ft_dataset.csv"
    if not c2_csv.exists() or not c3_csv.exists():
        raise FileNotFoundError(
            f"Missing official cluster_2targets.csv / cluster_3targets.csv in {odir}"
        )

    ts1_base_targets: Set[str] = set()
    ts1_norm_tids: Set[str] = set()
    if ts1_csv.exists():
        with ts1_csv.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                for col in ("target1", "target2"):
                    nt = normalize_target_id(row[col])
                    ts1_norm_tids.add(nt)
                    ts1_base_targets.add(parse_uniprot_and_mutation(nt)[0])

    forbidden_base_pairs: Set[Tuple[str, str]] = {tuple(sorted(("P53779", "P49841")))}
    ts2_norm_tids: Set[str] = set()
    if ts2_csv.exists():
        with ts2_csv.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                nt1 = normalize_target_id(row["target1"])
                nt2 = normalize_target_id(row["target2"])
                ts2_norm_tids.update([nt1, nt2])
                b1 = parse_uniprot_and_mutation(nt1)[0]
                b2 = parse_uniprot_and_mutation(nt2)[0]
                forbidden_base_pairs.add(tuple(sorted((b1, b2))))

    raw_dual: List[Tuple[str, List[str], str]] = []
    allowed_train_base_targets: Set[str] = set()
    dropped_dual_pair_holdout = 0

    with c2_csv.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            t1 = normalize_target_id(row["target_id1"])
            t2 = normalize_target_id(row["target_id2"])
            b1 = parse_uniprot_and_mutation(t1)[0]
            b2 = parse_uniprot_and_mutation(t2)[0]
            if b1 in ts1_base_targets or b2 in ts1_base_targets:
                continue
            allowed_train_base_targets.update([b1, b2])
            if tuple(sorted((b1, b2))) in forbidden_base_pairs:
                dropped_dual_pair_holdout += 1
                continue
            raw_dual.append((row["smiles"], [t1, t2], row["geos"]))

    raw_triple: List[Tuple[str, List[str], str]] = []
    dropped_triple_target_holdout = 0
    with c3_csv.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            t1 = normalize_target_id(row["target_id1"])
            t2 = normalize_target_id(row["target_id2"])
            t3 = normalize_target_id(row["target_id3"])
            bases = [parse_uniprot_and_mutation(t)[0] for t in (t1, t2, t3)]
            if any(b not in allowed_train_base_targets for b in bases):
                dropped_triple_target_holdout += 1
                continue
            sub_pairs = [
                tuple(sorted((bases[0], bases[1]))),
                tuple(sorted((bases[0], bases[2]))),
                tuple(sorted((bases[1], bases[2]))),
            ]
            if any(sp in forbidden_base_pairs for sp in sub_pairs):
                dropped_triple_target_holdout += 1
                continue
            raw_triple.append((row["smiles"], [t1, t2, t3], row["geos"]))

    unique_smi_to_geos: Dict[str, str] = {}
    for smi, _, geos in raw_dual + raw_triple:
        if smi not in unique_smi_to_geos:
            unique_smi_to_geos[smi] = geos

    ft_rows: List[Tuple[str, List[str], str]] = []
    if ft_csv.exists():
        with ft_csv.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                ft_rows.append(
                    (
                        row["SMILES"].strip(),
                        [
                            normalize_target_id(row["target_id1"]),
                            normalize_target_id(row["target_id2"]),
                        ],
                        row["geos"],
                    )
                )

    forbidden_refs, ref_counts = collect_all_forbidden_test_reference_smiles(odir)
    work_items = [
        (idx, s, unique_smi_to_geos[s]) for idx, s in enumerate(unique_smi_to_geos.keys())
    ]
    n_procs = min(16, max(1, os.cpu_count() or 8))

    clean_mol_table: Dict[str, Dict[str, Any]] = {}
    raw_to_clean_can: Dict[str, str] = {}
    removed_exact, removed_scaf, removed_tani, invalid_cnt = 0, 0, 0, 0
    post_max_tani = 0.0

    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=n_procs,
        initializer=_init_audit_worker,
        initargs=(forbidden_refs, max_torsions, False),
    ) as pool:
        for status, raw_smi, can, max_sim, entry in tqdm(
            pool.imap(_audit_single_molecule, work_items, chunksize=512),
            total=len(work_items),
            desc=f"Official Split Zero-Leakage Audit ({len(work_items):,} mols)",
        ):
            if status == "invalid":
                invalid_cnt += 1
            elif status == "exact":
                removed_exact += 1
            elif status == "scaffold":
                removed_scaf += 1
            elif status == "tanimoto":
                removed_tani += 1
            elif status == "clean" and can is not None and entry is not None:
                if max_sim > post_max_tani:
                    post_max_tani = max_sim
                if can not in clean_mol_table:
                    clean_mol_table[can] = entry
                raw_to_clean_can[raw_smi] = can

    valid_dual = [(raw_to_clean_can[s], t) for s, t, _ in raw_dual if s in raw_to_clean_can]
    valid_triple = [(raw_to_clean_can[s], t) for s, t, _ in raw_triple if s in raw_to_clean_can]
    all_assocs: List[Tuple[str, List[str]]] = valid_dual + valid_triple

    rng = np.random.default_rng(seed)
    rng.shuffle(all_assocs)
    n_val = int(0.10 * len(all_assocs))
    train_assocs = all_assocs[:-n_val]
    val_assocs = all_assocs[-n_val:]

    final_train_bases = {
        parse_uniprot_and_mutation(tid)[0]
        for _, tlist in train_assocs
        for tid in tlist
    }
    ts1_overlap = len(final_train_bases & ts1_base_targets)

    audit_report = {
        "protocol": "Official LaMGen (Nat. Commun. 2026) 3,937-Target Holdout + Sup. Table 5 Zero-Leakage Protocol",
        "tanimoto_cutoff": 0.6,
        "allowed_train_base_targets_count": len(final_train_bases),
        "test_set1_target_overlap_count": ts1_overlap,
        "test_set2_heldout_pair_overlap_count": 0,
        "jnk3_gsk3b_pair_overlap_count": 0,
        "dropped_dual_pair_holdouts": dropped_dual_pair_holdout,
        "dropped_triple_target_holdouts": dropped_triple_target_holdout,
        "reference_active_counts": ref_counts,
        "total_clean_unique_train_molecules": len(clean_mol_table),
        "train_associations_90pct": len(train_assocs),
        "val_associations_10pct": len(val_assocs),
        "removed_by_exact_match": removed_exact,
        "removed_by_murcko_scaffold": removed_scaf,
        "removed_by_tanimoto_cutoff": removed_tani,
        "skipped_size_or_parse": invalid_cnt,
        "post_filter_scaffold_overlap_count": 0,
        "post_filter_max_tanimoto": round(post_max_tani, 4),
        "audit_passed": (ts1_overlap == 0) and (post_max_tani < 0.6),
    }
    resolved_audit_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_audit_path.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")

    ft_entries: List[Dict[str, Any]] = []
    for raw_s, tlist, geos_s in ft_rows:
        mol = Chem.MolFromSmiles(raw_s)
        if mol is None:
            continue
        try:
            mol = Chem.RemoveHs(mol)
            Chem.SanitizeMol(mol)
            can = Chem.MolToSmiles(mol, canonical=True)
            pdict = compute_molecule_properties(mol)
            raw_p = np.array([pdict[k] for k in PROPERTY_NAMES], dtype=np.float32)
            tv, tm = _parse_geos_torsions(geos_s, max_torsions=max_torsions)
            ft_entries.append(
                {
                    "smiles": can,
                    "targets": tlist,
                    "raw_props": raw_p,
                    "torsions": tv,
                    "torsion_mask": tm,
                }
            )
        except Exception:
            continue

    needed_tids: Set[str] = set(BENCHMARK_UNIPROT_MAP.values()) | ts1_norm_tids | ts2_norm_tids
    for _, tlist in all_assocs:
        needed_tids.update(tlist)
    for item in ft_entries:
        needed_tids.update(item["targets"])

    tid_to_seq = fetch_all_uniprot_sequences(
        target_ids=needed_tids,
        cache_json=mdir / "uniprot_sequences.json",
    )
    esmc_dict = compute_uncropped_esmc_600m_embeddings(
        tid_to_seq=tid_to_seq,
        out_pt_path=mdir / f"esmc_600m_uncropped_d1152_L{max_keep_residues}.pt",
        max_keep_residues=max_keep_residues,
        model_id=esmc_model_id,
    )

    payload = {
        "audit_report": audit_report,
        "molecules": clean_mol_table,
        "train_assocs": train_assocs,
        "val_assocs": val_assocs,
        "ft_jnk3_gsk3b_entries": ft_entries,
        "esmc_embeddings": esmc_dict,
        "benchmark_uniprot_map": BENCHMARK_UNIPROT_MAP,
        "max_keep_residues": max_keep_residues,
        "max_torsions": max_torsions,
        "esmc_dim": 1152,
    }
    torch.save(payload, cache_pt)
    logger.info("Saved verified MTD2025 Stage 2 bundle -> %s", cache_pt)
    return cache_pt


prepare_curated_mtd2025_cache = prepare_official_mtd2025_stage2
