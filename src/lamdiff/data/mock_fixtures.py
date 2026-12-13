"""MTD2025 v2 & GEOM-Drugs verification with deterministic biochemical mock fixture fallback.

Provides:
1. Verification of local ``<DATA_ROOT>`` HDF5 / SDF MTD2025 and GEOM-Drugs datasets.
2. 37 curated gold-standard multi-target oncology inhibitors across EGFR/HER2, PI3K/mTOR,
   LSD1/HDAC6, and EGFR/HER2/VEGFR2 for zero-leakage decontamination auditing.
3. End-to-end synthetic biochemical fixture (residue-level ESM-C tensors ``[B, K, L, d_esmc]``,
   real sanitized RDKit 3D drug-like conformers, multi-target torsion plasticity, and
   druggability vectors ``C = [QED, SA, MW, TPSA, LogP]``) when raw Zenodo archives are absent.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from lamdiff.data.assets import OFFICIAL_ONCOLOGY_ACTIVES_37
from lamdiff.data.conformer_torsion import decompose_conformer, embed_3d_template
from lamdiff.data.datasets import MultiTargetMolecularDataset, MultiTargetSample
from lamdiff.data.splits import filter_training_corpus_zero_leakage
from lamdiff.representations.property_conditioner import (
    PROPERTY_NAMES,
    compute_molecule_properties,
    normalize_properties,
)
from lamdiff.representations.tokenizer_valence import TopologyTokenizer

GOLD_STANDARD_ONCOLOGY_ACTIVES: Dict[str, List[str]] = {
    k: list(v) for k, v in OFFICIAL_ONCOLOGY_ACTIVES_37.items()
}

MOCK_DRUGLIKE_POOL_SMILES: Tuple[str, ...] = (
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "COc1ccc2cc(C(C)C(=O)O)ccc2c1",
    "CC(=O)Nc1ccc(O)cc1",
    "CCOC(=O)c1ccc(N)cc1",
    "CC(C)NCC(O)COc1cccc2ccccc12",
    "CN(C)CCOC(c1ccccc1)c1ccccc1",
    "O=C(O)c1ccccc1Nc1cccc(C(F)(F)F)c1",
    "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O",
    "Cc1ccc(S(=O)(=O)NC(=O)NN2CCCCCC2)cc1",
    "Clc1ccc(C(c2ccc(Cl)cc2)N2CCNCC2)cc1",
    "CCC(C)(C)C(=O)OC1CC(C)C=C2C=CC(C)C(CCC3CC(O)CC(=O)O3)C21",
    "COC(=O)C1=C(C)NC(C)=C(C(=O)OC)C1c1ccccc1[N+](=O)[O-]",
    "O=C1CN=C(c2ccccc2)c2cc(Cl)ccc2N1",
    "CC(CS)C(=O)N1CCCC1C(=O)O",
    "CCCC1=NN(C)C2=C1NC(=NC2=O)c1cc(S(=O)(=O)N2CCN(C)CC2)ccc1OCC",
    "COc1ccc(CCN(C)CCCC(C#N)(c2ccc(OC)c(OC)c2)C(C)C)cc1OC",
    "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CCC(O)CC(O)CC(=O)O",
    "OC(c1cc(C(F)(F)F)nc2c(C(F)(F)F)cccc12)C1CCCCN1",
    "CN1CCC(=C2c3ccccc3CCc3sccc32)CC1",
    "CCOC(=O)C(CCc1ccccc1)NC(C)C(=O)N1CCCC1C(=O)O",
    "CC1=NOC(C)=C1CS(=O)(=O)c1ccccc1",
    "O=C(NCC1CCCCC1)c1cccs1",
    "CC(=O)NCCc1c[nH]c2ccc(OC)cc12",
    "O=C(Nc1cccc(Cl)c1)N1CCOCC1",
    "CC1(C)OC2COC3(COS(N)(=O)=O)OC(C)(C)OC3C2O1",
    "CN(C)CCCN1c2ccccc2CCc2ccccc21",
    "COc1cc(C=O)ccc1O",
    "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",
    "O=C(O)CCC(=O)c1ccc(-c2ccccc2)cc1",
    "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1",
)

TARGET_PROTEIN_SEQUENCES: Dict[str, str] = {
    "EGFR_KD": "FKKIKVLGSGAFGTVYKGLWIPEGEKVKIPVAIKELREATSPKANKEILDEAYVMASVDNPHVCRLLGICLTSTVQLITQLMPFGCLLDYVREHKDNIGSQYLLNWCVQIAKGMNYLEDRRLVHRDLAARNVLVKTPQHVKITDFGLAKLL",
    "HER2": "FKKIKVLGSGAFGTVYKGIWIPDGENVKIPVAIKVLRENTSPKANKEILDEAYVMAGVGSPYVSRLLGICLTSTVQLVTQLMPYGCLLDHVRENRGRLGSQDLLNWCMQIAKGMSYLEDVRLVHRDLAARNVLVKSPNHVKITDFGLARLL",
    "VEGFR2": "WEFPRDRLKLGKPLGRGAFGQVIEADAFGIDKTATCRTVAVKMLKEGATHSEHRALMSELKILIHIGHHLNVVNLLGACTKPGGPLMVIVEFCKFGNLSTYLRSKRNEFVPYKTKGARFRQGKDYVGAIPVDLKRRLDSITSSQSSASSGF",
    "PI3K": "KIMGILNEWHGLSNTECSLIVQAGLFHMDGPIIKQVPVEKLNQRLEELKQERLDILMGLPNWLRKTFSEEQLKQLQRFYLLWKSYPLWLVHGLPDRLQEFLQRYKLRVLLRGDDRHLMNLLQRFGLDVHLLKLPYGCLLDFLRKHPGDLL",
    "mTOR": "KLLGILNEWQGLSDTDCSLLVQAGLFHMDGPVIKQVPVERLNQRLEELKQERLDVLMGLPNWLRKTFSEEQLRQLQRFYLLWKSYPLWLVHGLPDRLQEFLQRYKLRILLRGDDRHLMNLLQRFGLDVHLLKLPYGCLLDFLRKHPGDLL",
    "LSD1": "SWTRPIKAAILGAGMAGLAAARQLLSFGMDVTLLEARDRVGGRVATFRKGNYVLGAGSQNPIIVGAGQAAKLLLENGIRFVLGKVERIIPGGKTSYLTRDLVDDMIGLGLKVVQGPAVTLARQAVEKGLPLVVLTRKNDGSVTYIERDGQV",
    "HDAC6": "HPFDSTKWYFSGTHPMKPHRIRMAHSLIVHYGLYKKMIVFKPYQASQHDMCRFHSEDYIDFLQRVSPTNMQGFTKSLNAFNVGDDCPVFPGLFEFCSRYTGASLQGATQLNNKICDIAINWAGGLHHAKKFEASGFCYVNDIVIGILELLK",
    "JAK2": "HLKFLQQLGKGNFGSVEMCRYDPLQDNTGEVVAVKKLQHSTEEHLRDFEREIEILKSLQHDNIVKYKGVCYSAGRRNLKLIMEYLPYGSLRDYLQKHKERIDHIKLLQYTSQICKGMEYLGTKRYIHRDLATRNILVENENRVKIGDFGLTK",
    "hERG": "MVLWLIFLLGLVGAAVYVLLRFRKLLKPRVLRQAAQAAWLLGSLVFLLLVLGIVFAVLLGWRVLLGAAYFAAVWLLVLGLLAVVVLLRPRKAAQLLAAVGLLVFVLLGAAWLLGSLVFLLLVLGIVFAVLLGWRVLLGAAYFAAVWLLVL",
    "DRD2": "MDPLNLSWYDDDLERQNWSRPFNGSDGKADRPHYNYYATLLTLLIAVIVFGNVLVCMAVSREKALQTTTNYLIVSLAVADLLVATLVMPWVVYLEVVGEWKFSRIHCDIFVTLDVMMCTASILNLCAISIDRYTAVAMPMLYNTRYSSKRR",
    "BACE1": "EMVDNLRGKSGQGYYVEMTVGSPPQTLNILVDTGSSNFAVGAAPHPFLHRYYQRQLSSTYRDLRKGVYVPYTQGKWEGELGTDLVSIPHGPNVTVRANIAAITESDKFFINGSNWEGILGLAYAEIARPDDSLEPFFDSLVKQTHVPNLFSL",
    "JNK3": "MSLHFLYYCSEPTLDVKIAFCQGFDKQVDVSYIAKHYNMSKSKVDNQFYSVEVGDSTFTVLKRYQNLKPIGSGAQGIVCAAYDAVLDRNVAIKKLSRPFQNQTHAKRAYRELVLMKCVNHKNIISLLNVFTPQKTLEEFQDVYLVMELMDAN",
    "GSK3B": "MSGRPRTTSFAESCKPVQQPSAFGSMKVSRDKDGSKVTTVVATPGQGPDRPQEVSYTDTKVIGNGSFGVVYQAKLCDSGELVAIKKVLQDKRFKNRELQIMRKLDHCNIVRLRYFFYSSGEKKDEVYLNLVLDYVPETVYRVARHYSRAKQTL",
}
TARGET_PROTEIN_SEQUENCES["EGFR"] = TARGET_PROTEIN_SEQUENCES["EGFR_KD"]


def synthesize_esmc_embedding(
    sequence: str, esmc_dim: int = 960, max_len: int = 96
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically generate residue-level mock ESM-C embeddings ``[max_len, esmc_dim]``."""
    seq = sequence[:max_len]
    emb = np.zeros((max_len, esmc_dim), dtype=np.float32)
    mask = np.zeros(max_len, dtype=bool)

    for pos, aa in enumerate(seq):
        motif = seq[max(0, pos - 1) : min(len(seq), pos + 2)]
        digest = hashlib.sha256(f"ESMC::{aa}::{motif}".encode("utf-8")).digest()
        seed = int.from_bytes(digest[:4], "little")
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(esmc_dim).astype(np.float32)
        vec /= max(float(np.linalg.norm(vec)), 1e-6)
        emb[pos] = vec * math.sqrt(esmc_dim / 16.0)
        mask[pos] = True
    return emb, mask


def build_mock_mtd2025_dataset(
    num_samples: int = 64,
    max_targets: int = 3,
    max_seq_len: int = 64,
    max_torsions: int = 16,
    max_protein_len: int = 96,
    esmc_dim: int = 960,
    tokenizer: Optional[TopologyTokenizer] = None,
    audit_log_path: Optional[str | Path] = None,
    seed: int = 42,
) -> Tuple[MultiTargetMolecularDataset, TopologyTokenizer, Dict[str, Any]]:
    """Build zero-leakage verified mock MTD2025 multi-target dataset from real 3D RDKit conformers."""
    tok = tokenizer or TopologyTokenizer()
    decontam = filter_training_corpus_zero_leakage(
        train_smiles=MOCK_DRUGLIKE_POOL_SMILES,
        reference_actives_by_system=GOLD_STANDARD_ONCOLOGY_ACTIVES,
        tanimoto_cutoff=0.6,
        audit_log_path=audit_log_path,
    )
    clean_pool = decontam.clean_smiles
    tok.register_smiles_corpus(clean_pool)
    for actives in GOLD_STANDARD_ONCOLOGY_ACTIVES.values():
        tok.register_smiles_corpus(actives)

    train_target_groups = [
        ["EGFR", "HER2"],
        ["PI3K", "mTOR"],
        ["LSD1", "HDAC6"],
        ["EGFR", "HER2", "VEGFR2"],
        ["EGFR", "JAK2"],
    ]
    esmc_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        name: synthesize_esmc_embedding(seq, esmc_dim=esmc_dim, max_len=max_protein_len)
        for name, seq in TARGET_PROTEIN_SEQUENCES.items()
    }

    base_decomps = []
    base_props = []
    for i, smi in enumerate(clean_pool):
        mol_3d = embed_3d_template(smi, seed=seed + i)
        decomp = decompose_conformer(
            mol_3d, tokenizer=tok, max_seq_len=max_seq_len, max_torsions=max_torsions
        )
        pdict = compute_molecule_properties(mol_3d)
        raw_p = torch.tensor([pdict[k] for k in PROPERTY_NAMES], dtype=torch.float32)
        base_decomps.append(decomp)
        base_props.append(raw_p)

    samples: List[MultiTargetSample] = []
    for idx in range(num_samples):
        mol_idx = idx % len(base_decomps)
        decomp = base_decomps[mol_idx]
        raw_p = base_props[mol_idx]
        norm_p = normalize_properties(raw_p)

        t_group = train_target_groups[idx % len(train_target_groups)][:max_targets]
        prot_emb = np.zeros((max_targets, max_protein_len, esmc_dim), dtype=np.float32)
        prot_mask = np.zeros((max_targets, max_protein_len), dtype=bool)
        active_mask = np.zeros(max_targets, dtype=bool)
        multi_torsions = np.zeros((max_targets, max_torsions), dtype=np.float32)

        for k in range(max_targets):
            if k < len(t_group):
                t_name = t_group[k]
                emb_k, mask_k = esmc_cache[t_name]
                prot_emb[k] = emb_k
                prot_mask[k] = mask_k
                active_mask[k] = True
                digest = hashlib.sha256(t_name.encode("utf-8")).digest()
                t_shift = (int.from_bytes(digest[:2], "little") % 100 - 50) / 200.0
                shifted = np.arctan2(
                    np.sin(decomp.padded_torsions + t_shift),
                    np.cos(decomp.padded_torsions + t_shift),
                ).astype(np.float32)
                multi_torsions[k] = np.where(decomp.torsion_mask, shifted, 0.0)
            else:
                multi_torsions[k] = decomp.padded_torsions

        samples.append(
            MultiTargetSample(
                smiles=decomp.canonical_smiles,
                token_ids=torch.tensor(decomp.token_ids, dtype=torch.long),
                torsions=torch.tensor(multi_torsions, dtype=torch.float32),
                torsion_mask=torch.tensor(decomp.torsion_mask, dtype=torch.bool),
                props=norm_p,
                raw_props=raw_p,
                protein_emb=torch.tensor(prot_emb, dtype=torch.float32),
                protein_residue_mask=torch.tensor(prot_mask, dtype=torch.bool),
                target_active_mask=torch.tensor(active_mask, dtype=torch.bool),
                target_names=list(t_group),
            )
        )

    return MultiTargetMolecularDataset(samples), tok, decontam.audit_report


def verify_or_prepare_data_root(data_root: str | Path = "./data") -> Dict[str, object]:
    """Inspect ``<DATA_ROOT>`` for raw Zenodo MTD2025 v2 / GEOM archives and report readiness."""
    root = Path(data_root)
    mtd_h5 = root / "mtd2025_v2.h5"
    geom_sdf = root / "geom_drugs_3d.sdf"
    has_raw = mtd_h5.exists() and geom_sdf.exists()
    return {
        "data_root": str(root.resolve()),
        "mtd2025_v2_found": mtd_h5.exists(),
        "geom_drugs_found": geom_sdf.exists(),
        "mode": "raw_zenodo" if has_raw else "biochemical_mock_fixture",
    }
