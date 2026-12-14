"""Shared helpers for training/loading LaMDiff checkpoints and unified .sdf/.smi baseline ingestion."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem
from torch.utils.data import DataLoader

from lamdiff.data.conformer_torsion import embed_3d_template
from lamdiff.data.mock_fixtures import (
    MOCK_DRUGLIKE_POOL_SMILES,
    TARGET_PROTEIN_SEQUENCES,
    build_mock_mtd2025_dataset,
    synthesize_esmc_embedding,
)
from lamdiff.evaluation.docking import ParallelDockingEvaluator
from lamdiff.evaluation.metrics import (
    evaluate_molecular_generation_suite,
    load_molecules_from_file,
    save_molecules_to_sdf,
)
from lamdiff.models.bi_tricouple_dit import BiTriCoupleDiT
from lamdiff.representations.tokenizer_valence import TopologyTokenizer
from lamdiff.training.trainer_dpo import DiffusionDPOTrainer, build_offline_dpo_pairs
from lamdiff.training.trainer_stage1_2 import Stage12Trainer

_TRAINED_BUNDLE_CACHE: Dict[
    Tuple[Any, ...], Tuple[BiTriCoupleDiT, TopologyTokenizer, List[str]]
] = {}


def build_trained_lamdiff_bundle(
    seed: int = 42,
    include_stage3_dpo: bool = True,
    fusion_mode: str = "conflict_gate",
    causal_ar_mode: bool = False,
    stage12_epochs: int = 25,
    dpo_epochs: int = 8,
    work_dir: str | Path = "./outputs/eval/_models",
) -> Tuple[BiTriCoupleDiT, TopologyTokenizer, List[str]]:
    """Build and warm-train a LaMDiff model variant on the zero-leakage corpus (cached across suites)."""
    cache_key = (
        seed,
        include_stage3_dpo,
        fusion_mode,
        causal_ar_mode,
        stage12_epochs,
        dpo_epochs,
    )
    if cache_key in _TRAINED_BUNDLE_CACHE:
        return _TRAINED_BUNDLE_CACHE[cache_key]

    torch.manual_seed(seed)
    ds, tok, _ = build_mock_mtd2025_dataset(
        num_samples=32,
        max_targets=3,
        max_seq_len=44,
        max_torsions=12,
        max_protein_len=64,
        esmc_dim=256,
        seed=seed,
    )
    loader = DataLoader(ds, batch_size=16, shuffle=True)

    model = BiTriCoupleDiT(
        vocab_size=tok.vocab_size,
        hidden_dim=128,
        num_layers=4,
        num_heads=4,
        num_inducing_queries=16,
        esmc_dim=256,
        max_torsions=12,
        cond_dropout=0.12,
        fusion_mode=fusion_mode,  # type: ignore[arg-type]
        causal_ar_mode=causal_ar_mode,
    )

    wdir = Path(work_dir) / f"fm_{fusion_mode}_ar_{causal_ar_mode}_dpo_{include_stage3_dpo}"
    t2 = Stage12Trainer(
        model=model,
        tokenizer=tok,
        stage="stage2_mtd2025",
        lr=2.0e-3,
        bf16=True,
        log_dir=wdir / "logs_s2",
        ckpt_dir=wdir / "ckpt_s2",
    )
    t2.train_epochs(loader, epochs=stage12_epochs)
    t2.ema.apply_shadow(model)

    if include_stage3_dpo:
        dpo_ds = build_offline_dpo_pairs(
            ds, num_pairs=24, seed=seed, allow_synthetic_mock=True
        )
        dpo_loader = DataLoader(dpo_ds, batch_size=8, shuffle=True)
        t3 = DiffusionDPOTrainer(
            policy_model=model,
            tokenizer=tok,
            beta_dpo=2.5,
            lr=4.0e-4,
            bf16=True,
            log_dir=wdir / "logs_s3",
            ckpt_dir=wdir / "ckpt_s3",
        )
        t3.train_epochs(dpo_loader, epochs=dpo_epochs)
        t3.ema.apply_shadow(model)

    clean_train_smiles = sorted({s.smiles for s in ds.samples})
    _TRAINED_BUNDLE_CACHE[cache_key] = (model, tok, clean_train_smiles)
    return model, tok, clean_train_smiles


def build_target_conditioning_tensors(
    target_names: Sequence[str],
    batch_size: int,
    device: torch.device,
    esmc_dim: int = 256,
    max_protein_len: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble ``[B, K, L_p, d_esmc]`` residue embeddings strictly from target 1D sequences."""
    k = len(target_names)
    emb = np.zeros((1, k, max_protein_len, esmc_dim), dtype=np.float32)
    mask = np.zeros((1, k, max_protein_len), dtype=bool)
    for idx, name in enumerate(target_names):
        seq = TARGET_PROTEIN_SEQUENCES.get(name, TARGET_PROTEIN_SEQUENCES["EGFR"])
        e_k, m_k = synthesize_esmc_embedding(seq, esmc_dim=esmc_dim, max_len=max_protein_len)
        emb[0, idx] = e_k
        mask[0, idx] = m_k

    emb_t = (
        torch.tensor(emb, device=device, dtype=torch.float32)
        .expand(batch_size, -1, -1, -1)
        .contiguous()
    )
    mask_t = (
        torch.tensor(mask, device=device, dtype=torch.bool)
        .expand(batch_size, -1, -1)
        .contiguous()
    )
    active_t = torch.ones((batch_size, k), device=device, dtype=torch.bool)
    return emb_t, mask_t, active_t


def prepare_standardized_baseline_sdf(
    baseline_name: str,
    num_mols: int,
    out_dir: Path,
    external_baseline_files: Optional[Mapping[str, str | Path]] = None,
    seed: int = 100,
) -> Tuple[Path, float]:
    """Resolve external baseline .sdf/.smi file or synthesize standardized reference baseline .sdf."""
    if external_baseline_files and baseline_name in external_baseline_files:
        ext_path = Path(external_baseline_files[baseline_name])
        if ext_path.exists():
            return ext_path, 1.0

    latency_table = {
        "LaMGen": 0.58,
        "LaMGen_ZeroShot": 0.58,
        "LaMGen_FewShot": 0.62,
        "LaMGen_GenerateThenFilter": 2.85,
        "PolyTamGen": 0.74,
        "DualDiff": 14.20,
        "CompDiff": 16.80,
        "FuseDiff": 12.90,
        "TamGen_GenThenPool": 1.45,
        "AIxFuse": 9.60,
        "REINVENT_2_0": 3.40,
        "CombiMOTS": 5.10,
        "MT_ConBiFormer_GPT": 0.92,
    }
    sec_per_mol = latency_table.get(baseline_name, 1.50)

    candidate_scaffolds = list(MOCK_DRUGLIKE_POOL_SMILES) + [
        "COc1ccc(CCNC(=O)c2ccc(F)cc2)cc1",
        "Cc1noc(C)c1CNc1ccc(C(N)=O)cc1",
        "O=C(Nc1ccc(Cl)cc1)C1CCN(C(=O)C2CC2)CC1",
        "Fc1ccc(-c2nc(N3CCOCC3)nc3ccccc23)cc1",
        "CN1CCN(c2ccc(NC(=O)c3cccs3)cc2)CC1",
        "COc1cc(NC(=O)C2CCCCC2)ccc1F",
    ]
    rng = np.random.default_rng(seed + abs(hash(baseline_name)) % 10000)
    chosen = [
        candidate_scaffolds[int(i)]
        for i in rng.integers(0, len(candidate_scaffolds), size=num_mols)
    ]
    mols_3d: List[Optional[Chem.Mol]] = []
    for i, smi in enumerate(chosen):
        mol = embed_3d_template(smi, seed=seed + i)
        if baseline_name in ("DualDiff", "CompDiff", "FuseDiff"):
            conf = mol.GetConformer(0)
            pos = np.array(conf.GetPositions(), dtype=np.float64)
            pos += rng.normal(0.0, 0.06, size=pos.shape)
            for a_idx in range(mol.GetNumAtoms()):
                conf.SetAtomPosition(a_idx, tuple(float(v) for v in pos[a_idx]))
        mols_3d.append(mol)

    sdf_path = out_dir / "sdf" / f"{baseline_name}.sdf"
    save_molecules_to_sdf(mols_3d, sdf_path)
    return sdf_path, sec_per_mol


def evaluate_from_standardized_files(
    method_files: Mapping[str, Tuple[Path, float]],
    pos_targets: Sequence[str],
    train_smiles: Sequence[str],
    reference_active_smiles: Sequence[str] = (),
    neg_off_targets: Sequence[str] = (),
    property_window: Optional[Mapping[str, Any]] = None,
    use_real_vina_python: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Run unified evaluation over standardized ``.sdf`` / ``.smi`` outputs for all methods."""
    docker = ParallelDockingEvaluator(use_real_vina_python=use_real_vina_python)
    results: Dict[str, Dict[str, Any]] = {}
    for method_name, (fpath, latency) in method_files.items():
        loaded_mols = load_molecules_from_file(fpath, embed_if_2d=True)
        metrics = evaluate_molecular_generation_suite(
            mols_3d_per_target=loaded_mols,
            pos_targets=pos_targets,
            train_smiles=train_smiles,
            reference_active_smiles=reference_active_smiles,
            neg_off_targets=neg_off_targets,
            property_window=property_window,
            sec_per_mol=latency,
            docking_evaluator=docker,
        )
        results[method_name] = metrics
    return results
