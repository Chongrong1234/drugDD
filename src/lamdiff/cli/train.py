"""CLI entrypoint for OmegaConf-driven Stage 1 -> Stage 2 -> Stage 3 training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from lamdiff.data.mock_fixtures import build_mock_mtd2025_dataset
from lamdiff.models.bi_tricouple_dit import BiTriCoupleDiT
from lamdiff.training.trainer_dpo import DiffusionDPOTrainer, build_offline_dpo_pairs
from lamdiff.training.trainer_stage1_2 import Stage12Trainer
from lamdiff.utils.logging import get_logger
from lamdiff.utils.paths import get_data_root, get_default_config_dir

logger = get_logger(__name__)


def run_all_three_stages(
    config_dir: Optional[str | Path] = None,
    quick_epochs: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute Stage 1 -> Stage 2 -> Stage 3 curriculum training with EMA weight handoff."""
    cfg_dir = Path(config_dir) if config_dir is not None else get_default_config_dir()
    cfg1 = OmegaConf.load(cfg_dir / "stage1_geom.yaml")
    cfg2 = OmegaConf.load(cfg_dir / "stage2_mtd2025.yaml")
    cfg3 = OmegaConf.load(cfg_dir / "stage3_dpo.yaml")

    torch.manual_seed(int(cfg1.seed))

    # This CLI is the *mock smoke path*.  Training on synthetic targets produces numbers
    # that must never reach a results table, so it refuses to run when a real prepared
    # bundle is available (use the production pipeline instead) and refuses to run when
    # mock data was not explicitly allowed.
    data_root = get_data_root()
    real_bundles = sorted((data_root / "mtd2025").glob("processed_official_mtd2025_split*.pt"))
    if real_bundles:
        raise RuntimeError(
            "Found a real MTD2025 bundle at "
            f"{real_bundles[0]}.\n"
            "`lamdiff.cli.train` trains on synthetic mock data and must not be used for "
            "real experiments.\n"
            "Use the production pipeline instead:\n"
            "  python -m lamdiff.cli.run_experiment --datasets all-available ..."
        )
    if not bool(cfg2.data.get("use_mock_if_missing", False)):
        raise RuntimeError(
            "No prepared MTD2025 bundle under "
            f"{data_root / 'mtd2025'} and data.use_mock_if_missing is false.\n"
            "Prepare the dataset with `python -m lamdiff.data.prepare_mtd2025`."
        )
    logger.warning(
        "=" * 78
        + "\nTRAINING ON SYNTHETIC MOCK DATA. Every metric produced by this run is\n"
        "meaningless for publication; this path exists only for CI smoke tests.\n" + "=" * 78
    )

    dataset, tokenizer, audit = build_mock_mtd2025_dataset(
        num_samples=int(cfg2.data.num_mock_samples),
        max_targets=int(cfg2.data.max_targets),
        max_seq_len=int(cfg2.data.max_seq_len),
        max_torsions=int(cfg2.data.max_torsions),
        max_protein_len=int(cfg2.data.max_protein_len),
        esmc_dim=int(cfg2.data.esmc_dim),
        audit_log_path=str(cfg2.data.audit_log_path),
        seed=int(cfg2.seed),
    )
    loader = DataLoader(dataset, batch_size=int(cfg2.data.batch_size), shuffle=True)

    model = BiTriCoupleDiT(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=int(cfg2.model.hidden_dim),
        num_layers=int(cfg2.model.num_layers),
        num_heads=int(cfg2.model.num_heads),
        num_inducing_queries=int(cfg2.model.num_inducing_queries),
        esmc_dim=int(cfg2.model.esmc_dim),
        max_torsions=int(cfg2.data.max_torsions),
        cond_dropout=float(cfg2.model.cond_dropout),
        mlp_ratio=float(cfg2.model.mlp_ratio),
        dropout=float(cfg2.model.dropout),
    )

    ep1 = quick_epochs or int(cfg1.training.epochs)
    ep2 = quick_epochs or int(cfg2.training.epochs)
    ep3 = quick_epochs or int(cfg3.training.epochs)

    trainer1 = Stage12Trainer(
        model=model,
        tokenizer=tokenizer,
        stage="stage1_geom",
        lr=float(cfg1.training.lr),
        grad_accum_steps=int(cfg1.training.grad_accum_steps),
        bf16=bool(cfg1.training.bf16),
        ema_decay=float(cfg1.training.ema_decay),
        lambda_clash=float(cfg1.diffusion.lambda_clash),
        log_dir=str(cfg1.training.log_dir),
        ckpt_dir=str(cfg1.training.ckpt_dir),
    )
    hist1 = trainer1.train_epochs(loader, epochs=ep1)
    # Apply Stage 1 smoothed EMA weights before transitioning to Stage 2
    trainer1.ema.apply_shadow(model)
    trainer1.save_checkpoint(Path(str(cfg1.training.ckpt_dir)) / "best.pt")

    trainer2 = Stage12Trainer(
        model=model,
        tokenizer=tokenizer,
        stage="stage2_mtd2025",
        lr=float(cfg2.training.lr),
        grad_accum_steps=int(cfg2.training.grad_accum_steps),
        bf16=bool(cfg2.training.bf16),
        ema_decay=float(cfg2.training.ema_decay),
        lambda_clash=float(cfg2.diffusion.lambda_clash),
        pretrained_ckpt=cfg2.training.get("pretrained_ckpt"),
        log_dir=str(cfg2.training.log_dir),
        ckpt_dir=str(cfg2.training.ckpt_dir),
    )
    hist2 = trainer2.train_epochs(loader, epochs=ep2)
    trainer2.ema.apply_shadow(model)
    trainer2.save_checkpoint(Path(str(cfg2.training.ckpt_dir)) / "best.pt")

    dpo_pairs = build_offline_dpo_pairs(
        base_dataset=dataset,
        num_pairs=int(cfg3.data.num_mock_pairs),
        eta_qed=float(cfg3.dpo.eta_qed),
        eta_sa=float(cfg3.dpo.eta_sa),
        allow_synthetic_mock=True,
    )
    dpo_loader = DataLoader(dpo_pairs, batch_size=int(cfg3.data.batch_size), shuffle=True)
    trainer3 = DiffusionDPOTrainer(
        policy_model=model,
        tokenizer=tokenizer,
        ref_ckpt=cfg3.training.get("ref_ckpt"),
        beta_dpo=float(cfg3.dpo.beta_dpo),
        torus_weight=float(cfg3.dpo.torus_weight),
        lr=float(cfg3.training.lr),
        grad_accum_steps=int(cfg3.training.grad_accum_steps),
        bf16=bool(cfg3.training.bf16),
        ema_decay=float(cfg3.training.ema_decay),
        log_dir=str(cfg3.training.log_dir),
        ckpt_dir=str(cfg3.training.ckpt_dir),
    )
    hist3 = trainer3.train_epochs(dpo_loader, epochs=ep3)
    trainer3.ema.apply_shadow(model)
    trainer3.save_checkpoint(Path(str(cfg3.training.ckpt_dir)) / "best.pt")

    return {
        "audit_passed": audit["audit_passed"],
        "stage1_final": hist1[-1],
        "stage2_final": hist2[-1],
        "stage3_final": hist3[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run LaMDiff three-stage curriculum training pipeline."
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=get_default_config_dir(),
        help="Path to directory containing stage1/2/3 YAML configuration files.",
    )
    parser.add_argument(
        "--quick-epochs",
        type=int,
        default=None,
        help="Optional override for number of epochs per stage (e.g., 2 for smoke tests).",
    )
    args = parser.parse_args()
    summary = run_all_three_stages(args.config_dir, quick_epochs=args.quick_epochs)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
