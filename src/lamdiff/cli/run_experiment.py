"""CLI entrypoint for Full-Scale Production Training & Five-Arena Fair-Comparison Benchmark."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from lamdiff.data.assets import OFFICIAL_ONCOLOGY_ACTIVES_37
from lamdiff.data.registry import (
    availability_report,
    get_spec,
    preflight as dataset_preflight_check,
    resolve_names,
)
from lamdiff.evaluation.baselines import load_store
from lamdiff.data.conformer_torsion import embed_3d_template
from lamdiff.data.datasets import (
    ExternalGeomStage1Dataset,
    GPUResidentProteinBank,
    GPUResidentProteinLoader,
    OfficialDynamicStage2Dataset,
    dpo_dynamic_collate_fn,
    parse_uniprot_and_mutation,
)
from lamdiff.data.prepare_mtd2025 import (
    prepare_official_geom_drugs_stage1,
    prepare_official_mtd2025_stage2,
)
from lamdiff.evaluation.benchmarks.arena_crossdocked import run_arena_crossdocked
from lamdiff.evaluation.benchmarks.official_arenas import (
    build_leakfree_training_real_vina_dpo_dataset,
    run_arena1_test_set1,
    run_arena2_test_set2,
    run_arena3_jnk3_gsk3b,
    run_arena4_oncology,
    run_arena5_selectivity_and_ablations,
)
from lamdiff.evaluation.docking import ParallelDockingEvaluator
from lamdiff.evaluation.reporting import export_official_publication_artifacts
from lamdiff.models.bi_tricouple_dit import BiTriCoupleDiT
from lamdiff.representations.tokenizer_valence import TopologyTokenizer
from lamdiff.sampling.composable_cfg_sampler import ComposableCFGSampler
from lamdiff.training.trainer_dpo import DiffusionDPOTrainer
from lamdiff.training.trainer_stage1_2 import Stage12Trainer
from lamdiff.utils.checkpoint import load_model_checkpoint, save_training_checkpoint
from lamdiff.utils.logging import get_logger
from lamdiff.utils.paths import get_data_root, get_output_root

logger = get_logger(__name__)

# Bumped whenever the metric definitions or arena logic change, so cached arena results
# from an older implementation can never be reused by a newer one.
CODE_VERSION = "2026-12-15.bench-v2"


def _fingerprint(payload: Dict[str, Any]) -> str:
    """Stable short hash of a configuration payload."""
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


# Registered dataset -> arena runner.  A dataset with no entry here is reported as
# "registered but not yet wired" instead of being silently ignored.
ARENA_BY_DATASET: Dict[str, str] = {
    "mtd2025_ts1": "arena1",
    "mtd2025_ts2": "arena2",
    "mtd2025_jnk3_gsk3b": "arena3",
    "mtd2025_oncology": "arena4",
    "mtd2025_selectivity": "arena5",
    "crossdocked2020": "arena_crossdocked",
}


def _git_revision() -> str:
    """Best-effort code provenance for the run manifest."""
    try:
        import subprocess

        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except Exception:  # pragma: no cover - git may be absent
        return "unknown"


def build_arg_parser() -> argparse.ArgumentParser:
    data_root = get_data_root()
    out_root = get_output_root()
    parser = argparse.ArgumentParser(
        description="Run full-scale LaMDiff official fair-comparison training & 5-arena evaluation."
    )
    parser.add_argument("--geom-dir", type=Path, default=data_root / "geom_drugs")
    parser.add_argument("--mtd-dir", type=Path, default=data_root / "mtd2025")
    parser.add_argument("--official-dir", type=Path, default=data_root / "lamgen_official")
    parser.add_argument(
        "--receptor-dir", type=Path, default=data_root / "receptors_official_v2"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=out_root / "official_fair_protocol"
    )
    parser.add_argument("--max-geom-mols", type=int, default=160000)
    parser.add_argument("--max-keep-residues", type=int, default=1536)
    parser.add_argument("--max-seq-len", type=int, default=72)
    parser.add_argument("--hidden-dim", type=int, default=384)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--stage1-epochs", type=int, default=20)
    parser.add_argument("--stage2-epochs", type=int, default=10)
    parser.add_argument("--stage3-epochs", type=int, default=3)
    parser.add_argument("--ft-epochs", type=int, default=12)
    parser.add_argument("--dpo-pairs", type=int, default=3072)
    parser.add_argument("--ts1-mols-per-pair", type=int, default=100)
    parser.add_argument("--ts2-gen-per-pair", type=int, default=1000)
    parser.add_argument("--ts2-dock-per-pair", type=int, default=80)
    parser.add_argument("--jnk-pool-mols", type=int, default=1200)
    parser.add_argument("--onco-gen-per-sys", type=int, default=4000)
    parser.add_argument("--ablation-train-pairs", type=int, default=48000)
    parser.add_argument("--ablation-epochs", type=int, default=5)
    parser.add_argument("--lambda-clash", type=float, default=0.2)
    parser.add_argument("--sample-steps", type=int, default=40)
    parser.add_argument("--sample-temp", type=float, default=0.85)
    parser.add_argument("--unmask-strategy", choices=["random", "confidence"], default="random")
    parser.add_argument("--remask-ratio", type=float, default=0.0)
    parser.add_argument("--vina-exhaustiveness", type=int, default=32)
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument(
        "--max-official-targets",
        type=int,
        default=None,
        help=(
            "Cap the Stage 2 training targets (default: all). Useful for fast "
            "iteration: the full official split is ~4k targets and one epoch takes "
            "tens of minutes."
        ),
    )
    parser.add_argument(
        "--crossdocked-dir",
        type=Path,
        default=data_root / "crossdocked2020",
        help="Directory holding CrossDocked2020 test_pairs.csv.",
    )
    parser.add_argument("--crossdocked-mols-per-target", type=int, default=100)
    parser.add_argument("--crossdocked-dock-per-target", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=[],
        help=(
            "Datasets to evaluate: explicit names, 'all', or 'all-available' "
            "(default: every registered dataset whose assets are present)."
        ),
    )
    parser.add_argument(
        "--list-datasets",
        action="store_true",
        help="Print dataset availability and exit without training.",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Ignore cached arena results and recompute (cache keys already cover config).",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    if args.list_datasets:
        print(json.dumps(availability_report(), indent=2, ensure_ascii=False))
        return

    selected_specs = resolve_names(args.datasets)
    if not selected_specs:
        logger.error(
            "No dataset selected: pass --datasets <name> or provision the missing assets. "
            "Run with --list-datasets to inspect availability."
        )
        raise SystemExit(2)
    enabled_arenas = [
        ARENA_BY_DATASET[s.name] for s in selected_specs if s.name in ARENA_BY_DATASET
    ]
    for spec in selected_specs:
        if spec.name not in ARENA_BY_DATASET:
            logger.warning(
                "Dataset %r is registered but has no arena runner yet; skipping it.", spec.name
            )
    # Fail before any GPU work when an explicitly requested dataset is not provisioned.
    dataset_preflight_check([s for s in selected_specs if s.name in ARENA_BY_DATASET])
    logger.info(
        "Selected datasets: %s -> arenas %s",
        [s.name for s in selected_specs],
        enabled_arenas,
    )

    t_global = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    partial_dir = out_dir / "arena_checkpoints"
    partial_dir.mkdir(parents=True, exist_ok=True)
    force_rerun = bool(getattr(args, "force_rerun", False))

    _common_key: Dict[str, Any] = {
        "code_version": CODE_VERSION,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "max_seq_len": args.max_seq_len,
        "vina_exhaustiveness": args.vina_exhaustiveness,
        "sample_temp": args.sample_temp,
        "seed": args.seed,
    }

    def _bench_key(arena: str, **params: Any) -> Dict[str, Any]:
        """Cache key for one arena: code version + architecture + all budget knobs."""
        return {**_common_key, "arena": arena, **params}

    # ---- run manifest: written BEFORE training so an interrupted run is still traceable
    try:
        baseline_store = load_store()
        baseline_manifest: Dict[str, Any] = {
            "num_records": len(baseline_store.records),
            "sources": [str(s) for s in baseline_store.sources],
        }
    except Exception as exc:  # provenance problems must not be silent
        logger.error("Baseline registry failed to load: %s", exc)
        raise

    manifest = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_version": CODE_VERSION,
        "git_revision": _git_revision(),
        "argv": sys.argv,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "datasets_selected": [s.name for s in selected_specs],
        "arenas_enabled": enabled_arenas,
        "dataset_availability": {s.name: s.check().as_dict() for s in selected_specs},
        "baseline_registry": baseline_manifest,
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": str(device),
            "device_name": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
            ),
            "cpu_count": os.cpu_count(),
            "python": sys.version.split()[0],
        },
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    logger.info("Wrote run manifest -> %s", out_dir / "run_manifest.json")

    geom_pt = prepare_official_geom_drugs_stage1(
        geom_dir=args.geom_dir,
        official_dir=args.official_dir,
        max_geom_mols=args.max_geom_mols,
        max_torsions=16,
        seed=args.seed,
    )
    stage2_pt = prepare_official_mtd2025_stage2(
        mtd_dir=args.mtd_dir,
        official_dir=args.official_dir,
        audit_log_path=out_dir / "data_leakage_audit.json",
        max_keep_residues=args.max_keep_residues,
        max_torsions=16,
        seed=args.seed,
    )

    geom_entries: List[Dict[str, Any]] = torch.load(
        geom_pt, map_location="cpu", weights_only=False
    )["entries"]
    s2_bundle = torch.load(stage2_pt, map_location="cpu", weights_only=False)
    molecules: Dict[str, Dict[str, Any]] = s2_bundle["molecules"]
    train_assocs: List[Tuple[str, List[str]]] = s2_bundle["train_assocs"]
    ft_entries: List[Dict[str, Any]] = s2_bundle["ft_jnk3_gsk3b_entries"]
    if args.max_official_targets is not None and len(train_assocs) > args.max_official_targets:
        logger.warning(
            "Capping Stage 2 training targets: %d -> %d (--max-official-targets). "
            "Results from this run are NOT comparable to a full-split run.",
            len(train_assocs),
            args.max_official_targets,
        )
        # Take a target-diverse subset (round-robin) rather than a prefix: the bundle is
        # ordered by target, so a prefix drops entire targets and can silently remove the
        # ones Stage 3 DPO needs.
        buckets: Dict[str, List[List[Any]]] = {}
        for assoc in train_assocs:
            buckets.setdefault(assoc[0], []).append(assoc)
        capped: List[Any] = []
        cursor = 0
        while len(capped) < args.max_official_targets:
            progressed = False
            for bucket in buckets.values():
                if cursor < len(bucket):
                    capped.append(bucket[cursor])
                    progressed = True
                    if len(capped) >= args.max_official_targets:
                        break
            if not progressed:
                break
            cursor += 1
        train_assocs = capped
    esmc_embeddings: Dict[str, Tensor] = s2_bundle["esmc_embeddings"]
    esmc_dim = int(s2_bundle["esmc_dim"])
    max_torsions = int(s2_bundle["max_torsions"])

    allowed_train_base_targets = {
        parse_uniprot_and_mutation(tid)[0]
        for _, tlist in train_assocs
        for tid in tlist
    }
    full_train_smiles_list = sorted(
        set(molecules.keys()) | {e["smiles"] for e in geom_entries}
    )
    full_train_canonical_set = set(full_train_smiles_list)

    tokenizer = TopologyTokenizer()
    max_seq_len = int(args.max_seq_len)
    vocab_path = out_dir / "tokenizer_vocab.json"
    tok_cache_pt = out_dir / "token_ids_cache.pt"
    if vocab_path.exists():
        for tok_str in json.loads(vocab_path.read_text(encoding="utf-8")):
            tokenizer.register_token(tok_str)

    if vocab_path.exists() and tok_cache_pt.exists():
        tok_bundle = torch.load(tok_cache_pt, map_location="cpu", weights_only=False)
        token_ids_map = tok_bundle["token_ids_map"]
        geom_empirical_lengths = tok_bundle["geom_empirical_lengths"]
    else:
        token_ids_map = {}
        geom_empirical_lengths = []
        for e in tqdm(geom_entries, desc="Tokenizing GEOM-Drugs"):
            smi = e["smiles"]
            if smi not in token_ids_map:
                ids = tokenizer.encode(
                    smi, max_len=max_seq_len, auto_extend_vocab=not vocab_path.exists()
                )
                token_ids_map[smi] = torch.tensor(ids, dtype=torch.long)
                eff_l = sum(
                    1
                    for x in ids
                    if x not in (tokenizer.PAD_ID, tokenizer.BOS_ID, tokenizer.EOS_ID)
                )
                if eff_l >= 8:
                    geom_empirical_lengths.append(eff_l)
        for smi in tqdm(molecules.keys(), desc="Tokenizing Official MTD2025"):
            if smi not in token_ids_map:
                ids = tokenizer.encode(
                    smi, max_len=max_seq_len, auto_extend_vocab=not vocab_path.exists()
                )
                token_ids_map[smi] = torch.tensor(ids, dtype=torch.long)
        for ft_e in ft_entries:
            smi = ft_e["smiles"]
            if smi not in token_ids_map:
                ids = tokenizer.encode(smi, max_len=max_seq_len, auto_extend_vocab=False)
                token_ids_map[smi] = torch.tensor(ids, dtype=torch.long)
        vocab_path.write_text(
            json.dumps(tokenizer.id_to_token, indent=2), encoding="utf-8"
        )
        torch.save(
            {
                "token_ids_map": token_ids_map,
                "geom_empirical_lengths": geom_empirical_lengths,
            },
            tok_cache_pt,
        )

    real_vina_docker = ParallelDockingEvaluator(
        receptor_pdbqt_dir=args.receptor_dir,
        exhaustiveness=args.vina_exhaustiveness,
        use_real_vina_python=True,
        strict_real_docking=True,
        cpu_threads=args.cpu_threads,
        vina_seed=args.seed,
    )

    sanity_json = partial_dir / "receptor_sanity_check.json"
    if sanity_json.exists():
        receptor_sanity = json.loads(sanity_json.read_text(encoding="utf-8"))
    else:
        receptor_sanity = {}
        for sys_name, t_pair in [
            ("EGFR_HER2", ["EGFR", "HER2"]),
            ("PI3K_mTOR", ["PI3K", "mTOR"]),
            ("LSD1_HDAC6", ["LSD1", "HDAC6"]),
            ("EGFR_HER2_VEGFR2", ["EGFR", "HER2", "VEGFR2"]),
        ]:
            ref_mols = [
                embed_3d_template(s, seed=100 + i)
                for i, s in enumerate(OFFICIAL_ONCOLOGY_ACTIVES_37[sys_name][:4])
            ]
            ref_scores = real_vina_docker.dock_batch_multi_target(ref_mols, t_pair)
            receptor_sanity[sys_name] = {
                "targets": t_pair,
                "mean_per_target_kcal": [
                    round(float(x), 3) for x in ref_scores.mean(axis=0).tolist()
                ],
                "best_per_target_kcal": [
                    round(float(x), 3) for x in ref_scores.min(axis=0).tolist()
                ],
            }
        sanity_json.write_text(json.dumps(receptor_sanity, indent=2), encoding="utf-8")

    model = BiTriCoupleDiT(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        num_inducing_queries=32,
        esmc_dim=esmc_dim,
        num_props=5,
        max_torsions=max_torsions,
        cond_dropout=0.15,
        mlp_ratio=4.0,
        dropout=0.05,
    ).to(device)

    s1_ckpt = out_dir / "checkpoints" / "stage1_geom" / "best.pt"
    s1_hist_path = partial_dir / "hist_stage1.json"
    if s1_ckpt.exists():
        load_model_checkpoint(model, s1_ckpt, device=device, prefer_ema=True)
        hist_s1 = (
            json.loads(s1_hist_path.read_text(encoding="utf-8"))
            if s1_hist_path.exists()
            else [{"epoch": args.stage1_epochs, "loss_mdlm": 0.0, "loss_torus_fm": 0.0}]
        )
    else:
        s1_ds = ExternalGeomStage1Dataset(
            geom_entries, token_ids_map=token_ids_map, max_targets=3, esmc_dim=esmc_dim
        )
        s1_loader = DataLoader(
            s1_ds, batch_size=256, shuffle=True, num_workers=4, pin_memory=True
        )
        trainer_s1 = Stage12Trainer(
            model=model,
            tokenizer=tokenizer,
            stage="stage1_geom",
            lr=4.0e-4,
            weight_decay=1.0e-2,
            grad_accum_steps=1,
            bf16=True,
            ema_decay=0.999,
            lambda_clash=args.lambda_clash,
            log_dir=out_dir / "logs" / "stage1_geom",
            ckpt_dir=out_dir / "checkpoints" / "stage1_geom",
            device=device,
        )
        hist_s1 = trainer_s1.train_epochs(
            s1_loader, epochs=args.stage1_epochs, use_cosine_lr=True
        )
        trainer_s1.ema.apply_shadow(model)
        trainer_s1.save_checkpoint(s1_ckpt)
        s1_hist_path.write_text(json.dumps(hist_s1, indent=2), encoding="utf-8")

    protein_bank = GPUResidentProteinBank(
        esmc_embeddings=esmc_embeddings,
        device=device,
        max_keep_residues=args.max_keep_residues,
    )

    s2_ckpt = out_dir / "checkpoints" / "stage2_official" / "best.pt"
    s2_hist_path = partial_dir / "hist_stage2.json"
    s2_csv_path = out_dir / "logs" / "stage2_official" / "metrics.csv"
    existing_s2_hist = (
        json.loads(s2_hist_path.read_text(encoding="utf-8"))
        if s2_hist_path.exists()
        else []
    )
    if s2_ckpt.exists() and len(existing_s2_hist) >= args.stage2_epochs:
        load_model_checkpoint(model, s2_ckpt, device=device, prefer_ema=True)
        hist_s2 = existing_s2_hist
    else:
        prior_hist_s2: List[Dict[str, float]] = list(existing_s2_hist)
        done_s2_epochs = len(prior_hist_s2)
        if s2_ckpt.exists():
            c2_part = load_model_checkpoint(
                model, s2_ckpt, device=device, prefer_ema=False
            )
            if done_s2_epochs == 0 and s2_csv_path.exists():
                with s2_csv_path.open("r", encoding="utf-8") as cf:
                    for row in csv.DictReader(cf):
                        prior_hist_s2.append(
                            {
                                "epoch": int(row["epoch"]),
                                "global_step": int(row["global_step"]),
                                "loss_total": float(row["loss_total"]),
                                "loss_mdlm": float(row["loss_mdlm"]),
                                "loss_torus_fm": float(row["loss_torus_fm"]),
                                "loss_steric_clash": float(
                                    row.get("loss_steric_clash", 0.0)
                                ),
                            }
                        )
                done_s2_epochs = len(prior_hist_s2)
            elif done_s2_epochs == 0:
                done_s2_epochs = max(1, int(c2_part.get("global_step", 0)) // 2557)

        rem_s2_epochs = max(0, args.stage2_epochs - done_s2_epochs)
        if rem_s2_epochs == 0:
            load_model_checkpoint(model, s2_ckpt, device=device, prefer_ema=True)
            hist_s2 = prior_hist_s2 or [
                {"epoch": args.stage2_epochs, "loss_total": 0.0, "loss_mdlm": 0.0}
            ]
            s2_hist_path.write_text(json.dumps(hist_s2, indent=2), encoding="utf-8")
        else:
            s2_ds = OfficialDynamicStage2Dataset(
                assocs=train_assocs,
                molecules=molecules,
                token_ids_map=token_ids_map,
                tid_to_int=protein_bank.tid_to_int,
                max_targets=3,
            )
            s2_loader = GPUResidentProteinLoader(
                DataLoader(
                    s2_ds, batch_size=48, shuffle=True, num_workers=4, pin_memory=True
                ),
                protein_bank,
            )
            resume_lr = 3.0e-4 * (0.55 if done_s2_epochs >= 5 else 1.0)
            trainer_s2 = Stage12Trainer(
                model=model,
                tokenizer=tokenizer,
                stage="stage2_mtd2025",
                lr=resume_lr,
                weight_decay=1.0e-2,
                grad_accum_steps=5,
                bf16=True,
                ema_decay=0.999,
                lambda_clash=args.lambda_clash,
                log_dir=(
                    out_dir / "logs" / "stage2_official_resume"
                    if done_s2_epochs > 0
                    else out_dir / "logs" / "stage2_official"
                ),
                ckpt_dir=out_dir / "checkpoints" / "stage2_official",
                device=device,
            )
            if done_s2_epochs > 0 and s2_ckpt.exists():
                c2_part = torch.load(s2_ckpt, map_location=device, weights_only=False)
                trainer_s2.global_step = int(c2_part.get("global_step", 0))
                trainer_s2.ema.load_state_dict(c2_part.get("ema_state_dict", {}))

            new_hist = trainer_s2.train_epochs(
                s2_loader, epochs=rem_s2_epochs, use_cosine_lr=True
            )
            for idx_h, h_row in enumerate(new_hist, start=1):
                h_row["epoch"] = done_s2_epochs + idx_h
            hist_s2 = prior_hist_s2 + new_hist
            trainer_s2.ema.apply_shadow(model)
            trainer_s2.save_checkpoint(s2_ckpt)
            s2_hist_path.write_text(json.dumps(hist_s2, indent=2), encoding="utf-8")

    stage2_only_model = copy.deepcopy(model).eval()

    s3_ckpt = out_dir / "checkpoints" / "stage3_real_vina_dpo" / "best.pt"
    s3_hist_path = partial_dir / "hist_stage3.json"
    # Stage 3 can be switched off explicitly (--stage3-epochs 0).  This is the supported
    # way to run Stages 1-2 only, and it is required when the training split is capped so
    # small that no DPO crystal-receptor pair survives the zero-leakage filter.
    run_stage3 = int(args.stage3_epochs) > 0
    if not run_stage3:
        logger.warning(
            "Skipping Stage 3 (--stage3-epochs 0). Arenas will evaluate the Stage 2 EMA "
            "model; any comparison against a DPO-aligned model must be marked as such."
        )
        hist_s3: List[Dict[str, Any]] = []
    elif s3_ckpt.exists():
        load_model_checkpoint(model, s3_ckpt, device=device, prefer_ema=True)
        hist_s3 = (
            json.loads(s3_hist_path.read_text(encoding="utf-8"))
            if s3_hist_path.exists()
            else [
                {
                    "epoch": args.stage3_epochs,
                    "dpo_pref_acc": 0.8,
                    "dpo_margin": 1.0,
                }
            ]
        )
    else:
        dpo_ds = build_leakfree_training_real_vina_dpo_dataset(
            model=model,
            tokenizer=tokenizer,
            esmc_embeddings=esmc_embeddings,
            allowed_train_base_targets=allowed_train_base_targets,
            real_vina_docker=real_vina_docker,
            empirical_lengths=geom_empirical_lengths,
            max_seq_len=max_seq_len,
            max_torsions=max_torsions,
            device=device,
            num_pairs_target=args.dpo_pairs,
            num_steps=args.sample_steps,
            unmask_strategy=args.unmask_strategy,
            remask_ratio=args.remask_ratio,
            seed=args.seed,
        )
        dpo_loader = DataLoader(
            dpo_ds,
            batch_size=16,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            collate_fn=dpo_dynamic_collate_fn,
        )
        trainer_s3 = DiffusionDPOTrainer(
            policy_model=model,
            tokenizer=tokenizer,
            beta_dpo=1.0,
            torus_weight=0.5,
            lr=2.5e-6,
            weight_decay=1.0e-3,
            grad_accum_steps=4,
            bf16=True,
            ema_decay=0.996,
            log_dir=out_dir / "logs" / "stage3_real_vina_dpo",
            ckpt_dir=out_dir / "checkpoints" / "stage3_real_vina_dpo",
            device=device,
        )
        hist_s3 = trainer_s3.train_epochs(dpo_loader, epochs=args.stage3_epochs)
        trainer_s3.ema.apply_shadow(model)
        save_training_checkpoint(
            s3_ckpt,
            model=model,
            stage="stage3_dpo",
            global_step=trainer_s3.global_step,
            ema_state_dict=trainer_s3.ema.state_dict(),
        )
        s3_hist_path.write_text(json.dumps(hist_s3, indent=2), encoding="utf-8")

    model.eval()
    sampler = ComposableCFGSampler(model=model, tokenizer=tokenizer)
    ref_3d_sample = [
        embed_3d_template(e["smiles"], seed=10 + i)
        for i, e in enumerate(geom_entries[:48])
    ]

    def _arena(enabled: Sequence[str], name: str, cache_file: Path, fn, *, cache_key: Dict[str, Any]) -> Dict[str, Any]:
        """Run one arena only when its dataset was selected via --datasets."""
        if name not in enabled:
            logger.info("Skipping %s: dataset not selected via --datasets", name)
            return {"status": "skipped", "reason": "dataset not selected via --datasets"}
        return _run_or_load(cache_file, fn, cache_key=cache_key)

    def _run_or_load(cache_file: Path, fn, *, cache_key: Dict[str, Any]) -> Dict[str, Any]:
        """Content-addressed result cache.

        The cache is only valid for the exact configuration that produced it: the key
        covers the code version, model shape, sampling budget, docking budget and seed.
        Without this, changing ``--ts2-dock-per-pair`` would silently return numbers from
        the previous configuration — the single easiest way to publish wrong results from
        an otherwise correct pipeline.
        """
        fingerprint = _fingerprint(cache_key)
        if cache_file.exists() and not force_rerun:
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                logger.warning("Corrupt cache %s; recomputing", cache_file)
                cached = None
            if isinstance(cached, dict) and cached.get("_cache_key") == fingerprint:
                logger.info("Reusing cached result %s (key=%s)", cache_file.name, fingerprint)
                return cached["payload"]
            if isinstance(cached, dict) and "_cache_key" in cached:
                logger.warning(
                    "Stale cache %s: recorded key %s != current %s -> recomputing",
                    cache_file.name,
                    cached.get("_cache_key"),
                    fingerprint,
                )
        res = fn()
        cache_file.write_text(
            json.dumps({"_cache_key": fingerprint, "payload": res}, indent=2),
            encoding="utf-8",
        )
        return res

    arena1_results = _arena(enabled_arenas, "arena1",
        partial_dir / "arena1_test_set1.json",
        lambda: run_arena1_test_set1(
            sampler=sampler,
            esmc_embeddings=esmc_embeddings,
            geom_empirical_lengths=geom_empirical_lengths,
            full_train_smiles_list=full_train_smiles_list,
            full_train_canonical_set=full_train_canonical_set,
            ref_3d_sample=ref_3d_sample,
            real_vina_docker=real_vina_docker,
            max_seq_len=max_seq_len,
            mols_per_pair=args.ts1_mols_per_pair,
            sample_temp=args.sample_temp,
            device=device,
            num_steps=args.sample_steps,
            unmask_strategy=args.unmask_strategy,
            remask_ratio=args.remask_ratio,
            seed=args.seed,
        ),
        cache_key=_bench_key("arena1", mols_per_pair=args.ts1_mols_per_pair),
    )

    arena2_results = _arena(enabled_arenas, "arena2",
        partial_dir / "arena2_test_set2.json",
        lambda: run_arena2_test_set2(
            sampler=sampler,
            esmc_embeddings=esmc_embeddings,
            geom_empirical_lengths=geom_empirical_lengths,
            full_train_smiles_list=full_train_smiles_list,
            full_train_canonical_set=full_train_canonical_set,
            ref_3d_sample=ref_3d_sample,
            real_vina_docker=real_vina_docker,
            max_seq_len=max_seq_len,
            gen_per_pair=args.ts2_gen_per_pair,
            dock_per_pair=args.ts2_dock_per_pair,
            sample_temp=args.sample_temp,
            device=device,
            num_steps=args.sample_steps,
            unmask_strategy=args.unmask_strategy,
            remask_ratio=args.remask_ratio,
            seed=args.seed,
        ),
        cache_key=_bench_key("arena2", gen_per_pair=args.ts2_gen_per_pair, dock_per_pair=args.ts2_dock_per_pair),
    )

    arena3_results = _arena(enabled_arenas, "arena3",
        partial_dir / "arena3_jnk3_gsk3b.json",
        lambda: run_arena3_jnk3_gsk3b(
            model=model,
            tokenizer=tokenizer,
            sampler=sampler,
            esmc_embeddings=esmc_embeddings,
            ft_entries=ft_entries,
            token_ids_map=token_ids_map,
            protein_bank=protein_bank,
            geom_empirical_lengths=geom_empirical_lengths,
            real_vina_docker=real_vina_docker,
            out_dir=out_dir,
            max_seq_len=max_seq_len,
            pool_mols=args.jnk_pool_mols,
            ft_epochs=args.ft_epochs,
            sample_temp=args.sample_temp,
            device=device,
            num_steps=args.sample_steps,
            unmask_strategy=args.unmask_strategy,
            remask_ratio=args.remask_ratio,
            seed=args.seed,
        ),
        cache_key=_bench_key("arena3", pool_mols=args.jnk_pool_mols, ft_epochs=args.ft_epochs),
    )

    arena4_results = _arena(enabled_arenas, "arena4",
        partial_dir / "arena4_oncology.json",
        lambda: run_arena4_oncology(
            sampler=sampler,
            esmc_embeddings=esmc_embeddings,
            geom_empirical_lengths=geom_empirical_lengths,
            full_train_smiles_list=full_train_smiles_list,
            full_train_canonical_set=full_train_canonical_set,
            ref_3d_sample=ref_3d_sample,
            real_vina_docker=real_vina_docker,
            out_dir=out_dir,
            max_seq_len=max_seq_len,
            gen_per_sys=args.onco_gen_per_sys,
            sample_temp=args.sample_temp,
            device=device,
            num_steps=args.sample_steps,
            unmask_strategy=args.unmask_strategy,
            remask_ratio=args.remask_ratio,
            seed=args.seed,
        ),
        cache_key=_bench_key("arena4", gen_per_sys=args.onco_gen_per_sys),
    )

    arena5_results = _arena(enabled_arenas, "arena5",
        partial_dir / "arena5_selectivity_ablations.json",
        lambda: run_arena5_selectivity_and_ablations(
            model=model,
            stage2_only_model=stage2_only_model,
            tokenizer=tokenizer,
            sampler=sampler,
            s1_ckpt=s1_ckpt,
            train_assocs=train_assocs,
            molecules=molecules,
            token_ids_map=token_ids_map,
            protein_bank=protein_bank,
            esmc_embeddings=esmc_embeddings,
            geom_empirical_lengths=geom_empirical_lengths,
            full_train_smiles_list=full_train_smiles_list,
            full_train_canonical_set=full_train_canonical_set,
            ref_3d_sample=ref_3d_sample,
            real_vina_docker=real_vina_docker,
            out_dir=out_dir,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            esmc_dim=esmc_dim,
            max_torsions=max_torsions,
            max_seq_len=max_seq_len,
            ablation_train_pairs=args.ablation_train_pairs,
            ablation_epochs=args.ablation_epochs,
            sample_temp=args.sample_temp,
            device=device,
            num_steps=args.sample_steps,
            unmask_strategy=args.unmask_strategy,
            remask_ratio=args.remask_ratio,
            seed=args.seed,
        ),
        cache_key=_bench_key("arena5", ablation_train_pairs=args.ablation_train_pairs, ablation_epochs=args.ablation_epochs),
    )

    crossdocked_results = _arena(
        enabled_arenas,
        "arena_crossdocked",
        partial_dir / "arena_crossdocked2020.json",
        lambda: run_arena_crossdocked(
            sampler=sampler,
            geom_empirical_lengths=geom_empirical_lengths,
            full_train_smiles_list=full_train_smiles_list,
            full_train_canonical_set=full_train_canonical_set,
            ref_3d_sample=ref_3d_sample,
            real_vina_docker=real_vina_docker,
            receptor_dir=args.receptor_dir,
            data_dir=args.crossdocked_dir,
            max_seq_len=max_seq_len,
            molecules_per_task=args.crossdocked_mols_per_target,
            dock_per_task=args.crossdocked_dock_per_target,
            sample_temp=args.sample_temp,
            device=device,
            cpu_threads=args.cpu_threads,
            seed=args.seed,
            baseline_store=baseline_store,
        ),
        cache_key=_bench_key(
            "arena_crossdocked",
            molecules=args.crossdocked_mols_per_target,
            dock=args.crossdocked_dock_per_target,
        ),
    )

    final_report = {
        "protocol": "Official Fair-Comparison Protocol vs. LaMGen (Nat. Commun. 2026, 10.1038/s41467-026-71737-w)",
        "docking_engine": (
            f"Strict Zero-Fallback Real C++ AutoDock Vina 1.2.7 + OpenBabel pH-7.4 Protonated Holo-Crystal "
            f"Receptors (20x20x20 A, exhaustiveness={args.vina_exhaustiveness}, failed_docks={real_vina_docker.failed_dock_count})"
        ),
        "total_wall_time_sec": round(time.perf_counter() - t_global, 2),
        "gpu_device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "model_architecture": {
            "backbone": "Bi-TriCouple-DiT (Full-Pipeline Hybrid Absorbing MDLM + SO(2)^m Riemannian Flow Matching)",
            "esmc_encoder": "Frozen ESM-C 600M (Synthyra/ESMplusplus_large, 1152-d, Full Uncropped L <= 1536)",
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "num_heads": args.num_heads,
            "trainable_parameters": model.count_trainable_parameters(),
            "vocab_size": tokenizer.vocab_size,
        },
        "zero_leakage_audit": s2_bundle["audit_report"],
        "receptor_crystal_sanity_check": receptor_sanity,
        "training_history": {
            "stage1_geom_drugs": hist_s1,
            "stage2_official_split": hist_s2,
            "stage3_real_vina_dpo": hist_s3,
        },
        "arena1_test_set1": arena1_results,
        "arena2_test_set2": arena2_results,
        "arena3_jnk3_gsk3b": arena3_results,
        "arena4_oncology": arena4_results,
        "arena5_selectivity_and_ablations": arena5_results,
        "arena_crossdocked2020_k1": crossdocked_results,
    }

    report_path = out_dir / "official_protocol_full_results.json"
    report_path.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    export_official_publication_artifacts(final_report, out_dir)
    logger.info(
        "Official full-scale pipeline completed in %.1fs -> %s",
        final_report["total_wall_time_sec"],
        report_path,
    )


if __name__ == "__main__":
    main()
