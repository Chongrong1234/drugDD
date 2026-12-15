#!/usr/bin/env bash
# Full-scale multi-dataset run.
#
# Runs every registered dataset whose assets are present (see `--list-datasets`), with one
# seed per invocation.  Repeat with --seed 42 / 2025 / 2026 for the three-seed protocol;
# note that seeds are NOT replicates in the statistical sense — the unit of analysis is the
# target pair / protein.
#
# Usage:
#   ./scripts/run_all_datasets.sh                 # default seed 42
#   SEED=2025 ./scripts/run_all_datasets.sh
#   DATASETS="mtd2025_ts1 mtd2025_ts2" ./scripts/run_all_datasets.sh
set -euo pipefail

cd "$(dirname "$0")/.."

export LD_LIBRARY_PATH="/home/donghui/.conda/envs/GEM/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/src"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR=/tmp/mpl_lamdiff
export PYTHONUNBUFFERED=1

PY="${PY:-/home/donghui/lichongrong/lamdiff/.venv/bin/python}"
DATA="${LAMDIFF_DATA_ROOT:-/home/donghui/lichongrong/lamdiff/data}"
SEED="${SEED:-42}"
DATASETS="${DATASETS:-all-available}"
STAMP="$(date +%Y%m%d_%H%M)"
OUT="${OUT:-/home/donghui/lichongrong/lamdiff/outputs/fulldata_${STAMP}_seed${SEED}}"
LOGDIR="$OUT/logs"

mkdir -p "$OUT" "$LOGDIR" \
         "$OUT/checkpoints/stage1_geom" "$OUT/checkpoints/stage2_official" \
         "$OUT/arena_checkpoints"

echo "== datasets =="
"$PY" -m lamdiff.cli.run_experiment --list-datasets | tee "$LOGDIR/dataset_availability.json"

echo "== running: $DATASETS (seed $SEED) -> $OUT =="
"$PY" -m lamdiff.cli.run_experiment \
  --geom-dir          "$DATA/geom_drugs" \
  --mtd-dir           "$DATA/mtd2025" \
  --official-dir      "$DATA/lamgen_official" \
  --receptor-dir      "$DATA/receptors_official_v2" \
  --crossdocked-dir   "$DATA/crossdocked2020" \
  --out-dir           "$OUT" \
  --datasets          $DATASETS \
  --stage1-epochs 20 --stage2-epochs 20 --stage3-epochs 3 \
  --dpo-pairs 3072 \
  --ts1-mols-per-pair 100 --ts2-gen-per-pair 1000 --ts2-dock-per-pair 1000 \
  --jnk-pool-mols 1200 --onco-gen-per-sys 4000 \
  --crossdocked-mols-per-target 100 --crossdocked-dock-per-target 100 \
  --ablation-train-pairs 48000 --ablation-epochs 5 \
  --sample-temp 0.62 --vina-exhaustiveness 8 --cpu-threads 16 \
  --seed "$SEED" \
  2>&1 | tee "$LOGDIR/run.log"

echo "== done: $OUT =="
echo "manifest: $OUT/run_manifest.json"
echo "results : $OUT/official_protocol_full_results.json"
