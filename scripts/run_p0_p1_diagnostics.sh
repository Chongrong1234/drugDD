#!/usr/bin/env bash
set -euo pipefail
cd /home/donghui/lichongrong/lamdiff_v2

export LD_LIBRARY_PATH="/home/donghui/.conda/envs/GEM/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/home/donghui/lichongrong/lamdiff_v2/src"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

PY="/home/donghui/lichongrong/lamdiff/.venv/bin/python"
CKPT="outputs/official_fair_protocol/checkpoints/stage2_official/best.pt"
VOCAB="outputs/official_fair_protocol/tokenizer_vocab.json"
BUNDLE="data/mtd2025/processed_official_mtd2025_split3937_esmc1152_L1536.pt"
REC="data/receptors_official_v2"
OUT_DIR="outputs/official_fair_protocol/diagnostics_v2"
mkdir -p "$OUT_DIR"

run_arm() {
  local tag="$1"
  local steps="$2"
  local strat="$3"
  local remask="$4"
  echo "============================================================"
  echo "[$(date "+%F %T")] Launching $tag (steps=$steps, strategy=$strat, remask=$remask)"
  echo "============================================================"
  "$PY" -u -m lamdiff.cli.run_diagnostics \
    --ckpt "$CKPT" \
    --vocab "$VOCAB" \
    --stage2-bundle "$BUNDLE" \
    --receptor-dir "$REC" \
    --eval-targets EGFR HER2 \
    --correct-ids P00533_WT P04626_WT \
    --swapped-ids P14416_WT P56817_WT \
    --num-mols 600 \
    --batch-size 64 \
    --num-steps "$steps" \
    --seq-len 72 \
    --unmask-strategy "$strat" \
    --remask-ratio "$remask" \
    --vina-exhaustiveness 8 \
    --cpu-threads 16 \
    --seed 42 \
    --out-json "$OUT_DIR/diag_target_swap_${tag}.json"
  echo "[$(date "+%F %T")] Finished $tag"
}

run_arm "20_random"     20 random     0.0
run_arm "20_conf_rm10"  20 confidence 0.10
run_arm "60_random"     60 random     0.0
run_arm "60_conf_rm10"  60 confidence 0.10

echo "[$(date "+%F %T")] ALL 4 P0-c'/P1 DIAGNOSTIC ARMS COMPLETED!"
