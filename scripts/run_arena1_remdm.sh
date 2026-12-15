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
echo "[$(date "+%F %T")] Launching Official Arena 1 (Test Set 1, 20 OOD pairs x 100 mols, 60-step Confidence ReMDM)..."
"$PY" -u -m lamdiff.cli.run_arena1_remdm \
  --ckpt outputs/official_fair_protocol/checkpoints/stage2_official/best.pt \
  --vocab outputs/official_fair_protocol/tokenizer_vocab.json \
  --stage2-bundle data/mtd2025/processed_official_mtd2025_split3937_esmc1152_L1536.pt \
  --tok-cache outputs/official_fair_protocol/token_ids_cache.pt \
  --receptor-dir data/receptors_official_v2 \
  --out-json outputs/official_fair_protocol/diagnostics_v2/arena1_remdm_60_conf_rm10.json \
  --mols-per-pair 100 \
  --num-steps 60 \
  --sample-temp 0.62 \
  --unmask-strategy confidence \
  --remask-ratio 0.10 \
  --vina-exhaustiveness 8 \
  --cpu-threads 16 \
  --seed 42
echo "[$(date "+%F %T")] Official Arena 1 ReMDM COMPLETED!"
