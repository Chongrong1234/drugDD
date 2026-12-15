#!/usr/bin/env bash
set -euo pipefail
cd /home/donghui/lichongrong/lamdiff_v2

export LD_LIBRARY_PATH="/home/donghui/.conda/envs/GEM/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/home/donghui/lichongrong/lamdiff_v2/src"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR=/tmp/mpl_lamdiff
export PYTHONUNBUFFERED=1

OLD_OUT="/home/donghui/lichongrong/lamdiff/outputs/official_fair_protocol"
NEW_OUT="/home/donghui/lichongrong/lamdiff/outputs/official_fair_protocol_v2"
mkdir -p "$NEW_OUT/checkpoints/stage1_geom" "$NEW_OUT/checkpoints/stage2_official" "$NEW_OUT/arena_checkpoints"

# Reuse already-trained Stage 1 (20 ep) & Stage 2 (10 ep) checkpoints & caches so Stage 3 P3' DPO + Arenas 1-5 run fresh
ln -sfn "$OLD_OUT/tokenizer_vocab.json"                         "$NEW_OUT/tokenizer_vocab.json"
ln -sfn "$OLD_OUT/token_ids_cache.pt"                           "$NEW_OUT/token_ids_cache.pt"
ln -sfn "$OLD_OUT/checkpoints/stage1_geom/best.pt"              "$NEW_OUT/checkpoints/stage1_geom/best.pt"
ln -sfn "$OLD_OUT/checkpoints/stage2_official/best.pt"          "$NEW_OUT/checkpoints/stage2_official/best.pt"
ln -sfn "$OLD_OUT/arena_checkpoints/hist_stage1.json"           "$NEW_OUT/arena_checkpoints/hist_stage1.json"
ln -sfn "$OLD_OUT/arena_checkpoints/hist_stage2.json"           "$NEW_OUT/arena_checkpoints/hist_stage2.json"
ln -sfn "$OLD_OUT/arena_checkpoints/receptor_sanity_check.json" "$NEW_OUT/arena_checkpoints/receptor_sanity_check.json"

PY="/home/donghui/lichongrong/lamdiff/.venv/bin/python"
echo "[$(date "+%F %T")] Launching Full-Scale Official Fair-Comparison Pipeline V2 (ReMDM 60-step + High-Margin Real-Vina DPO + Arenas 1-5)..."
"$PY" -u -m lamdiff.cli.run_experiment \
  --geom-dir /home/donghui/lichongrong/lamdiff/data/geom_drugs \
  --mtd-dir /home/donghui/lichongrong/lamdiff/data/mtd2025 \
  --official-dir /home/donghui/lichongrong/lamdiff/data/lamgen_official \
  --receptor-dir /home/donghui/lichongrong/lamdiff/data/receptors_official_v2 \
  --out-dir "$NEW_OUT" \
  --stage1-epochs 20 \
  --stage2-epochs 10 \
  --stage3-epochs 3 \
  --dpo-pairs 3072 \
  --ts1-mols-per-pair 100 \
  --ts2-gen-per-pair 1000 \
  --ts2-dock-per-pair 80 \
  --jnk-pool-mols 1200 \
  --onco-gen-per-sys 4000 \
  --ablation-train-pairs 48000 \
  --ablation-epochs 5 \
  --sample-temp 0.62 \
  --vina-exhaustiveness 8 \
  --cpu-threads 16 \
  --seed 42
echo "[$(date "+%F %T")] FULL-SCALE OFFICIAL V2 PIPELINE COMPLETED!"
