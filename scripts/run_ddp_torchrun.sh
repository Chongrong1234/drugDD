#!/usr/bin/env bash
# Multi-GPU torchrun launcher for LaMDiff three-stage training & evaluation
set -euo pipefail

GPUS="${GPUS:-1}"
CONFIG_DIR="${CONFIG_DIR:-./configs}"

echo "[LaMDiff] Launching ${GPUS}-GPU distributed training pipeline..."
torchrun --standalone --nproc_per_node="${GPUS}" -m lamdiff.cli.train --config-dir "${CONFIG_DIR}"
python -m lamdiff.cli.benchmark_speed
python -m lamdiff.cli.generate_artifacts
