#!/usr/bin/env bash
#SBATCH --job-name=lamdiff_mtd2025
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm_%j.out

set -euo pipefail

export DATA_ROOT="${DATA_ROOT:-./data}"
export OMP_NUM_THREADS=8

mkdir -p logs
GPUS=4 bash scripts/run_ddp_torchrun.sh
