#!/bin/bash
#SBATCH --partition=accel_ai
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=outputs/slurm/%x_%A_%a.out
source jobs/sunbird/common.sh
exec "$STUDY_PYTHON" -u run.py run --plan "$1" --device cuda --cpu-threads "$OMP_NUM_THREADS"
