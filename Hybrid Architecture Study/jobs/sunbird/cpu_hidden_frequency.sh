#!/bin/bash
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=outputs/slurm/%x_%j.out
source jobs/sunbird/common.sh
exec "$STUDY_PYTHON" -u hidden_frequency_run.py "$@"
