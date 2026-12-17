#!/bin/bash
# Automatic: read-only preparation -> 12 tuning runs -> selection -> 5 final runs -> comparison.
source jobs/sunbird/common.sh
: "${SBATCH_ACCOUNT:?Set SBATCH_ACCOUNT to your Sunbird allocation}"
mkdir -p outputs/slurm plans
sbatch --account="$SBATCH_ACCOUNT" --job-name=hybrid_pipeline jobs/sunbird/cpu.sh pipeline --config "${1:-study.json}" --step 0
