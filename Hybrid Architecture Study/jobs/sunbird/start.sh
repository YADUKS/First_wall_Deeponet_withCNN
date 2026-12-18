#!/bin/bash
source jobs/sunbird/common.sh
: "${SBATCH_ACCOUNT:?Set SBATCH_ACCOUNT to your Sunbird allocation}"
mkdir -p outputs/slurm plans
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_prepare jobs/sunbird/cpu.sh pipeline --config "${1:-study.json}"
