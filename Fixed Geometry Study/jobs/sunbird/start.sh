#!/bin/bash
# Run from "Fixed Geometry Study". Submit fresh data generation and the dependent two-model pipeline.
source jobs/sunbird/common.sh
: "${SBATCH_ACCOUNT:?Set SBATCH_ACCOUNT to your Sunbird allocation}"
config="${1:-study.json}"
mkdir -p outputs/slurm plans
generation=$(sbatch --parsable --account="$SBATCH_ACCOUNT" --job-name=fixed_fem jobs/sunbird/cpu.sh generate --config "$config" --cpu-threads 4)
generation=${generation%%;*}
controller=$(sbatch --parsable --account="$SBATCH_ACCOUNT" --dependency="afterok:$generation" --job-name=fixed_pipeline jobs/sunbird/cpu.sh pipeline --config "$config" --step 0)
controller=${controller%%;*}
echo "FEM generation: $generation | Pipeline controller: $controller"
echo "The pipeline tunes both models, trains five seeds each at N=800 total, and creates the comparison."
