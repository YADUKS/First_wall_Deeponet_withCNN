#!/bin/bash
# From spatial_study. Each invocation submits ONE stage and its validation-only selector.
set -euo pipefail
: "${SBATCH_ACCOUNT:?Set SBATCH_ACCOUNT to your Sunbird allocation}"
model="$1"; stage="$2"; plan="$3"; shift 3
mkdir -p outputs/slurm
py="${STUDY_PYTHON:-$PWD/env/bin/python}"
n=$("$py" run.py plan --model "$model" --stage "$stage" --plan "$plan" "$@")
[[ "$n" =~ ^[1-9][0-9]*$ ]]
job=$(sbatch --parsable --account="$SBATCH_ACCOUNT" --job-name="${model}_${stage}" --array="0-$((n-1))%${MAX_PARALLEL:-5}" jobs/sunbird/gpu.sh "$plan")
job=${job%%;*}
echo "Training job: $job ($n tasks)"
if [[ "$stage" != scaling ]]; then
    sbatch --account="$SBATCH_ACCOUNT" --dependency="afterok:$job" --job-name="${model}_select" jobs/sunbird/cpu.sh select --plan "$plan" --winner "${plan%.json}.winner.json"
fi
