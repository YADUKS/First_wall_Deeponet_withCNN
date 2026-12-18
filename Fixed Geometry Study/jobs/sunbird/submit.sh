#!/bin/bash
# Optional individual-stage submission and validation-only selection.
source jobs/sunbird/common.sh
: "${SBATCH_ACCOUNT:?Set SBATCH_ACCOUNT to your Sunbird allocation}"
model="$1"; stage="$2"; plan="$3"; shift 3
mkdir -p outputs/slurm
py="$STUDY_PYTHON"
n=$("$py" run.py plan --model "$model" --stage "$stage" --plan "$plan" "$@")
[[ "$n" =~ ^[1-9][0-9]*$ ]]
job=$(sbatch --parsable --account="$SBATCH_ACCOUNT" --job-name="fixed_${model}_${stage}" --array="0-$((n-1))%${MAX_PARALLEL:-5}" jobs/sunbird/gpu.sh "$plan")
job=${job%%;*}
echo "Training job: $job ($n tasks)"
if [[ "$stage" != final ]]; then
    sbatch --account="$SBATCH_ACCOUNT" --dependency="afterok:$job" --job-name="fixed_${model}_select" jobs/sunbird/cpu.sh select --plan "$plan" --winner "${plan%.json}.winner.json"
fi
