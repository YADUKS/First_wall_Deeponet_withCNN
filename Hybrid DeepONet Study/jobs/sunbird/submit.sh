#!/bin/bash
# Individual stages: submit.sh tune PLAN or submit.sh final PLAN --winner WINNER.
source jobs/sunbird/common.sh
: "${SBATCH_ACCOUNT:?Set SBATCH_ACCOUNT to your Sunbird allocation}"
stage="$1"; plan="$2"; shift 2
mkdir -p outputs/slurm plans
n=$("$STUDY_PYTHON" run.py plan --stage "$stage" --plan "$plan" "$@")
[[ "$n" =~ ^[1-9][0-9]*$ ]]
job=$(sbatch --parsable --account="$SBATCH_ACCOUNT" --job-name="hybrid_${stage}" --array="0-$((n-1))%${MAX_PARALLEL:-5}" jobs/sunbird/gpu.sh "$plan")
job=${job%%;*}
echo "Hybrid $stage array: $job ($n tasks)"
if [[ "$stage" == tune ]]; then
    sbatch --account="$SBATCH_ACCOUNT" --dependency="afterok:$job" --job-name=hybrid_select jobs/sunbird/cpu.sh select --plan "$plan" --winner plans/hybrid.winner.json
fi
