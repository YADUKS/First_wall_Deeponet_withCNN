#!/bin/bash
# Manual stage route: tune PLAN, or final PLAN --winner WINNER.
source jobs/sunbird/common.sh
: "${SBATCH_ACCOUNT:?Set SBATCH_ACCOUNT to your Sunbird allocation}"
stage="$1"; plan="$2"; shift 2
mkdir -p outputs/slurm plans
"$STUDY_PYTHON" run.py plan --stage "$stage" --plan "$plan" "$@"
"$STUDY_PYTHON" run.py submit --plan "$plan"
