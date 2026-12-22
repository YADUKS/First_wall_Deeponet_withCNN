#!/bin/bash
#SBATCH --partition=accel_ai
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --output=outputs/slurm/%x_%A_%a_%j.out
source jobs/sunbird/common.sh
child=""
forward_pause() {
    if [[ -n "$child" ]]; then kill -USR1 "$child" 2>/dev/null || true; fi
}
trap forward_pause USR1 TERM
extra=()
if [[ -n "${SLICE_SECONDS:-}" ]]; then extra+=(--slice-seconds "$SLICE_SECONDS"); fi
if [[ -n "${RESERVE_SECONDS:-}" ]]; then extra+=(--reserve-seconds "$RESERVE_SECONDS"); fi
"$STUDY_PYTHON" -u hidden_frequency_run.py run --plan "$1" --device cuda --cpu-threads "$OMP_NUM_THREADS" "${extra[@]}" &
child=$!
# wait can be interrupted by the warning signal; keep waiting for Python to
# finish its epoch and checkpoint, retaining its final exit status (75=paused).
set +e
while true; do
    wait "$child"
    result=$?
    kill -0 "$child" 2>/dev/null || break
done
exit "$result"
