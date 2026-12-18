#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
: "${STUDY_PYTHON:?Set STUDY_PYTHON to your working Python, for example the existing Siren Study/.venv/sunbird312/bin/python}"
if [[ ! -x "$STUDY_PYTHON" ]]; then
    echo "STUDY_PYTHON is not executable: $STUDY_PYTHON" >&2
    exit 1
fi
"$STUDY_PYTHON" -c 'import sys,importlib.util; assert sys.version_info >= (3,10), "Python 3.10+ required; use the working Python 3.12 environment"; missing=[m for m in ("numpy","scipy","torch","ngsolve","matplotlib") if importlib.util.find_spec(m) is None]; assert not missing, "STUDY_PYTHON lacks: "+", ".join(missing)'
export MPLBACKEND=Agg OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" CUBLAS_WORKSPACE_CONFIG=:4096:8
