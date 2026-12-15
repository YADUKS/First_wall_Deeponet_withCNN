#!/bin/bash
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --job-name=interface_export
#SBATCH --output=outputs/slurm/interface_export_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
TAG=first_wall_631869f3694f
PACKAGE="$1"
MODE="$2"
if [ "$MODE" = original ]; then
    ./env/bin/python -u "$PACKAGE/export_interface_probes.py" --operator deeponet
    ./env/bin/python -u "$PACKAGE/export_interface_probes.py" --operator fno --encoding profile
    OUTPUT=../Original_Results_Full.tar.gz
elif [ "$MODE" = coefficients ]; then
    cat "outputs/study_results/$TAG/fno_c_audit_complete.json"
    ./env/bin/python -u "$PACKAGE/export_interface_probes.py" --operator fno --encoding coefficients
    OUTPUT=../FNO_C_Results_Full.tar.gz
else
    echo "Unknown mode: $MODE" >&2; exit 1
fi
# All numerical histories/metrics and seed-321 N=1600 native fields/probes.
# No dataset or model weights are copied.
find "outputs/logs/$TAG" "outputs/study_results/$TAG" -type f \( \
    -name '*.csv' -o -name '*.json' \
    -o -path '*/scale_*_N0800_seed321/predictions/test/*.npz' \
    -o -path '*/scale_*_N0800_seed321/probes/test/*.npz' \) -print0 | \
    tar --null -czf "$OUTPUT.part" -T -
mv "$OUTPUT.part" "$OUTPUT"
ls -lh "$OUTPUT"
