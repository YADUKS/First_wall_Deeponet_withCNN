#!/bin/bash
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --job-name=compare_n800_corrected
#SBATCH --output=outputs/slurm/compare_n800_corrected_%j.out
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd "$SLURM_SUBMIT_DIR"
PACKAGE="$(realpath "$1")"
PROJECTS="$(dirname "$PWD")"
TAG=first_wall_631869f3694f
cd "$PROJECTS/Feature_Learning"
./env/bin/python -u "$PACKAGE/export_probes_n800.py" --operator deeponet
./env/bin/python -u "$PACKAGE/export_probes_n800.py" --operator fno
cd "$PROJECTS/Feature_Learning_FNO_C"
./env/bin/python -u "$PACKAGE/export_probes_n800.py" --operator fno --encoding coefficients
cd "$PROJECTS/Feature_Learning_CNN"
./env/bin/python -u "$PACKAGE/export_probes_n800.py" --operator deeponet --cnn
cd "$PROJECTS"
# Separate original and new project trees. Include only the selected run.
paths=()
for pair in 'Feature_Learning:deeponet' 'Feature_Learning:fno' 'Feature_Learning_FNO_C:fno' 'Feature_Learning_CNN:cnn_profile'; do
    project="${pair%:*}"
    method="${pair#*:}"
    name="scale_${method}_N0400_seed321"
    if [[ "$method" == cnn_profile ]]; then name="${name}_lr1e4"; fi
    paths+=("$project/outputs/logs/$TAG/$name" "$project/outputs/study_results/$TAG/$name")
done
# No checkpoints or training datasets.
find "${paths[@]}" -type f \( -name '*.csv' -o -name '*.json' \
    -o -path '*/predictions/test/*.npz' -o -path '*/probes/test/*.npz' \) -print0 | \
    tar --null -czf N800_Four_Operator_Corrected_Results.tar.gz.part -T -
mv N800_Four_Operator_Corrected_Results.tar.gz.part N800_Four_Operator_Corrected_Results.tar.gz
ls -lh N800_Four_Operator_Corrected_Results.tar.gz
