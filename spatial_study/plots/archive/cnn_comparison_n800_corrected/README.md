# N=800 four-operator comparison (seed 321 only)

The corrected SiLU CNN-DeepONet-P uses learning rate 1e-4 and seed 321.
It reached best epoch 1438 and 2.974 K global test RMSE. The failed LR=1e-3
run (epoch 1) is retained separately, never selected by this package.
No new training, parameter sweep or FEM solve is performed here.

## Sunbird2

Upload CNN_Comparison_N800_Corrected.zip to projects/patches and run:

    cd /scratch/$SBATCH_ACCOUNT/$USER/projects/patches
    unzip -n CNN_Comparison_N800_Corrected.zip
    PACKAGE="$PWD/cnn_comparison_n800_corrected"
    cd ../Feature_Learning_CNN
    sbatch "$PACKAGE/export_n800.sh" "$PACKAGE"

Monitor the submitted CPU job and verify COMPLETED with exit 0:0. It
reuses the existing test field caches and checkpoints at N0400 per family,
exports the original quadrature-point interface traces, checks the saved
metrics, and writes projects/N800_Four_Operator_Corrected_Results.tar.gz. The three
original project trees remain separate in the archive. No model weights
or training dataset are included.

## Windows

Download N800_Four_Operator_Corrected_Results.tar.gz using WinSCP from projects.
Put the archive and ZIP in C:\PhD\AI_Thermal_Fluids_Paper\Data
and execute PowerShell:

    cd C:\PhD\AI_Thermal_Fluids_Paper\Data
    Expand-Archive .\CNN_Comparison_N800_Corrected.zip -DestinationPath . -Force
    New-Item -ItemType Directory -Force N800_Corrected_Data
    tar -xf .\N800_Four_Operator_Corrected_Results.tar.gz -C .\N800_Corrected_Data
    py -3 -u .\cnn_comparison_n800_corrected\plot_comparison.py --root .\N800_Corrected_Data\Feature_Learning --fno-c-root .\N800_Corrected_Data\Feature_Learning_FNO_C --cnn-root .\N800_Corrected_Data\Feature_Learning_CNN --out .\Comparison_N800_Corrected

Requires local numpy, pandas, matplotlib. Default full atlas contains all
100 test cases: 200 contour pages and 200 probe pages. Add --selected-only
for six low/median/high cases (three per family), or --metrics-only for
convergence and aggregate plots only. All plots use identical seed and size
for every operator. Do not merge with the N=1600 field archives.

Outputs: training/validation RMSE, time and LR histories, first 100 epochs,
accuracy, physical-region metrics, response gain and alignment, parameter
count, computational cost, geometry-specific errors, peak-temperature
parity, empirical error distributions, temperature and absolute-error
contours, seven temperature/signed-error probes, and raw CSVs. No seed
error bars, since only seed 321 is used. Log/symlog axes separate the two
FNO curves from DeepONet. Contours retain native samples, exact polygon
outline, white cavity, grey unsupported cells, shared physical scales.
FNO boundary curves are reconstructed at the exact saved FEM quadrature
points, while the DeepONet variants evaluate their trunks directly.

The plotting functions and actual archived FNO-P metric data at N=800
were tested locally; the full four-way run requires the actual Sunbird
exports and has not been executed here. The independent
plot_reported_metrics.py regenerates the figure from the four exact
terminal summaries in reported_metrics.csv, without needing the archive.
CNN solid and interface metrics are not yet reported in chat; those CSV
cells remain blank and are obtained from the real archive during full plotting.
