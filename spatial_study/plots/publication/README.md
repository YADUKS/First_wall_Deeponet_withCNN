# N=800 three-operator comparison (seed 321 only)

The corrected SiLU CNN-DeepONet uses learning rate 1e-4 and seed 321.
It reached best epoch 1438 and 2.974 K global test RMSE. The failed LR=1e-3
run (epoch 1) is retained separately, never selected by this package.
FNO-P (full spatial profile input) is omitted from every new comparison.
FNO is conditioned on the five Fourier coefficients.
CNN-DeepONet retains its spatial-profile input; DeepONet uses coefficients.
Previously trained FNO-P results are preserved and not deleted.
No new training, parameter sweep or FEM solve is performed here.

## Replot existing results (recommended)

If N800_Final_Data has already been extracted, no cluster work or data
extraction is needed. Extract this ZIP over the previous script folder,
and run the Windows plot command below, using a fresh output directory
Comparison_N800_Final_Relabelled.

## Sunbird2 (only if data not yet exported)

Upload N800_Final_Comparison_CNN_DeepONet.zip to projects/patches and run:

    cd /scratch/$SBATCH_ACCOUNT/$USER/projects/patches
    unzip -n N800_Final_Comparison_CNN_DeepONet.zip
    PACKAGE="$PWD/cnn_comparison_n800_final"
    cd ../Feature_Learning_CNN
    sbatch "$PACKAGE/export_n800.sh" "$PACKAGE"

Monitor the submitted CPU job and verify COMPLETED with exit 0:0. It
reuses the existing test field caches and checkpoints at N0400 per family,
exports the original quadrature-point interface traces, checks the saved
metrics, and writes projects/N800_Final_Three_Operator_Results.tar.gz. The three
project trees remain separate in the archive. No model weights
or training dataset are included.

## Windows

Download N800_Final_Three_Operator_Results.tar.gz using WinSCP from projects.
Put the archive and ZIP in C:\PhD\AI_Thermal_Fluids_Paper\Data
and execute PowerShell:

    cd C:\PhD\AI_Thermal_Fluids_Paper\Data
    Expand-Archive .\N800_Final_Comparison_CNN_DeepONet.zip -DestinationPath . -Force
    New-Item -ItemType Directory -Force N800_Final_Data
    tar -xf .\N800_Final_Three_Operator_Results.tar.gz -C .\N800_Final_Data
    py -3 -u .\cnn_comparison_n800_final\plot_comparison.py --root .\N800_Final_Data\Feature_Learning --fno-c-root .\N800_Final_Data\Feature_Learning_FNO_C --cnn-root .\N800_Final_Data\Feature_Learning_CNN --out .\Comparison_N800_Final_Relabelled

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
error bars, since only seed 321 is used. Log/symlog axes distinguish the three operators. Contours retain native samples, exact polygon
outline, white cavity, grey unsupported cells, shared physical scales.
FNO boundary curves are reconstructed at the exact saved FEM quadrature
points, while the DeepONet variants evaluate their trunks directly.

The plotting functions and actual archived FNO-P metric data at N=800
were tested locally; the full three-way run requires the actual Sunbird
exports and has not been executed here. The independent
plot_reported_metrics.py regenerates the figure from the three exact
terminal summaries in reported_metrics.csv, without needing the archive.
CNN solid and interface metrics are not yet reported in chat; those CSV
cells remain blank and are obtained from the real archive during full plotting.

## Optional: all existing scaling plots, without FNO-P

The preceding workflow is the three-model comparison at N=800, seed 321.
For the 5-size, 5-seed scaling comparison, use the earlier locally extracted
Original_Results_Full and FNO_C_Results_Full directories:

    py -3 -u .\cnn_comparison_n800_final\plot_scaling_coeff_only.py --root .\Original_Results_Full --fno-c-root .\FNO_C_Results_Full --out .\Scaling_Coefficients_Only --metrics-only

This generates DeepONet and FNO curves only, with the original five-seed
statistics. CNN-DeepONet has one training size and one seed, so no scaling
curve or uncertainty bar is fabricated for it. Omit --metrics-only to also
replot the selected N=1600 contour/probe figures using the old field export.
