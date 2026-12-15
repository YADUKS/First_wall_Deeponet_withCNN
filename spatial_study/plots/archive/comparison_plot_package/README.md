# First-wall operator comparison — offline plotting

Single command; no neural network weights, no PyTorch, and no FEM regeneration.
Use the exported DeepONet/FNO results from the spatial study (tag
first_wall_631869f3694f). The program checks the original dataset checksum,
matched case identities, train sizes, seeds, checkpoint hashes and complete
training histories before plotting. It expects 25 scaling models per operator.
The SDF normalization is checked at each matched training size, not across sizes.

## Windows

1. Extract the Sunbird results archive into C:\PhD\AI_Thermal_Fluids_Paper\Data.
   The extracted folder must contain outputs/logs and outputs/study_results
   (nested inside other folders is also supported).
2. Extract this plotting package in the same Data directory.
3. Open PowerShell:

```powershell
cd C:\PhD\AI_Thermal_Fluids_Paper\Data
py -3 -c "import numpy, pandas, matplotlib"
```

Only if those imports fail, install the missing dependencies in the local Python
environment with:
`py -3 -m pip install numpy pandas matplotlib`.

Then run (the script is inside the extracted package):

```powershell
py -3 .\comparison_plot_package\plot_comparison.py --root . --out .\Comparison_Figures --atlas
```

If the archive is still compressed, use Windows tar first (change filename
if necessary):
`tar -xf DeepONet_FNO_Results.tar.gz`.
Do not extract repeatedly into an existing results folder with different data.
If more than one matching study exists under Data, use the precise extracted
folder for --root.

Linux/Sunbird: run with the already installed Python, passing the project root
or exported outputs folder to --root. The script does not require GPU resources.

## Generated results

- 01: Epoch and wall-clock convergence (temperature RMSE in K).
- 02: Validation convergence at all five dataset sizes.
- 02b: Actual normalized MSE loss histories.
- 03: Accuracy scaling (global RMSE, relative L2, peak error).
- 04: Solid, near-interface and interface error scaling.
- 05: Paired heat-flux response gain, alignment and relative L2.
- 06: Training plus validation time, median epoch time, time to best epoch.
- 07: Empirical error distributions (100 held-out cases, averaged over seeds).
- 08: FEM versus predicted peak temperature, signed peak error.
- 09: Operating-condition and response scatter plots.
- 09b: Response gain parity and response fidelity distributions.
- 09c: Separate geometry-family learning curves.
- 10: Circular and rectangular contour plates: three matched cases each,
  their imposed wall flux profiles, FEM, both predictions and both absolute errors.
- 11: Probe profiles at the heated wall and vertical/horizontal centrelines
  through the cavity centre; no lines interpolate across cavity interiors.
- 13: Optional 100-page full test contour atlas with --atlas.

Individual figures are PDF and 300 dpi PNG. Each PDF has vector text and axes
with rasterized field layers to control file size. CSVs contain actual plotted
convergence histories, per-case and per-seed metrics, scaling means and sample
standard deviations, selected fields, wall flux and probe values. These CSVs
can also be used with PGFPlots/TikZ for final typesetting.
Both methods use the same held-out cases and the same color scale within each
contour plate, separately for temperature and absolute error. Coolwarm is the
blue-to-red map, and the void is white. Fixed seed 321 is used for fields and
highlighted during training; other four seeds are faint convergence traces.
No run is extended past early stopping. Case selection uses the symmetric
average of both models' RMSE across the same cases at seed 321 and N=1600;
this is a descriptive low/median/high error comparison, not model selection.
N is the total number of training cases across both geometry families.
Scaling error bars are sample SD across five seeds, not confidence intervals.
Convergence time is cumulative synchronized training + validation, not queue
time or total wall clock including setup/checkpoint writes. Incomplete timing
is omitted, not estimated. Hardware identity is retained in per_seed_results.csv;
verify matching GPU models before drawing conclusions on speed.
If response ratios are undefined they are not assigned artificial zeros;
valid case counts are retained.

Contours require the originally exported per-case NPZ prediction fields in
scale_deeponet_N0800_seed321/predictions/test and
scale_fno_N0800_seed321/predictions/test. The optional --atlas produces every
held-out case. If field caches are missing, nonfield plots can still be
generated with --metrics-only. There is no model inference in this code.
If a validation check fails, stop and inspect the named run; do not bypass it.

## Verification

The numerical and plotting pipeline was exercised against all 25 archived
real FNO scaling runs, including their original losses and test data.
The field rendering was tested with temporary synthetic arrays solely as
a software smoke test; no synthetic scientific results are included.
The final DeepONet files remain on the user's computer, so the two-model
comparison and real cached fields are verified when you run the program.
