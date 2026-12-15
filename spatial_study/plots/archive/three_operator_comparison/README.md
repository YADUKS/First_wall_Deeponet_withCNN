# Three-operator comparison: DeepONet, FNO-P and FNO-C

Run offline on the exported data. No FEM or model weights are loaded.

## Export the newly completed FNO-C study

On Sunbird2:

    cd /scratch/$SBATCH_ACCOUNT/$USER/projects/Feature_Learning_FNO_C
    TAG=first_wall_631869f3694f
    cat "outputs/study_results/$TAG/fno_c_audit_complete.json"
    find "outputs/logs/$TAG" "outputs/study_results/$TAG" -type f \( -name '*.csv' -o -name '*.json' -o -path '*/scale_fno_N0800_seed321/predictions/test/*.npz' \) -print0 | tar --null -czf ../FNO_C_Results.tar.gz -T -
    ls -lh ../FNO_C_Results.tar.gz

The last command creates a separate archive in projects. Use WinSCP to
download it. Do not merge its outputs tree into the original archive.
The original DeepONet/FNO-P export must include its seed-321 cached fields
for N0800 per family (N=1600 total). The script also accepts --metrics-only
when fields are unavailable. If the audit marker is missing, establish
completion before making comparison plots.

## Windows

Extract both results into separate directories, e.g. in
C:\PhD\AI_Thermal_Fluids_Paper\Data:

    Data/
      Original_Results/outputs/...       DeepONet and FNO-P
      FNO_C_Results/outputs/...           FNO-C
      three_operator_comparison/         this package

From PowerShell in Data, test the Python dependencies:
    py -3 -c "import numpy, pandas, matplotlib"

Install missing dependencies locally if necessary. Then run:

    py -3 .\three_operator_comparison\plot_three_operators.py --root .\Original_Results --fno-c-root .\FNO_C_Results --out .\Comparison_Three

Use actual extracted folder names if different. The original results and
coefficient results must be separate. Add --atlas to optionally render the
200-page full test atlas (100 cases, one prediction and one error page each).
--seed selects a common seed for contour fields; the default 321 matches the
export instructions. Other seeds require their own saved fields.

## Plotting policy

* Viridis, a perceptually ordered sequential map for temperature and
  nonnegative absolute error; white cavities; exact black polygon boundary.
* The original 96-segment boundary generator is included unchanged; the
  geometry fingerprint and solid mask are independently checked.
* Only native grid triangles with three solid sample vertices and no
  intersection with the cavity interior are retained. The intersection test
  uses separating axes of both triangles and the convex polygon.
* Filled contours use piecewise linear interpolation between those samples
  solely for rendering. No values are added to the dataset, no smoothing or
  extrapolation to the cavity interface is applied. The exact polygon is
  drawn as a vector path. Where the grid cannot support triangles to the
  interface, the uncovered solid strip is explicitly grey; fluid is white.
  This avoids making up temperatures at the boundary or connecting through
  the void. Physical interface RMSE comes from saved quadrature CSVs, not
  from these display contours.
* Original exported grid RMSE is independently recomputed before each
  contour; all models for a case share the same native nodes, reference,
  mask, geometry, loading and seed. Error panels share a common 0-based
  colorbar per case; prediction panels use one common temperature scale
  per case. No clipping to percentile or per-model scaling.
* Case selection is symmetric: lowest, upper-median and highest mean grid
  RMSE across the three models at N=1600 seed 321 for each geometry family.
  This is descriptive test visualization, not selection of trained models.
* Compact sans-serif fonts, physically equal contour aspect ratio, 5 mm major
  and 1 mm minor ticks, inward ticks, black isolines with numeric labels,
  one field-unit colorbar and an imposed heat-flux profile per case.
* Output PDF and 600 dpi PNG; selected fields, polygon vertices, accepted
  triangle connectivity (zero-based row-major indices), profiles, metrics
  and raw losses exported as CSV for independent plotting and TikZ.

The program validates all 75 scaling runs (25 per method), dataset digest,
case identity, checkpoint metadata, 100 paired test cases, normalization
and training history. The coefficient run shares disk names with FNO-P but
is read from a different root and must have 9 input channels vs 5 for FNO-P.
The code was exercised on the archived 25 real FNO-P scaling runs; three-way
field rendering and geometric intersection checks were software-tested on
temporary illustrative arrays only. No illustrative data are included in
the delivered package. The new numerical comparison is generated from the
actual local exports when the user runs the script.
