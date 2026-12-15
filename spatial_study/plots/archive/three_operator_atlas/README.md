# Full test-case atlas — DeepONet, FNO-P and FNO-C

Postprocess the completed studies. No retraining, dataset generation or FEM solve.
The original project contains DeepONet and the profile-conditioned FNO (FNO-P);
the isolated coefficient-conditioned FNO project contains FNO-C.

## 1. Export the data on Sunbird2

Upload Three_Operator_Full_Atlas.zip via WinSCP to
/scratch/$SBATCH_ACCOUNT/$USER/projects/patches/. Then execute:

    cd /scratch/$SBATCH_ACCOUNT/$USER/projects/patches
    unzip -n Three_Operator_Full_Atlas.zip
    PACKAGE="$PWD/three_operator_atlas"
    cd ../Feature_Learning
    sbatch "$PACKAGE/export_study.sh" "$PACKAGE" original
    cd ../Feature_Learning_FNO_C
    sbatch "$PACKAGE/export_study.sh" "$PACKAGE" coefficients
    squeue -u "$USER"

These CPU jobs export new cavity-boundary traces using the saved models and
original FEM quadrature cache. All original results remain unchanged. The FNO-C
completion marker must exist. The original and FNO-C jobs should both complete
successfully. Check their job IDs with sacct and examine their logs under
outputs/slurm/interface_export_<jobid>.out in the respective project.

    ls -lh /scratch/$SBATCH_ACCOUNT/$USER/projects/{Original_Results_Full,FNO_C_Results_Full}.tar.gz

Download both archives from /scratch/$SBATCH_ACCOUNT/$USER/projects/ using WinSCP.
They contain CSV/JSON histories and metrics for all 75 scaling runs and
native predictions and cavity probes for the 100 test cases from seed 321,
N=800 per geometry family (1600 total). No training dataset or model weights
are copied. Do not merge the two archives into one outputs tree.

## 2. Windows — produce all plots locally

Place the two archives and this ZIP in C:\PhD\AI_Thermal_Fluids_Paper\Data.
From PowerShell:

    cd C:\PhD\AI_Thermal_Fluids_Paper\Data
    Expand-Archive .\Three_Operator_Full_Atlas.zip -DestinationPath .
    New-Item -ItemType Directory -Force Original_Results_Full,FNO_C_Results_Full
    tar -xf .\Original_Results_Full.tar.gz -C .\Original_Results_Full
    tar -xf .\FNO_C_Results_Full.tar.gz -C .\FNO_C_Results_Full
    py -3 -c "import numpy, pandas, matplotlib"
    py -3 -u .\three_operator_atlas\plot_three_operators.py --root .\Original_Results_Full --fno-c-root .\FNO_C_Results_Full --out .\Comparison_Full

If Python dependencies are missing, install numpy, pandas, matplotlib in the
local Python environment. No LaTeX, PyTorch or NGSolve required on Windows.
The full atlas is the default. It may take time; progress prints one line
per completed case and each atlas PDF closes when production finishes.
Use --selected-only for a quicker six-case check, or --metrics-only to omit
field and probe plots. Other --seed values require separate field and
interface exports for that seed (archive script exports only seed 321).

## 3. Outputs

* 13_full_test_contour_atlas.pdf: all 100 held-out cases, two pages each:
  imposed wall heat flux, FEM / DeepONet / FNO-P / FNO-C temperatures;
  and absolute pointwise errors of all three models against FEM.
* 14_full_test_probe_atlas.pdf: all 100 cases, two pages each (temperatures
  and signed errors). Seven probes: vertical and horizontal grid centreline
  through nearest native samples to the cavity centre, heated wall, bottom
  wall, left wall, right wall, and complete cavity-interface arclength.
  Cavity gaps remain missing values. Each figure includes the FEM reference
  field with the centreline locations. The interface uses the exact cached
  FEM boundary quadrature nodes and weights.
* Six low/median/high cases (three per family): compact contour summary
  plates and individual temperature and signed-error probe figures in both
  vector PDF and 600 dpi PNG.
* Training and validation loss/RMSE convergence, convergence at all five
  training sizes, elapsed-time convergence (where available), training cost,
  test RMSE and relative L2, near-interface/solid/interface accuracy, peak
  temperature error, paired flux-response error/gain/alignment, operating
  condition dependency and geometry-family scaling.
* csv/: all run, epoch and case metrics, paired errors, seed statistics,
  contour fields, geometry, native triangle connectivity, imposed wall
  profiles and raw probe coordinates/values/signed and absolute errors.
  These can be independently plotted in PGFPlots/TikZ.

## 4. Data fidelity and plotting conventions

* A fixed common seed (321) and full dataset size (N=1600) are used for all
  contour/probe pages, not the best test-performing seed. All five seeds
  and five training sizes per model enter the aggregate performance figures.
* The original physical evaluation uses DeepONet direct trunk queries at
  cavity Gauss nodes, and the FNO cavity-visible reconstruction stencil
  from native Cartesian samples. The export repeats these operations,
  verifies agreement with the saved interface RMSE, and records the
  numerical tolerance (0.005 K DeepONet CPU vs GPU; 0.001 K FNO). FNO
  interface curves are reconstructed, not native predictions at the
  boundary. Neither model is trained again. Outer-wall and centreline
  traces use original shared Cartesian samples without extrapolation.
* Viridis, shared temperature and absolute-error scales per case,
  white cavities, exact black polygon outlines, physically equal aspect,
  numerical ticks and consistent model markers and line styles.
* Only native grid triangles with three solid sample vertices and no
  intersection with the cavity interior are retained, using the separating
  axis test. Linear interpolation is used solely for filled contours.
  No smoothing or extrapolation to fill unsampled strips; such strips
  are explicitly grey. Geometry is the original polygon, not an ideal
  replacement circle or rectangle. The interface curves use the original
  quadrature data instead of estimating them from these display contours.
* The program independently checks all 75 scaling runs, matching dataset
  and checkpoint digests, split/case identities, normalization, architecture,
  test metrics and native grid RMSE for each plotted case. FNO-C has 9 input
  channels, FNO-P has 5. No test set is used to select checkpoints.
* Six illustrative summary cases are ranked by mean grid RMSE across all
  three models separately for each family; this is descriptive visualization,
  not model selection. The full atlas avoids selection bias.
* The code has been checked against the available archived FNO-P metrics
  (25 runs) and the new probe rendering was software-tested using temporary
  illustrative arrays. The actual Sunbird export and full three-model
  numbers require the completed cluster data; these were not available
  directly for execution here.
