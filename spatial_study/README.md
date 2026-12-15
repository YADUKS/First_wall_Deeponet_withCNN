# Spatial first-wall heat-transfer operator study

A single implementation of **DeepONet, CNN-DeepONet and FNO** for the steady
temperature field of a parameterised helium-cooled EUROFER wall. This directory
is the December spatial-load study; the repository root preserves Yadu's
earlier uniform-flux study and its original instructions. Do not mix their datasets.

## Physics and input encoding

- Plate: 36 × 21 mm. One circle (diameter 8–14 mm) or one rounded rectangle
  (width 8–14 mm, height 6–12 mm, corner radius 1 mm); position and, for
  rectangles, rotation vary. Minimum clearance 1.6 mm.
- Constant solid conductivity 28.3 W/(m K). The top receives an inward
  prescribed heat flux with two Fourier harmonics, five coefficients
  `[q0,a1,b1,a2,b2]`, pointwise bounded by 0.2–0.5 MW/m². Other
  exterior surfaces are insulated. Channel convection uses smooth Colebrook
  friction and Gnielinski with hydraulic diameter 4A/P. Helium properties
  and bulk temperature (300 K) are fixed; mass flow varies from 0.01 to
  0.10 kg/s per channel. No fluid PDE or irradiation evolution is solved.
- NGSolve H1 order 2, maxh 0.8 mm; sample the solid solution on 128 × 96
  Cartesian points. Native FEM coordinates, connectivity, and held-out
  quadrature data are retained. The SDF is positive in solid.
- Scrambled Halton jointly samples geometry, mass flow and the five flux
  coefficients (9 dimensions for circles, 11 for rectangles); seed 42.
  Separate scrambles for each family and role. The training pool contains
  800 cases **per family**, validation 50 and test 50 per family: 1800 total.
  Scaling uses nested training prefixes N=100,200,400,800,1600 total.
  Parameter selection is validation-only. The solid mask excludes cavity values
  from the loss. Normalisation uses the training pool (SDF statistics use the
  selected subset); convert normalized temperature back to kelvin.

| Operator | Branch / input | Trunk / output |
|---|---|---|
| DeepONet | flattened SDF plus mass flow and five flux coefficients (12,294 inputs) | x,y,local SDF; latent inner product |
| CNN-DeepONet | 5×96×128: SDF, x, y, broadcast mass flow, evaluated q(x) repeated along y | x,y,local SDF; latent inner product |
| FNO | 9×96×128: SDF, x, y, mass flow and five flux coefficients, broadcast | Fourier blocks; scalar field |

CNN branch: 24,32,48,64,96 channels with stride-2 downsamples after the
first stage, depthwise residual convolution, GroupNorm, SiLU, flatten and
192-to-128 latent projection. The successful CNN run used GELU trunk
(4×40), LR=1e-4, seed 321, N=800 total. This is a fixed experiment; the
LR=1e-3 epoch-1 failure is not the published result.
The FNO profile-input ablation is excluded from the publication comparison.

## 1. Sunbird2: account, clone and environment

Run from a login node. Replace only the allocation string with your project's
actual allocation (use `sacctmgr show assoc where user=$USER format=Account,Partition`
or your HPC allocation details); **do not copy another user's account or username**.

```bash
export SBATCH_ACCOUNT=YOUR_ALLOCATION
export PROJECTS="/scratch/$SBATCH_ACCOUNT/$USER/projects"
mkdir -p "$PROJECTS"
cd "$PROJECTS"
git clone https://github.com/prajwal1798/First_wall_DeepONet_Surrogate.git
cd First_wall_DeepONet_Surrogate/spatial_study
mkdir -p outputs/slurm plans
```

Activate your supported Python module/environment. For example, use a Python
3.12 environment (choose the actual installed module via `module avail python`):

```bash
python3 -m venv env
source env/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
export STUDY_PYTHON="$PWD/env/bin/python"
export MAX_PARALLEL=5
"$STUDY_PYTHON" -c 'import torch,ngsolve,numpy,scipy; print(torch.__version__,scipy.__version__)'
```

Use a site-supported wheel/mirror or existing environment if external downloads
are unavailable. Set STUDY_PYTHON to its absolute interpreter path. Check
`sinfo` and `sacctmgr`; CPU/GPU wrappers default to compute/accel_ai and A100,
4 CPU cores, 24 h. Edit resource directives or submit with Slurm overrides
if your allocation differs. GPU training must not be run on login nodes.
The scripts do not specify any particular user's account. Environment
variables must be set again in a new login shell.

## 2. Generate the shared FEM dataset (CPU job, once)

```bash
sbatch --account="$SBATCH_ACCOUNT" jobs/sunbird/cpu.sh generate --config study.json --cpu-threads 4
squeue -u "$USER"
```

Wait for COMPLETED / 0:0; inspect outputs/slurm. Generation validates energy
balance and caches cases; safely rerun after interruption. All operators use
the same dataset.npz (and FE cache paths). A pre-existing compatible
`data_root` may be set in study.json, but do not overwrite an old dataset.
The default case tag is first_wall_631869f3694f. Dataset hashes are checked
against all model plans and metrics. A regenerated dataset can have a different
file hash; do not pretend it is the original archived dataset.

## 3. Independent tuning jobs

Each invocation submits **one** stage's independent GPU array and a dependent
CPU selection job. Wait for completion before using its winner. No stage
automatically launches the next training stage. Each plan freezes the complete
settings and dataset hash. `--winner` imports the preceding validated
architecture/LR; omit it to use study.json defaults. To run any stage in
isolation, simply omit --winner. Never reuse a changed plan filename.

### 3A. Activation only

Fixed hidden depth/width and initial LR while varying activation.

```bash
bash jobs/sunbird/submit.sh deeponet activation plans/d_act.json
bash jobs/sunbird/submit.sh fno activation plans/f_act.json --activations tanh gelu silu relu
```

FNO in the historical experiment used GELU only; the four-way FNO comparison
above is optional and new. CNN branch is fixed SiLU; optional CNN activation
tuning changes **trunk** activation only:
`bash jobs/sunbird/submit.sh cnn activation plans/c_act.json`.

### 3B. Layers and neurons (architecture only)

DeepONet: 5 depths × 5 widths. FNO: Fourier blocks × channel width.
CNN: optional trunk-depth/width only; branch architecture remains fixed.

```bash
bash jobs/sunbird/submit.sh deeponet architecture plans/d_arch.json --winner plans/d_act.winner.json
bash jobs/sunbird/submit.sh fno architecture plans/f_arch.json --winner plans/f_act.winner.json
```

### 3C. FNO Fourier modes only

```bash
bash jobs/sunbird/submit.sh fno modes plans/f_modes.json --winner plans/f_arch.winner.json
```

### 3D. Learning-rate tuning only

```bash
bash jobs/sunbird/submit.sh deeponet lr plans/d_lr.json --winner plans/d_arch.winner.json
bash jobs/sunbird/submit.sh fno lr plans/f_lr.json --winner plans/f_modes.winner.json
```

Candidates are defined in study.json (LR: 3e-4,1e-3,3e-3). The maximum
training budget used for the historical tuning runs was 5000 epochs, with
early stopping. Adjust `tuning_epochs` only for a new experiment. Tuning
size is 200 cases per family; tuning seed 123. Candidate ranking is the
mean per-case validation relative L2, not test RMSE. Selection JSON contains
all candidate scores and the winner. Checkpoint selection is lowest
validation masked MSE. Optional CNN LR tuning is not required for the fixed
comparison; include 1e-4 among the candidates if undertaking a new study.

### Historical joint grid alternative

The sequential activation/architecture procedure above is a new economical
design, **not the original joint-grid design**. To reproduce the original
search structure (all activation/depth/width combinations, then FNO modes,
then LR), instead run:

```bash
bash jobs/sunbird/submit.sh deeponet joint-grid plans/d_joint.json
bash jobs/sunbird/submit.sh fno joint-grid plans/f_joint.json --activations gelu
# after joint grids finish:
bash jobs/sunbird/submit.sh deeponet lr plans/d_joint_lr.json --winner plans/d_joint.winner.json
bash jobs/sunbird/submit.sh fno modes plans/f_joint_modes.json --winner plans/f_joint.winner.json
# after mode selection:
bash jobs/sunbird/submit.sh fno lr plans/f_joint_lr.json --winner plans/f_joint_modes.winner.json
```

Actual historical settings/winners should be checked against the original
training_summary.json before claiming exact reproduction. No hard-coded FNO
winner is inferred from the old profile-input ablation.

## 4. Dataset scaling and fixed CNN run

```bash
# Only after the corresponding winner files exist:
bash jobs/sunbird/submit.sh deeponet scaling plans/d_scale.json --winner plans/d_lr.winner.json
bash jobs/sunbird/submit.sh fno scaling plans/f_scale.json --winner plans/f_lr.winner.json
# CNN fixed corrected setup: one seed, 400 per family (N=800 total)
bash jobs/sunbird/submit.sh cnn scaling plans/c_fixed.json
```

To select only N=800, seed 321 for any model, append `--sizes 400 --seeds 321`
to its scaling command. The sizes are **per family**, not total. Use the
joint-grid winner path instead if following the historical search. CNN can
optionally use a previous tuning winner; that is a new experiment.
Specify a different experiment_root in a copied study.json for alternative
settings to avoid collisions. Model-specific overrides may be added under
`model_overrides` (keys deeponet, fno, cnn) for known fixed hyperparameters.

Scaling jobs automatically evaluate held-out cases after training, export
grid predictions and physical quadrature/paired heat-flux response metrics
and boundary probes. Training requires Torch and FEM response evaluation needs
NGSolve. No test data is used to choose an architecture.

## 5. Monitor, resume and select manually

```bash
squeue -u "$USER"
watch -n 5 'squeue -u "$USER"; for f in outputs/slurm/*.out; do [ -f "$f" ] && echo "$f" && grep -E "Epoch|Completed" "$f" | tail -1; done'
sacct -j JOB_ID --format=JobID,JobName,State,Elapsed,ExitCode
```

If a job times out, resubmit the same plan by repeating its submit command;
completed matching training runs are skipped, recovery checkpoint resumes
the optimizer/RNG state. A missing/corrupt or mismatched checkpoint is an
error, not silently overwritten. Failed array jobs prevent the dependent
selector; cancel obsolete pending selectors if necessary. To manually
select after all candidates complete:
`"$STUDY_PYTHON" run.py select --plan plans/d_act.json --winner plans/d_act.winner.json`.
Preview without data or submitting: `python run.py plan --model deeponet --stage architecture --plan /tmp/unused.json --preview`.

## 6. Outputs and plotting

Each model writes separate trees under `experiments/Feature_Learning`,
`experiments/Feature_Learning_FNO_C` (internal legacy path; display **FNO**) and
`experiments/Feature_Learning_CNN`. Results/logs/checkpoints have common case
tag. Each scaling run has training_summary.json, loss_history.csv,
epoch_timing.csv, grid summary/case CSVs, physical and response CSVs,
predictions/test/ and probes/test/ NPZ. Weights reside under checkpoints,
not needed for offline plotting.

Current publication scripts: [plots/publication](plots/publication).
Earlier packages are retained under [plots/archive](plots/archive), including
the historical profile FNO and unsuccessful CNN; use the publication scripts
for the final comparison. Built-in plotting utilities also remain in
src/analysis. The older ZIP-style launchers are for archived separate
projects only, not required by the consolidated workflow.

Get the actual dataset hash from your plan:
```bash
SHA=$("$STUDY_PYTHON" -c 'import json; print(json.load(open("plans/d_scale.json"))["dataset_sha256"])')
"$STUDY_PYTHON" plots/publication/plot_comparison.py --root experiments/Feature_Learning --fno-c-root experiments/Feature_Learning_FNO_C --cnn-root experiments/Feature_Learning_CNN --dataset-sha "$SHA" --out figures_n800 --selected-only
```

Remove --selected-only for all 100 test cases, or use --metrics-only for
aggregate plots without NPZ fields. The default atlas includes temperature
and absolute-error contours for FEM and all three operators, plus horizontal,
vertical, heated-wall, side/bottom-wall and interface probes and signed errors.
Shared physical scales, viridis, accurate cavity outline, masked unsupported
regions; no smoothing or fabricated cavity values. FNO interface values use
visible-grid reconstruction; DeepONet directly evaluates the trunk.
For a newly tuned CNN with LR other than 1e-4 add `--cnn-suffix ""`.

For original five-size, five-seed DeepONet/FNO scaling:
```bash
"$STUDY_PYTHON" plots/publication/plot_scaling_coeff_only.py --root experiments/Feature_Learning --fno-c-root experiments/Feature_Learning_FNO_C --dataset-sha "$SHA" --out figures_scaling --metrics-only
```

To transfer only plot inputs, from spatial_study:
```bash
find experiments -type f \( -name '*.csv' -o -name '*.json' -o -path '*/predictions/test/*.npz' -o -path '*/probes/test/*.npz' \) -print0 | tar --null -czf plot_data.tar.gz -T -
```
Download with WinSCP, extract locally and clone the same repository. Install
numpy, pandas and matplotlib in a local Python environment. Run the same
plot commands against the extracted experiment paths (PowerShell:
`py -3` instead of `"$STUDY_PYTHON"`; supply the dataset SHA explicitly).
No checkpoints, FEM training files or personal paths are committed.
The original reported metrics CSV is included for a small standalone plot;
do not mix it with newly generated results.

## Verification and limitations

The source was consolidated from the existing spatial-load/FNO coefficient
and CNN patches. The entry points support independently submitted stages.
Syntax and plan construction were checked locally; full GPU/FEM runs must
be verified on Sunbird2. The original reported N=800 values are historical
results, not new tests from this repository. Material degradation, variable
HTC along the interface, CHT and OOD geometries have not been implemented
in this spatial study. See ATTRIBUTION.md and the GPL-3.0 license at repository root.

## 7. Extend the original vanilla DeepONet to N=3200

For the original Sunbird Feature_Learning dataset (N=1600 total, 800 per
family), use the separate extension utility. The old 1800 rows (including
100 validation and 100 test cases) remain unchanged; append 800 additional
training geometries per family. It verifies the original Halton sequence
before solving anything, keeps the held-out IDs and reference fields, and
reuses all existing FE caches. Uses the original N=1600 seed-321 training
summary to recover the chosen vanilla architecture, LR and training budget.
The new network trains from scratch. Training-only normalization is
recomputed for the larger pool. Original results and checkpoints are not
modified.

From spatial_study, using the original Python environment:

```bash
export SBATCH_ACCOUNT=YOUR_ALLOCATION
export ORIGINAL="/scratch/$SBATCH_ACCOUNT/$USER/projects/Feature_Learning"
export STUDY_PYTHON="$ORIGINAL/env/bin/python"
mkdir -p outputs/slurm plans
GEN=$(sbatch --parsable --account="$SBATCH_ACCOUNT" jobs/sunbird/extend_n3200.sh "$ORIGINAL")
GEN=${GEN%%;*}
TRAIN=$(sbatch --parsable --account="$SBATCH_ACCOUNT" --dependency="afterok:$GEN" --job-name=deeponet_n3200 --array=0 jobs/sunbird/gpu.sh plans/deeponet_n3200.json)
echo "FEM extension: $GEN | DeepONet: $TRAIN"
```

If the CPU job is interrupted, submit it again; completed new FE caches are
reused. If the GPU job times out, submit the same GPU command without the
dependency once the plan has been generated. Watch output with
`tail -F outputs/slurm/extend_n3200_${GEN}.out`. After GPU completion:

```bash
"$STUDY_PYTHON" plots/compare_n3200.py --original "$ORIGINAL"
```

The comparison matches the old/new test cases by geometry key and checks
reference temperatures and operating conditions. It produces RMSE,
relative L2, and training/validation convergence against epoch and time.
The extension script was syntax checked and its Halton continuation
was tested on a small synthetic metadata fixture; the production FEM
and GPU computations are to be executed on Sunbird2.
