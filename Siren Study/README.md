# SIREN-DeepONet versus FNO: fixed N = 800

This is an isolated experiment inside `First_wall_Deeponet_withCNN/Siren Study`.
Run commands from **this directory**, with its space quoted. The original root
study and `../spatial_study` are unchanged. All new data, plans, checkpoints,
logs, verification artifacts and figures stay here.

Only two operators are run: **SIREN in both DeepONet networks**, and the original
**GELU, coefficient-input FNO**. No CNN, alternate activations, OOD geometries,
reference-flux ablations or training-size scaling jobs are submitted.

## Experiment definition

The spatial-load physics, FEM solver, geometry/flow/Fourier sampling, split
ordering, loss, optimiser, scheduler and normalisation follow `spatial_study`.
The data protocol/tag remains `first_wall_spatial_v2` / `first_wall_631869f3694f`.
New checkpoints have a separate `siren_first_wall_v1` code protocol.

| Role | Circle | Rounded rectangle | Total |
|---|---:|---:|---:|
| Generated training pool | 800 | 800 | 1600 |
| Tuning prefix of that pool | 200 | 200 | 400 |
| Final training prefix of that pool | 400 | 400 | **800** |
| Validation | 50 | 50 | 100 |
| Test | 50 | 50 | 100 |

Generate **1800 unique FEM cases**. Prefix rows overlap the pool; they are not
additional cases. Temperature min/max and six operating-input mean/std values
come from the full 1600-case training pool, as in the original experiment.
SDF statistics come from the selected tuning/final prefix. All final seeds
use identical frozen cases and normalisation. No validation/test values fit
normalisation, and test data never select hyperparameters or checkpoints.

Physics: 36 × 21 mm EUROFER plate, conductivity 28.3 W/(m K), fixed helium
bulk temperature 300 K, mass flow 0.01–0.10 kg/s per channel, smooth Colebrook
and Gnielinski convection. One circle (diameter 8–14 mm) or rounded rectangle
(width 8–14 mm, height 6–12 mm, corner radius 1 mm), clearance 1.6 mm.
The heated top boundary has two Fourier harmonics `[q0,a1,b1,a2,b2]`, bounded
everywhere by 0.2–0.5 MW/m². Other exterior boundaries are insulated.
H1 order 2, maxh 0.8 mm; grid Nx=128, Ny=96; sampling seed 42.

## Hyperparameter searches

Both searches use tuning seed **123**, 200 cases per family, and at most
**5000 epochs** per candidate, with the original early stopping. Candidate
checkpoints minimise validation masked MSE; candidate ranking minimises
validation mean-case relative L2 in kelvin.

| Stage | SIREN-DeepONet | FNO |
|---|---|---|
| Architecture | Depths 2,4,6,8,10 × widths 10,20,40,80,160: 25 runs | Blocks 2,3,4,5,6 × channels 16,24,32,48,64: 25 runs |
| Modes | — | y=8,12,16,20; x=11,16,21,27: 4 runs |
| Learning rate | 3e-4,1e-3,3e-3: 3 runs | 3e-4,1e-3,3e-3: 3 runs |

FNO retains initial modes 12×16, padding 8, output projection 64, GELU,
9 coefficient-input channels, and architecture-search LR=1e-3. This is the
original GELU joint architecture grid followed by modes and LR selection.
No activation-selection stage precedes it.

SIREN uses the same depth and width in branch and trunk, latent dimension
128, flattened SDF plus six operating scalars in the branch, and x,y,local
SDF in the trunk. Every hidden layer is `sin(omega * Linear(x))`; final latent
layers stay linear. First-layer weights are uniform ±1/fan-in; subsequent
weights, including final linear weights, are uniform ±sqrt(6/fan-in)/omega.
Linear biases retain PyTorch's initialisation. The inner product and scalar
output bias are retained, with the original mean-training-target bias setup.

The four frequency settings in `study.json` (branch/trunk, first/hidden)
are **fixed at 30**, saved in checkpoints, and are not a further parameter
sweep. They are a documented SIREN-specific design choice. Changing them
requires a separate experiment root and new plans. Input normalisation and
coordinate scaling are unchanged. See the [SIREN paper](https://proceedings.neurips.cc/paper/2020/hash/53c04118df112c13a8c34b38343b9c10-Abstract.html).

After selection, each model trains from scratch at **400 per family only**,
using seeds **321,777,2026,31415,27182**, at most 5000 epochs. This gives
28 SIREN tuning runs + 32 FNO tuning runs + **10 final runs = 70 runs**.
Original settings remain: batch 8, FP32, Adam, ReduceLROnPlateau
(patience 200, factor 0.5), gradient clipping 1, early-stop patience 800,
checkpoint interval 50, deterministic algorithms and disabled TF32.

## Sunbird setup

Clone/upload the repository including this directory, then:

```bash
cd "/path/to/First_wall_DeepONet_Surrogate/Siren Study"
export SBATCH_ACCOUNT=YOUR_ALLOCATION
export MAX_PARALLEL=5
mkdir -p outputs/slurm plans

# Use your group's existing supported environment for the closest reproduction.
# Otherwise, after loading the site's supported Python module:
python3 -m venv env
source env/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
export STUDY_PYTHON="$PWD/env/bin/python"

"$STUDY_PYTHON" run.py config
"$STUDY_PYTHON" tests/run_checks.py --unit-only
```

Use the colleague's exact environment/package versions when matching a winner.
The wheel command above reproduces the original documented Torch target;
use a site-supported compatible build/mirror if required. `requirements.txt`
contains lower bounds, not an exact reproduction lockfile. Run FEM and GPU
training as Slurm jobs, not on login nodes. For the full tiny integration check,
submit a CPU job with `sbatch ... cpu.sh` or run it on an allocated compute node:

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=siren_checks \
  --wrap="cd \"$PWD\" && \"$STUDY_PYTHON\" tests/run_checks.py"
```

CPU/GPU wrappers retain the original `compute` / `accel_ai`, A100, 4 cores,
16/32 GB RAM and 24-hour defaults. Check the site's available resources and
your allocation before submitting; override Slurm resources where necessary.
MAX_PARALLEL limits each array, so two simultaneous arrays can run up to twice
that many jobs. All path arguments containing spaces are quoted by the scripts.

## Start the complete experiment

```bash
bash jobs/sunbird/start.sh
```

This submits CPU data generation, then a dependent controller that submits:

1. Both 25-run architecture arrays and their validation-only selectors.
2. SIREN LR selection and FNO Fourier-mode selection.
3. FNO LR selection.
4. Both five-seed final arrays at N=800 total.
5. A dependent CPU comparison/plotting job.

Every continuation uses `afterok`. A failed/timed-out stage stops its dependent
work. Each stage freezes an immutable plan, full configuration and dataset hash
under `plans/`. The controller invokes `sbatch` from CPU jobs; use individual
submission below if the site's policy restricts nested submission.
Dataset generation checks energy balance and resumes via compatible case caches.
Final evaluation additionally solves reflected spatial loads for paired-response
metrics, following the original evaluator; these are extra held-out FEM solves,
not additional training cases. These auxiliary solves use the unchanged solver
in fresh processes and share cached references across models/seeds, avoiding
Torch/NGSolve OpenMP conflicts on Windows. Both Torch and NGSolve must be in
the GPU job's environment for these evaluations.

## Submit stages individually

Use **either** the complete pipeline **or** the commands below. Wait for each
stage's selector before referring to its winner.

```bash
sbatch --account="$SBATCH_ACCOUNT" jobs/sunbird/cpu.sh generate --config study.json

# After data generation completes:
bash jobs/sunbird/submit.sh siren architecture plans/siren_architecture.json
bash jobs/sunbird/submit.sh fno architecture plans/fno_architecture.json

# After their selectors complete:
bash jobs/sunbird/submit.sh siren lr plans/siren_lr.json --winner plans/siren_architecture.winner.json
bash jobs/sunbird/submit.sh fno modes plans/fno_modes.json --winner plans/fno_architecture.winner.json

# After FNO mode selection:
bash jobs/sunbird/submit.sh fno lr plans/fno_lr.json --winner plans/fno_modes.winner.json

# After each model's LR selection:
bash jobs/sunbird/submit.sh siren final plans/siren_final.json --winner plans/siren_lr.winner.json
bash jobs/sunbird/submit.sh fno final plans/fno_final.json --winner plans/fno_lr.winner.json

# After both final arrays complete:
sbatch --account="$SBATCH_ACCOUNT" jobs/sunbird/cpu.sh compare
```

## Monitor and resume

```bash
squeue -u "$USER"
sacct -j JOB_ID --format=JobID,JobName,State,Elapsed,ExitCode
tail -F outputs/slurm/JOB_LOG.out
```

If an array times out, cancel obsolete pending selectors/controllers, then
repeat its individual `submit.sh` command. Completed matching runs are skipped;
unfinished runs recover optimizer, scheduler, loader and Torch RNG states from
their checkpoint. Continue with the next documented stage once selection
finishes. To resume the automatic controller, submit `cpu.sh pipeline --step N`
after prerequisites complete: step 0=architectures, 1=SIREN LR/FNO modes,
2=FNO LR, 3=final training, 4=comparison. Do not start duplicate controllers.
Changing a frozen plan/configuration is rejected; use new plan/output paths.

Preview architecture plans without data or Slurm submission:

```bash
"$STUDY_PYTHON" run.py plan --model siren --stage architecture --plan plans/preview.json --preview
"$STUDY_PYTHON" run.py plan --model fno --stage architecture --plan plans/preview.json --preview
```

## Outputs and colleague comparison

Each operator writes `experiments/SIREN_DeepONet/outputs/` or
`experiments/FNO/outputs/`. These contain checkpoints, loss/timing logs, complete
training summaries, validation/test grid metrics, physical/response CSVs,
test prediction fields, exact interface probes and inference benchmarks.

`outputs/dataset_audit/<case-tag>/manifest.json` records array-content identities,
split counts, full-pool and prefix normalisation, package versions, physics and
source hashes. `cases.csv` records case/geometry keys, roles, Halton candidate
indices/seeds and operating inputs. This supports comparing regenerated cases
with your colleague: an NPZ file hash alone can change on regeneration, while
content hashes reveal whether the actual fields/splits match. The original
FNO computation is regression-tested against the source implementation.
Matching seeds supports reproduction but does not by itself guarantee matching
winners across differing data, training settings or software/hardware.

The final `outputs/comparison/` contains:

- Per-seed accuracy and mean/sample-SD CSVs, family metrics and paired case rows.
- Convergence against epoch and training+validation time; accuracy, cost,
  physical-region and response plots, peak-temperature parity and error CDFs.
- Six descriptive low/median/high SIREN test-RMSE cases (three per family),
  seed 321, with FEM/SIREN/FNO temperature and absolute-error maps.
- Seven temperature and signed-error probes per selected case: centre grid
  row/column, top/bottom/left/right walls and exact FEM interface quadrature.
  SIREN evaluates its trunk directly at interface points; FNO uses the original
  visible-grid reconstruction. Shared physical scales and masked cavities are
  retained; these post-training figures do not select models.

For all 100 test cases, rerun `run.py compare --all-cases`.
Plotting requires numpy and matplotlib, not Torch, FEM data or model weights.
For local plotting, copy `plans/` and the two `experiments/` trees (excluding
checkpoints) beneath a clone's `Siren Study/`, then run the same compare command.
Plans' saved cluster output paths are relocated automatically.

## Local verification

See [VERIFICATION.md](VERIFICATION.md) for the completed local checks and their limits.

```bash
python tests/run_checks.py --unit-only
python tests/run_checks.py
```

The complete check uses a tiny real FEM dataset, short architecture/mode/LR
searches, two seeds for both models, physical and paired-response evaluation,
probes, benchmarks, interrupted/resumed SIREN training and final report plots.
Artifacts stay in `verification/`, which is ignored. Use a fresh verification
directory for a new full check; existing matching completed cells are reusable.
These checks establish software functionality, not production model accuracy.
Production FEM/GPU results are obtained by running the Sunbird experiment.
