# Hybrid DeepONet: GELU branch, SIREN trunk

An isolated follow-up to `../Siren Study`, with **no changes** to the original
studies. All new files, plans, training results, auxiliary FEM caches and figures
stay here. The original spatial FEM dataset and completed SIREN/FNO results are
read-only inputs. There is no production data-generation or FNO-training stage.

## Controlled experiment

1. Import the all-SIREN winner's branch/trunk depth and width and latent dimension
   from its saved LR winner. For the reported study these are expected to be
   four hidden layers of width 20 and latent 128. Metadata is validated at
   preparation, rather than assuming those values from a parameter count.
   The branch uses GELU and the original dense-network initialisation; the trunk
   uses sine layers and SIREN initialisation. Both latent outputs stay linear;
   the inner product and scalar mean-temperature bias are unchanged.
2. Jointly tune trunk first-layer omega **5,10,20,30** and initial LR
   **3e-5,1e-4,3e-4**: **12 candidates**, seed 123, 200 cases per family, maximum
   5000 epochs. Trunk hidden-layer omega stays 30. There is no depth/width search.
3. Record training/validation errors, first-batch branch/trunk feature RMS and
   gradient RMS before clipping at epoch 1/every 20 epochs, and physical/paired
   heat-flux response metrics on **validation** cases. Select by lowest validation
   mean-case relative L2; response diagnostics do not change the selection rule.
   Test data are evaluated after the configuration is frozen.
4. Train the selected hybrid from scratch at **400 cases per family (800 total)**
   with the original seeds **321,777,2026,31415,27182**, then compare with the
   completed FNO and pure-SIREN references. **17 new training runs** in total.

The same maximum 1600-case training pool supplies temperature and operating
normalisation; SDF normalisation uses the selected prefix. Physics, mesh, grid,
dataset rows, train/validation/test membership, loss, Adam, scheduler, clipping,
early stopping and epoch budget are inherited. The existing 1800-case dataset
is not regenerated. New paired-load validation references can require auxiliary
FEM solves, cached under this study's `data/response_cache`; they are not new
training cases. FEM subprocesses avoid Torch/NGSolve OpenMP conflicts.

This measures the retuned hybrid against the recorded baselines. Frequency,
learning rate and branch activation/initialisation differ from the previous
winner; any improvement should not be attributed to activation alone.

## Required source files on Sunbird

The default `study.json` expects the adjacent **completed** `Siren Study`:

```text
../Siren Study/
  data/study_<id>/dataset.npz       (plus referenced FE case caches)
  plans/siren_lr.winner.json
  plans/siren_final.json
  plans/fno_final.json
  experiments/SIREN_DeepONet/outputs/...
  experiments/FNO/outputs/...
```

Each of the ten reference runs needs its training/loss/timing summaries,
test grid/physical/response metrics, physical/probe completion markers,
benchmark summary, cached test predictions and interface probes. Baseline model
weights are not needed. A downloaded `comparison/` folder alone is insufficient.

`prepare` checks the source protocol, five distinct paired seeds, final/tuning
sizes, saved SIREN architecture, dataset hash, physics, case IDs, normalisation,
prediction provenance and required files. It freezes their identities under
`plans/binding.json`; subsequent source changes are rejected. All baseline
inputs are opened read-only. New output/cache paths are checked to stay here
and outside the source root.

## Sunbird: setup and preflight

After committing/pushing the new folder and pulling on Sunbird:

```bash
cd "/scratch/$USER/First_wall_Deeponet_withCNN/Hybrid DeepONet Study"
export SBATCH_ACCOUNT=YOUR_ALLOCATION
export MAX_PARALLEL=5

# Reuse the Python environment that successfully ran the previous experiment.
export STUDY_PYTHON="$(cd '../Siren Study' && pwd)/.venv/sunbird312/bin/python"
"$STUDY_PYTHON" --version
"$STUDY_PYTHON" run.py config
mkdir -p outputs/slurm plans
```

If that environment is stored elsewhere, set its actual absolute interpreter
path. The launchers require STUDY_PYTHON explicitly and check its version and
dependencies; they do not fall back to a stale Python 3.9 environment. No
packages need reinstalling in a working group environment. Keep its modules
and package versions the same for the closest baseline comparison.

CPU/GPU scripts retain `compute` / `accel_ai`, A100, four cores, 16/32 GB RAM
and 24 hours. Confirm these resource requests suit your allocation. Each
training task requests one GPU. MAX_PARALLEL controls each array's throttle.

## Automatic pipeline

```bash
bash jobs/sunbird/start.sh
```

A CPU preparation/controller checks the references and submits the 12 tuning
tasks, followed by a dependent validation-only selector. A continuation then
submits five final tasks and a dependent CPU comparison. Failures stop the
`afterok` chain. This route requires the site's usual permission to submit
Slurm jobs from CPU batch jobs. Submission records are in `plans/submissions/`.

## Manual stage-by-stage route

Use this route **or** the automatic pipeline, to avoid duplicate jobs:

```bash
# CPU preparation: wait for COMPLETED / 0:0 and binding.json before continuing.
sbatch --account="$SBATCH_ACCOUNT" --job-name=hybrid_prepare jobs/sunbird/cpu.sh prepare

ls -lh plans/binding.json
bash jobs/sunbird/submit.sh tune plans/hybrid_tune.json

# After the tuning array AND hybrid_select complete:
ls -lh plans/hybrid.winner.json
bash jobs/sunbird/submit.sh final plans/hybrid_final.json --winner plans/hybrid.winner.json

# After all five final tasks complete successfully:
sbatch --account="$SBATCH_ACCOUNT" --job-name=hybrid_comparison jobs/sunbird/cpu.sh compare
```

Custom config/paths are supported through `run.py prepare --config ... --binding ...`
and `submit.sh ... --binding ...`. Configuration changes require a new binding,
plan namespace and experiment root; existing mismatching runs are rejected.

## Monitor, resume and inspect

```bash
squeue -u "$USER"
sacct -X -u "$USER" --starttime=YYYY-MM-DD --format=JobID%22,JobName%28,State%20,ExitCode,Elapsed
tail -F outputs/slurm/YOUR_JOB_LOG.out
```

Repeat the identical individual-stage submit command to recover an interrupted
array. Finished matching candidates are skipped; interrupted runs restore
weights, optimiser, scheduler and loader/Torch RNG states. Cancel obsolete
pending selectors/controllers before starting a replacement chain. To continue
automatic submission after prerequisites are complete, submit `cpu.sh pipeline
--step 0` (prepare/tune), `--step 1` (final), or `--step 2` (comparison).

The tuning selector writes `plans/tuning_diagnostics.csv` and PNG/PDF heatmaps
for training RMSE, validation RMSE and validation response alignment. Each
training log includes `training_diagnostics.csv`; its feature/gradient samples
describe the first batch at sampled epochs, not whole-dataset averages.

Final outputs are under `experiments/Hybrid_DeepONet/outputs/`. The final report
is under `outputs/comparison/`, including matched-seed means/sample standard
deviations, accuracy, physical errors, load response, timing, convergence,
case/family metrics, temperature/error maps and seven temperature/error probes.
Baseline curves/fields are read from the original results, not re-evaluated.
Default field figures use six descriptive low/median/high hybrid-error cases,
three per family at seed 321. Use `compare --all-cases` for all 100 test cases:

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=hybrid_all_figures jobs/sunbird/cpu.sh compare --all-cases
```

For offline plotting, download the new `plans/` and hybrid `experiments/` plus
the source baseline plans and complete result exports (including predictions
and probes). No FEM dataset/checkpoints are required for plotting. A relocated
source can be passed to `run.py compare --baseline-root /path/to/Siren_Study`.

## Verification

```bash
"$STUDY_PYTHON" tests/run_checks.py --unit-only
"$STUDY_PYTHON" tests/run_checks.py
```

The full software check creates tiny real-FEM reference fixtures under this
folder's ignored `verification/`, freezes their file hashes, runs a reduced
hybrid search and final comparison, and verifies that baseline files did not
change. It does not access production references. Run the full check in a CPU
allocation, not a login node. Production performance requires the Sunbird run.
