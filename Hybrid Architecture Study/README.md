# Hybrid Architecture Study: GELU branch, SIREN trunk versus FNO

**For the hidden-frequency extension of the completed 2 x 40 winner, use
[HIDDEN_FREQUENCY_STUDY.md](HIDDEN_FREQUENCY_STUDY.md).** It trains five new
candidates, reuses the existing frequency-30 tuning candidate and selects
among all six before the final FNO comparison.

**For the sequential width/depth -> frequency -> learning-rate study, use
[STAGED_STUDY.md](STAGED_STUDY.md).** It has separate plans/results and manual
Sunbird commands. The joint 400-trial route below is retained for existing runs.

An isolated joint hyperparameter study using the original **variable-geometry**
first-wall dataset. This is separate from `Fixed Geometry Study` and from the
completed `Hybrid DeepONet Study`. No existing source files, FEM data or results
are modified. Production training here is exclusively GELU-SIREN DeepONet; the
completed five-seed FNO experiment is a read-only reference.

## Scientific design

| Parameter | Values |
|---|---|
| Branch hidden activation | GELU |
| Trunk hidden activation | SIREN, with frequency-dependent SIREN initialisation |
| Hidden layers in each network | 2, 4, 6, 8, 10 |
| Neurons per hidden layer | 10, 20, 40, 80, 160 |
| First trunk-layer frequency | 5, 10, 20, 30 |
| Remaining trunk-layer frequency | 30, fixed |
| Initial learning rate | 1e-5, 3e-5, 1e-4, 3e-4 |
| Latent dimension | 128, fixed |

Both networks have the same selected depth and width, as in the original
architecture grid. Their latent outputs are linear and combine through the
original inner product plus scalar bias. The branch still receives flattened
SDF, mass flow and five Fourier load coefficients; the trunk receives normalised
x/y and local SDF. There is no CNN, physics-loss or fixed-geometry ablation.

Every architecture/frequency/LR combination is evaluated jointly:
**5 x 5 x 4 x 4 = 400 tuning trials**, seed 123. Tuning uses the original
200-case-per-family prefix (400 total), validation split and maximum 5,000
epochs. Adam, batch size, masked loss, scheduler, clipping, early stopping and
normalisation are inherited from the completed source experiment. The learning
rate below the previous winner, 1e-5, is included deliberately.

Selection uses the lowest validation **mean-case relative L2 in kelvin**, the
existing FNO selection criterion. Validation RMSE, response accuracy, model
size and timing are reported as diagnostics. Test data do not select settings.
The winner is trained from scratch on **400 cases per family (800 total)**,
with seeds **321, 777, 2026, 31415, 27182**, up to 5,000 epochs each. Total:
**400 tuning + 5 final trials**. A trial can span multiple Slurm allocations;
continuation does not grant it a new epoch budget or change its seed.

The final report compares the selected hybrid with the existing FNO results on
identical cases, normalisation and seeds. The hybrid has a larger tuning budget
than the historical FNO search; report that distinction alongside final model
accuracy, parameter count and runtime. The winner is the best *tested* setting
under the declared validation criterion, not a claim of a global optimum.

## Required read-only source

Defaults expect the adjacent completed `Siren Study`:

```text
../Siren Study/
  data/study_<id>/dataset.npz       plus referenced FEM case caches
  plans/fno_final.json
  experiments/FNO/outputs/
    logs/...                      histories, timing, training summaries
    study_results/...             metrics, predictions, probes, benchmarks
```

FNO weights, pure-SIREN results and the previous hybrid's outputs are not needed.
A `comparison/` folder alone is insufficient: each reference run must include
its per-case prediction/probe arrays and original metrics/metadata. Preparation
checks their dataset, physics, splits, normalisation, seeds and checkpoint
identities and freezes file hashes in `plans/binding.json`. Changes to those
inputs stop the new study. The original 1,800-case FEM dataset and its full
training-pool normalisation are reused; no production dataset is generated.
New auxiliary paired-load references are cached under this study's `data/`.

## Allocation continuation

The GPU request remains **24 hours per allocation**. This is a submission
setting, not an assumption about Sunbird's maximum permitted wall time.

- `last_checkpoint.pt` is saved after the first completed epoch, every 50
  epochs, after approximately ten minutes of training at an epoch boundary,
  and on a cooperative pause. Writes replace the checkpoint atomically.
- Slurm sends a warning 15 minutes before the limit. The batch shell forwards
  it to Python. Python also tracks a wall-clock reserve and checks the recent
  epoch duration before starting another epoch.
- A warning sets a flag; serialisation happens after the epoch finishes. Model,
  optimizer, scheduler, normalisation, loader/Torch/CUDA RNG, best-validation
  state, early-stopping history, diagnostics and cumulative epoch timing resume.
  Recovery contains its matching best checkpoint, preventing a hard kill from
  mixing recovery history with a newer, uncommitted best-model file.
- A paused trial is explicitly marked `paused` and exits with **75**. Slurm may
  display this allocation as **FAILED / 75:0**; that is the expected cooperative
  boundary, not a failed trial. It cannot enter winner selection.
- The controller runs with an **afterany** dependency, checks durable completion
  markers first, and resubmits recoverable unfinished work. A fully completed
  batch advances without querying the accounting database. Only unfinished
  tasks require scheduler-state checks: `sacct` results are cached, with
  `scontrol` as a fallback for recent records when accounting is inaccessible.
  Failed accounting access is not repeatedly retried from the same host.
  TIMEOUT, NODE_FAIL, BOOT_FAIL and PREEMPTED allocations can recover as well.
  Automatic Slurm requeue support is not required.
- A completed training phase is retained if evaluation stops. Grid/physical
  evaluation journals completed cases; probe files are reused case by case.
  Inference benchmarks can be repeated if their final summary was not saved.
- Genuine code/numerical/OOM failures and user cancellation stop the automatic
  chain and produce an explicit failure report. Unknown accounting is not
  treated as success or guessed to be a timeout.
- Kernel file locks prevent simultaneous writers for a trial. Immutable plans
  and source/data hashes reject configuration changes or mixed experiments.

Progress resumes at the latest **saved epoch**, not the exact instruction at
which a process was killed. An unfinished epoch and work since the last safe
checkpoint can be replayed after an abrupt kill. Warning handling cannot ensure
zero lost work if one epoch exceeds the available warning/reserve interval.
Exact restart equivalence is tested locally on CPU; GPU floating-point results
can vary with hardware and library versions.

By default, the controller submits **batches of at most 50 trials** with a
per-array throttle of five. At each array-round boundary it prioritises
unfinished earlier trials, then starts further configurations. It does not wait
for the entire 400-trial search before resuming the first batch. A default
limit of 20 submitted allocations per trial prevents an endless recovery loop.
Sunbird has rejected a 50-task submission under the user's QoS. Set
`SUBMISSION_BATCH_SIZE=10` as below to leave submission headroom for controller
jobs. This operational override does not change the grid or an existing binding.

## Sunbird setup and automatic launch

After committing/pushing this folder and pulling the repository on Sunbird:

```bash
cd "/scratch/$USER/First_wall_Deeponet_withCNN/Hybrid Architecture Study"
export SBATCH_ACCOUNT=YOUR_ALLOCATION
export MAX_PARALLEL=5
export SUBMISSION_BATCH_SIZE=10
export STUDY_PYTHON="$(cd '../Siren Study' && pwd)/.venv/sunbird312/bin/python"
mkdir -p outputs/slurm plans
"$STUDY_PYTHON" --version
bash -c 'source jobs/sunbird/common.sh'
"$STUDY_PYTHON" run.py config
bash jobs/sunbird/start.sh
```

Use the allocation and module setup from the successful baseline jobs. Set the
actual absolute interpreter path if its environment is elsewhere. The launchers
require `STUDY_PYTHON`, Python 3.10+ and the existing dependencies; no silent
fallback to the old Python 3.9 environment is used. Reuse the working Python
3.12/PyTorch 2.6 baseline environment for the production comparison.

A CPU preparation job validates the source and creates the joint plan. The
controller launches batches and their continuation jobs, selects the validation
winner when all 400 trials finish, runs the five final trials and creates the
FNO comparison. It needs the usual site permission to submit batch jobs from
CPU compute jobs, as the earlier automatic pipeline did.

CPU jobs use `compute`, four cores, 16 GB and 24 hours. GPU tasks use `accel_ai`,
one A100, four cores, 32 GB and 24 hours. `MAX_PARALLEL` is a ceiling; QoS and
resource availability still control how many jobs actually run. Existing fixed-
geometry or hybrid jobs have their own allocations and limits.

Operational overrides for future submissions:

```bash
export MAX_PARALLEL=5
export SUBMISSION_BATCH_SIZE=10
export MAX_ALLOCATIONS=20
```

Exports affect new submissions and their descendants, not already queued jobs.
Keep wall time, signal warning and the Python allocation/reserve consistent.
`SLICE_SECONDS` and `RESERVE_SECONDS` can override the worker's operational time
budget, for example for a short checkpoint test; they do not change total epochs.

## Monitor and recover

```bash
squeue -u "$USER"
sacct -X -u "$USER" --starttime="$(date -d '7 days ago' +%F)" \
  --format=JobID%22,JobName%26,State%20,ExitCode,Elapsed
"$STUDY_PYTHON" run.py status --plan plans/hybrid_tune.json
ls -lt outputs/slurm | head -n 20
```

Status summarises the last recorded trial state. After a hard kill it can still
say `running` until the continuation controller checks accounting; `squeue` and
`sacct` show the current scheduler state. All arrays, continuation IDs and
submitted indices are recorded in `plans/submissions/`. Failure reports are
named `*.failures.json` there.

If a controller itself fails, after inspecting its log and fixing the cause:

```bash
"$STUDY_PYTHON" run.py submit --plan plans/hybrid_tune.json --auto
# During the final stage, use this instead:
"$STUDY_PYTHON" run.py submit --plan plans/hybrid_final.json --auto
```

Active recorded arrays/controllers are detected and duplicate chains are not
submitted. Completed trials are reused. An allocation-limit stop can be
continued after inspection by exporting a higher `MAX_ALLOCATIONS` and using
the same submit command. A cancellation or genuine failed model is reported
instead of being automatically revived. Before intentionally stopping the
study, cancel both its active array and its queued continuation controller.

## Manual stage route

For direct manual GPU batches without any continuation controllers, see
[`MANUAL_BATCHES.md`](MANUAL_BATCHES.md). It lists every remaining ten-trial
range and the separate selector, final-training and comparison commands. In
that route, paused/time-limited batches must be resubmitted manually.

Use this instead of the automatic launch when you want to control each stage.
Batch continuation still operates automatically within each stage.

```bash
# Wait for this CPU preparation job to finish successfully.
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_prepare \
  jobs/sunbird/cpu.sh prepare

# Run the joint tuning stage; its controller selects the completed winner.
bash jobs/sunbird/submit.sh tune plans/hybrid_tune.json

# After the joint search and selection have completed:
ls -lh plans/hybrid.winner.json plans/tuning_diagnostics.csv
bash jobs/sunbird/submit.sh final plans/hybrid_final.json \
  --winner plans/hybrid.winner.json
```

The final-stage controller creates the comparison once all final trials finish.
Configuration changes require a new binding, plans and output namespace; they
cannot be applied silently to a resumed scientific trial.

## Outputs

- `plans/binding.json`: frozen dataset/FNO provenance and study controls.
- `plans/hybrid_tune.json`: all 400 immutable trial settings.
- `plans/hybrid.winner.json`: selected depth, width, frequency and learning rate.
- `plans/tuning_diagnostics.csv`, `tuning_ranked.csv`: full validation results.
- `plans/joint_relative_l2.*`, `joint_rmse.*`: depth/width heatmaps for every
  frequency/LR pair; `tuning_diagnostics.*` shows the best architecture at each
  frequency/LR pair, and `validation_parameters.*` shows size versus error.
- `experiments/Hybrid_DeepONet/outputs/`: checkpoints, training/diagnostic logs,
  per-case metrics, progress journals, test predictions/probes and benchmarks.
- `outputs/comparison/`: accuracy and family CSVs, five-seed statistics,
  convergence/cost/response figures, temperature contours and error/probe plots.

Default field figures show three descriptive cases per family at seed 321.
To render all 100 test cases after final completion:

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_all_figures \
  jobs/sunbird/cpu.sh compare --all-cases
```

Offline plotting needs the new plans and result exports plus the original FNO
plans, logs and results (including cached predictions and probes). It does not
require FEM data or model weights. Pass a relocated reference root through
`run.py compare --baseline-root /path/to/Siren_Study` when necessary.

## Verification

```bash
"$STUDY_PYTHON" tests/run_checks.py --unit-only
"$STUDY_PYTHON" tests/run_checks.py
```

The full check uses tiny real-FEM fixtures only beneath ignored `verification/`.
It forces a training pause, rejects premature selection, completes a reduced
joint grid and two final seeds, checks signal/best-only/stale-best recovery,
resumes physical evaluation after one case, renders the two-model report and
verifies that all frozen reference files are unchanged. Run it in a CPU
allocation, not on a login node. Two-epoch fixture errors are not production
accuracy estimates. See `VERIFICATION.md` for the local verification record.
