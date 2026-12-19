# Sequential GELU-SIREN study: Sunbird commands

Run one tuning phase at a time. Each phase starts its candidates from scratch
and uses the preceding phase's selected settings. Selection uses the original
validation mean-case relative L2 criterion; RMSE in kelvin is also reported.

| Phase | Vary | Hold fixed | Training trials |
|---|---|---|---|
| Architecture | Hidden layers 2, 4, 6, 8, 10; width 10, 20, 40, 80, 160 | Initial LR 3e-5; first trunk omega 30 | 25 |
| Frequency | First trunk omega 5, 10, 20, 30 | Winning architecture; initial LR 3e-5 | 4 |
| Learning rate | Initial LR 1e-5, 3e-5, 1e-4, 3e-4 | Winning architecture and frequency | 4 |
| Final | Seeds 321, 777, 2026, 31415, 27182 | All winning settings | 5 |

Both networks share the selected hidden depth and width. The branch uses GELU,
the trunk uses SIREN, remaining trunk frequencies stay at 30, and latent size
stays at 128. Architecture tuning begins at the previous hybrid winner's
first omega 30 and initial LR 3e-5. These are initial learning rates; the
inherited learning-rate scheduler still runs.

Tuning retains seed 123, 400 training cases (200 per family), the original
validation split and at most 5,000 epochs. Final training uses 800 cases
(400 per family), five seeds and at most 5,000 epochs. Physics, operating
ranges, variable geometries, normalisation, loss and existing dataset/FNO
results are inherited unchanged from `../Siren Study`.

Total: **33 tuning + 5 final = 38 training trials**. Identical configurations
at phase boundaries are deliberately retrained with the same tuning seed.
This is a conditional sequential search: changing frequency/LR can change
which architecture would win. It does not test the full 400-combination joint
grid or establish that grid's best combination. Further tuning phases require
a separately declared search; nothing else is launched automatically.

All new results are under `staged/`, plans/winners under `plans/staged/`.
Existing joint plans, completed trials and other studies are retained.
Existing joint runs are not automatically imported into this search.
Allow any currently running joint batch to finish before starting the new
batches. Do not run the old joint pipeline/manual batches for this route.

## 1. Get the updated code and select Python

The local changes must first be committed and pushed to your repository.
Then, on the Sunbird login node:

```bash
cd "/scratch/$USER/First_wall_Deeponet_withCNN"
git pull --ff-only
cd "Hybrid Architecture Study"

export STUDY_PYTHON="$(cd '../Siren Study' && pwd)/.venv/sunbird312/bin/python"
export SUNBIRD_ACCOUNT=scw7010
mkdir -p outputs/slurm

"$STUDY_PYTHON" -c 'import sys,numpy,scipy,torch,ngsolve,matplotlib; print(sys.executable); print(torch.__version__)'
"$STUDY_PYTHON" staged_run.py config
```

Use your existing working Python environment if its path differs. This route
reuses the completed FNO baseline; it generates no new production dataset and
does not retrain FNO.

## 2. Prepare and verify the source data/FNO reference

```bash
sbatch --account="$SUNBIRD_ACCOUNT" --job-name=staged_prepare \
  jobs/sunbird/cpu_staged.sh prepare
```

Wait for this job to finish. Check its log:

```bash
squeue -u "$USER" -o "%.20i %.28j %.2t %.10M %.40R"
ls -lt outputs/slurm | head -n 10
ls -lh plans/staged/binding.json
```

The log must end with `Bound unchanged dataset and completed FNO` and have no
traceback. If preparation fails, resolve its reported input issue before
continuing. The binding freezes source hashes and is immutable.

## 3. Create the architecture plan: 25 trials

```bash
"$STUDY_PYTHON" staged_run.py plan \
  --stage architecture --plan plans/staged/architecture.json
```

This prints `25`. Submit the following batches **one at a time**, waiting for
each batch to leave the queue before submitting the next. Each command submits
at most ten tasks to accommodate the earlier submission-limit issue; other
jobs on your account can still consume the site's allowance. `%10` limits
concurrency, and the site's QoS determines how many can run.

First ten architectures:

```bash
sbatch --account="$SUNBIRD_ACCOUNT" --job-name=staged_architecture \
  --array=0-9%10 jobs/sunbird/gpu_staged.sh plans/staged/architecture.json
```

Monitor between batches:

```bash
squeue -u "$USER" -o "%.20i %.28j %.2t %.10M %.40R"
"$STUDY_PYTHON" staged_run.py status --plan plans/staged/architecture.json
```

Next ten architectures, after the first batch finishes:

```bash
sbatch --account="$SUNBIRD_ACCOUNT" --job-name=staged_architecture \
  --array=10-19%10 jobs/sunbird/gpu_staged.sh plans/staged/architecture.json
```

Last five architectures, after the second batch finishes:

```bash
sbatch --account="$SUNBIRD_ACCOUNT" --job-name=staged_architecture \
  --array=20-24%10 jobs/sunbird/gpu_staged.sh plans/staged/architecture.json
```

Check that status reports `complete: 25`, then select the architecture:

```bash
"$STUDY_PYTHON" staged_run.py status --plan plans/staged/architecture.json

sbatch --account="$SUNBIRD_ACCOUNT" --job-name=staged_arch_select \
  jobs/sunbird/cpu_staged.sh select \
  --plan plans/staged/architecture.json \
  --winner plans/staged/architecture.winner.json
```

Wait for selection to finish and inspect the winner:

```bash
cat plans/staged/architecture.winner.json
```

Selection refuses incomplete candidates; it never selects using test results.

## 4. Tune frequency on the winning architecture

```bash
"$STUDY_PYTHON" staged_run.py plan \
  --stage frequency --plan plans/staged/frequency.json \
  --winner plans/staged/architecture.winner.json

sbatch --account="$SUNBIRD_ACCOUNT" --job-name=staged_frequency \
  --array=0-3%10 jobs/sunbird/gpu_staged.sh plans/staged/frequency.json
```

Wait until all four are complete:

```bash
squeue -u "$USER" -o "%.20i %.28j %.2t %.10M %.40R"
"$STUDY_PYTHON" staged_run.py status --plan plans/staged/frequency.json
```

Then select the frequency:

```bash
sbatch --account="$SUNBIRD_ACCOUNT" --job-name=staged_frequency_select \
  jobs/sunbird/cpu_staged.sh select \
  --plan plans/staged/frequency.json \
  --winner plans/staged/frequency.winner.json
```

Wait for selection to finish:

```bash
cat plans/staged/frequency.winner.json
```

## 5. Tune learning rate on the winning architecture/frequency

```bash
"$STUDY_PYTHON" staged_run.py plan \
  --stage lr --plan plans/staged/lr.json \
  --winner plans/staged/frequency.winner.json

sbatch --account="$SUNBIRD_ACCOUNT" --job-name=staged_lr \
  --array=0-3%10 jobs/sunbird/gpu_staged.sh plans/staged/lr.json
```

Wait for all four to finish, then select:

```bash
"$STUDY_PYTHON" staged_run.py status --plan plans/staged/lr.json

sbatch --account="$SUNBIRD_ACCOUNT" --job-name=staged_lr_select \
  jobs/sunbird/cpu_staged.sh select \
  --plan plans/staged/lr.json --winner plans/staged/lr.winner.json
```

Wait for the winner file:

```bash
cat plans/staged/lr.winner.json
```

## 6. Train the final winner on 800 cases, with five seeds

```bash
"$STUDY_PYTHON" staged_run.py plan \
  --stage final --plan plans/staged/final.json \
  --winner plans/staged/lr.winner.json

sbatch --account="$SUNBIRD_ACCOUNT" --job-name=staged_final \
  --array=0-4%10 jobs/sunbird/gpu_staged.sh plans/staged/final.json
```

Wait for `complete: 5`:

```bash
"$STUDY_PYTHON" staged_run.py status --plan plans/staged/final.json
```

## 7. Generate the comparison with the existing FNO

```bash
sbatch --account="$SUNBIRD_ACCOUNT" --job-name=staged_compare \
  jobs/sunbird/cpu_staged.sh compare
```

After completion:

```bash
ls -lh staged/outputs/comparison/accuracy_summary.csv \
  staged/outputs/comparison/family_metrics.csv \
  staged/outputs/comparison/comparison.json

find staged/outputs/comparison/fields -maxdepth 1 -type f | sort | head -n 20
```

The report includes per-seed/aggregate metrics, family metrics, contours,
error maps, probes, training histories and timing comparisons. Default field
figures show descriptive low/median/high-error cases per family. Add
`--all-cases` to the comparison command to render every test case.

Per-phase CSVs and PNG/PDF validation figures are in:

```text
plans/staged/architecture/
plans/staged/frequency/
plans/staged/lr/
```

Checkpoints, histories, saved predictions, probes and run completion markers
are under `staged/experiments/Hybrid_DeepONet/outputs/`. Keep the staged final
plan, binding and winner files with downloaded results. The FNO remains the
historical tuned baseline; report both models' tuning budgets.

## Resuming a trial after the 24-hour allocation

GPU jobs retain the existing safe checkpoint/resume implementation. An expected
cooperative pause exits with code **75**, so Slurm may show `FAILED / 75:0`.
The study status reports `paused`; inspect the log to distinguish this from a
real error. An abrupt timeout can replay work since the last saved checkpoint.

Resubmit the **same plan and task index**, for example architecture task 7:

```bash
sbatch --account="$SUNBIRD_ACCOUNT" --job-name=staged_architecture \
  --array=7%10 jobs/sunbird/gpu_staged.sh plans/staged/architecture.json
```

You can also resubmit its whole batch once none of those tasks is running;
completed tasks are checked and skipped. Epoch budget, optimizer, scheduler,
RNG and progress resume from saved state. A file lock prevents concurrent work
on the same trial. Do not change the plan/settings or delete its checkpoints.

This route uses **manual phase submission**: it does not automatically submit
replacements or later phases, and it does not query `sacct` from compute nodes.
Real Slurm signal delivery and GPU continuation still require cluster checks.
