# Hidden-frequency extension of the GELU-SIREN winner

This isolated extension uses the completed **variable-geometry** staged study.
The GELU branch and SIREN trunk stay at two hidden layers of 40 neurons each,
latent size 128, first trunk frequency 10 and initial learning rate 3e-5.
All inherited data, normalisation, loss, training budgets and seeds remain
the same. The remaining trunk frequency is the only tuned setting.

| Hidden frequency | Source |
|---|---|
| 1, 5, 10, 20, 50 | Five new training runs |
| 30 | Reuse the completed seed-123 tuning winner |

The reused candidate comes from `plans/staged/lr.json`, identified through
`plans/staged/lr.winner.json`; it is not selected using its test results.
Preparation verifies its 400-case tuning size, seed, fixed hyperparameters,
normalisation, validation cases, completed checkpoint and saved metrics.
It also verifies all completed source final seeds and freezes the source-file
hashes. Missing, incomplete or changed source artifacts stop the extension.

Every new candidate starts from scratch with matching frequency-dependent
SIREN initialisation, including the linear latent-output initial weight scale.
For this two-hidden-layer trunk, the new frequency acts on the second sine
layer. The first sine layer stays at 10. Frequencies are fixed per trial and
are not learned parameters. The model still has 505,737 trainable scalars.

Tuning uses 400 cases (200 per family), seed 123 and the original validation
split, scheduler, early stopping and maximum 5,000 epochs. All six candidates
are ranked by validation mean-case relative L2; validation RMSE and response
alignment are reported. Exact metric ties retain the old candidate.

If a new frequency wins, its final model trains on 800 cases (400 per family)
for seeds 321, 777, 2026, 31415 and 27182. If 30 wins, the existing completed
five-seed final runs are reused without writing to them. Both branches produce
the standard comparison with the existing FNO reference.

There are **five new tuning runs**, followed by **five new final runs only if
a new hidden frequency wins**. The study does not retune depth/width, first
frequency or LR. Its winner is conditional on those frozen settings.

## Sunbird commands

After committing/pushing the local code, run the following on Sunbird. Submit
each phase only after the previous phase succeeds. No jobs are automatically
submitted by this route.

### 1. Pull and set the existing environment

```bash
cd "/scratch/$USER/First_wall_Deeponet_withCNN"
git pull --ff-only
cd "Hybrid Architecture Study"

export STUDY_PYTHON="$(cd '../Siren Study' && pwd)/.venv/sunbird312/bin/python"
export SUNBIRD_ACCOUNT=scw7010
mkdir -p outputs/slurm

ls -lh plans/staged/lr.json plans/staged/lr.winner.json plans/staged/final.json
"$STUDY_PYTHON" hidden_frequency_run.py config
```

All source checkpoints, training logs, metrics, final prediction fields and
probes must still be present on Sunbird. A comparison folder alone is
insufficient. Preparation reads these sources and never recreates missing
historical results.

### 2. Prepare the frozen references

```bash
sbatch --account="$SUNBIRD_ACCOUNT" --job-name=hidden_prepare \
  jobs/sunbird/cpu_hidden_frequency.sh prepare
```

Wait for completion, inspect its log and confirm the binding exists:

```bash
squeue -u "$USER" -o "%.20i %.28j %.2t %.10M %.40R"
tail -n 40 outputs/slurm/hidden_prepare_*.out
ls -lh plans/hidden_frequency/binding.json
```

The successful preparation message starts `Bound one completed tuning
candidate and all source final seeds`. Resolve any traceback before continuing.

### 3. Create and submit the five new tuning trials

```bash
"$STUDY_PYTHON" hidden_frequency_run.py plan \
  --stage tune --plan plans/hidden_frequency/tune.json
```

It must report `tasks: 5` and `new_training_tasks: 5`. Then submit:

```bash
sbatch --account="$SUNBIRD_ACCOUNT" --job-name=hidden_tune \
  --array=0-4%5 jobs/sunbird/gpu_hidden_frequency.sh \
  plans/hidden_frequency/tune.json
```

Index 0/1/2/3/4 corresponds to hidden frequency 1/5/10/20/50. There is no new
frequency-30 training task.

```bash
"$STUDY_PYTHON" hidden_frequency_run.py status \
  --plan plans/hidden_frequency/tune.json
```

Wait for `complete: 5`. Status separately reports one reused tuning candidate.

### 4. Select among all six candidates

```bash
sbatch --account="$SUNBIRD_ACCOUNT" --job-name=hidden_select \
  jobs/sunbird/cpu_hidden_frequency.sh select \
  --plan plans/hidden_frequency/tune.json \
  --winner plans/hidden_frequency/winner.json
```

Wait for selection to finish:

```bash
cat plans/hidden_frequency/winner.json
```

The winner includes `hidden_omega`, all six candidates and their reuse flags.
Selection refuses incomplete new trials and never uses test metrics.

### 5. Create the final plan and check whether training is needed

```bash
"$STUDY_PYTHON" hidden_frequency_run.py plan \
  --stage final --plan plans/hidden_frequency/final.json \
  --winner plans/hidden_frequency/winner.json
```

If it reports `reuse_final: true` and `new_training_tasks: 0`, proceed to
step 6. The five existing final runs are already bound and verified.

If it reports `reuse_final: false` and `new_training_tasks: 5`, submit:

```bash
sbatch --account="$SUNBIRD_ACCOUNT" --job-name=hidden_final \
  --array=0-4%5 jobs/sunbird/gpu_hidden_frequency.sh \
  plans/hidden_frequency/final.json
```

In either case confirm five completed final seeds:

```bash
"$STUDY_PYTHON" hidden_frequency_run.py status \
  --plan plans/hidden_frequency/final.json
```

### 6. Compare with the existing FNO

```bash
sbatch --account="$SUNBIRD_ACCOUNT" --job-name=hidden_compare \
  jobs/sunbird/cpu_hidden_frequency.sh compare
```

After completion:

```bash
ls -lh hidden_frequency/outputs/comparison/accuracy_summary.csv \
  hidden_frequency/outputs/comparison/family_metrics.csv \
  hidden_frequency/outputs/comparison/comparison.json \
  hidden_frequency/outputs/comparison/hidden_frequency_study.json

find hidden_frequency/outputs/comparison/fields \
  -maxdepth 1 -name '*contours.png' | sort | head -n 20
```

The standard report includes matched-seed metrics, family metrics, contours,
signed/absolute-error figures, probes, training histories and cost comparisons.
Add `--all-cases` to the compare command to plot every test case.

## Files and resumption

New artifacts stay in this study:

```text
plans/hidden_frequency/                       binding, immutable plans, winner
hidden_frequency/outputs/tuning/              six-row CSVs and PNG/PDF sweep
hidden_frequency/experiments/Hybrid_DeepONet/  new checkpoints, logs and results
hidden_frequency/data/                       new paired-load FEM caches
hidden_frequency/outputs/comparison/         final hybrid-versus-FNO report
```

Keep the source staged plans/results as well as the new plans/results. The
baseline is a frozen reference, not a copied model with a new name. If 30 wins,
the new final plan points to the existing five source runs.

GPU allocations remain 24 hours with the same checkpoint, warning-signal and
epoch-boundary pause handling as the staged study. Expected pauses exit 75.
Inspect the log and resubmit the same task index after its allocation ends,
for example tuning task 2:

```bash
sbatch --account="$SUNBIRD_ACCOUNT" --job-name=hidden_tune \
  --array=2%5 jobs/sunbird/gpu_hidden_frequency.sh \
  plans/hidden_frequency/tune.json
```

Completed tasks are skipped. Resumption restores the saved model, optimiser,
scheduler, RNG and epoch budget. Do not delete checkpoints or edit a frozen
plan. This route requires manual resubmission and phase submission.

Local workflow verification uses tiny FEM/model fixtures. It does not predict
production accuracy or establish that a higher/lower frequency will improve
the original winner. Real GPU continuation and Slurm signals require Sunbird
verification.
