# Manual batches for Hybrid Architecture Study

All ten trials 0--9 completed successfully on Sunbird. Continue at 10--19.
This route uses direct GPU submissions and creates no continuation-controller
jobs. Existing plans, completed results and training checkpoints are retained.
It works with the existing Sunbird code; no code pull is needed to use it.

Run one tuning batch at a time. Wait until every task in the current batch has
completed successfully before submitting the next range. Do not paste all batch
commands at once: that would exceed the submission limit again.

## Set up the Sunbird shell

```bash
cd "/scratch/$USER/First_wall_Deeponet_withCNN/Hybrid Architecture Study"
export SBATCH_ACCOUNT=scw7010
export STUDY_PYTHON="$(cd '../Siren Study' && pwd)/.venv/sunbird312/bin/python"
```

## Monitor each batch

`sbatch` prints its job ID. Replace JOB_ID below with that value.

```bash
squeue -u "$USER"
sacct --array -X -j JOB_ID --format=JobID%22,JobName%28,State%20,ExitCode,Elapsed
```

A cooperative checkpoint stop can show FAILED / 75:0; TIMEOUT is also resumable.
For these cases, repeat the SAME batch command before advancing. The worker
skips completed matching trials and resumes incomplete trials from the latest
checkpoint. Inspect other nonzero failures instead of repeatedly resubmitting.
The 5,000-epoch budget remains cumulative across allocations. Use sacct from
this login shell; the compute-node controller's accounting access caused the
reported failure. Live kernel locks prevent two workers writing the same trial,
but submit each batch only after its previous allocation has ended.

## Tuning trials 10--19

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=10-19%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 20--29

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=20-29%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 30--39

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=30-39%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 40--49

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=40-49%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 50--59

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=50-59%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 60--69

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=60-69%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 70--79

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=70-79%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 80--89

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=80-89%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 90--99

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=90-99%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 100--109

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=100-109%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 110--119

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=110-119%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 120--129

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=120-129%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 130--139

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=130-139%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 140--149

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=140-149%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 150--159

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=150-159%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 160--169

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=160-169%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 170--179

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=170-179%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 180--189

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=180-189%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 190--199

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=190-199%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 200--209

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=200-209%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 210--219

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=210-219%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 220--229

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=220-229%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 230--239

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=230-239%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 240--249

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=240-249%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 250--259

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=250-259%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 260--269

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=260-269%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 270--279

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=270-279%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 280--289

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=280-289%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 290--299

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=290-299%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 300--309

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=300-309%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 310--319

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=310-319%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 320--329

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=320-329%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 330--339

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=330-339%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 340--349

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=340-349%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 350--359

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=350-359%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 360--369

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=360-369%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 370--379

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=370-379%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 380--389

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=380-389%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Tuning trials 390--399

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_tune --array=390-399%10 jobs/sunbird/gpu.sh plans/hybrid_tune.json
```

## Select after all 400 tuning trials complete

Check recorded completion before submitting the selector:

```bash
"$STUDY_PYTHON" run.py status --plan plans/hybrid_tune.json
```

It must show 400 completed trials. Then submit selection on a CPU node:

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_select jobs/sunbird/cpu.sh select --plan plans/hybrid_tune.json --winner plans/hybrid.winner.json
```

Wait for the selector to complete successfully, then check:

```bash
ls -lh plans/hybrid.winner.json plans/tuning_diagnostics.csv
```

## Create and submit the five final runs

```bash
"$STUDY_PYTHON" run.py plan --stage final --plan plans/hybrid_final.json --winner plans/hybrid.winner.json
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_final --array=0-4%5 jobs/sunbird/gpu.sh plans/hybrid_final.json
```

Wait for all five to complete successfully. Repeat this final-array command if
it needs checkpoint continuation, using the same final plan.

```bash
"$STUDY_PYTHON" run.py status --plan plans/hybrid_final.json
```

## Generate the FNO comparison

Once all five final trials show complete:

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=arch_comparison jobs/sunbird/cpu.sh compare
```

After comparison completes successfully:

```bash
ls -lh outputs/comparison/accuracy_summary.csv outputs/comparison/family_metrics.csv outputs/comparison/comparison.json
```

This route does not use start.sh, submit.sh, run.py submit or the automatic
pipeline. Future batches and paused trials are submitted manually. The complete
scientific search remains 400 tuning configurations plus five final runs.
