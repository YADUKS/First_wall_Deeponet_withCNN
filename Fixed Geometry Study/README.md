# Fixed Geometry Study: GELU-DeepONet versus FNO

A separate study inside `First_wall_Deeponet_withCNN`. All new source, FEM data,
plans, checkpoints, logs and figures stay here. The existing spatial, SIREN and
hybrid studies are preserved. Both models are tuned and trained from scratch.

## Geometry and operating conditions

All lengths below are in mm. The wall is 36 wide by 21 high. Coordinates start
at its bottom-left corner. The 3 mm top clearance is the solid gap from the
heated top surface to the uppermost channel boundary, not to the centre.

| Property | Circle | Rounded rectangle |
|---|---:|---:|
| Diameter | 12 | - |
| Width | - | 15 |
| Height | - | 12 |
| Corner radius | - | 1 |
| Centre (x, y) | (18, 12) | (18, 12) |
| Rotation | 0 | 0 |
| Top clearance | 3 | 3 |
| Bottom clearance | 6 | 6 |
| Left and right clearances | 12 | 10.5 |

Exactly one geometry per family is repeated in every split. One combined
DeepONet and one combined FNO learn both shapes, identified through their SDFs.
There is no geometry variation, scaling-size sweep or geometry OOD experiment.

Heat flux retains the original bounded two-harmonic spatial Fourier profiles,
with five coefficients `[q0, a1, b1, a2, b2]` and pointwise bounds of
0.2--0.5 MW/m2. Mass flow remains 0.01--0.1 kg/s per channel. The original
Eurofer/helium properties, smooth Colebrook/Gnielinski convection calculation,
128 x 96 grid, 0.8 mm maximum mesh size and second-order FEM are retained.
Different channel areas lead to different velocities and convection coefficients
at equal mass flow, as in the original physics calculation.

## Preserve the original load and flow samples

`src/data/operating_design.py` replays the original variable-geometry spatial
design with the same dimensions, scrambled Halton seeds, geometry acceptance
and val/test/train traversal. Only after selecting each original case does it
replace the geometry. Removing geometry coordinates from the sampler would
change the operating samples, so this implementation keeps them during replay.
The legacy D/W/H ranges in the configuration control this replay only; the
new FEM geometries use the explicit `fixed_*` dimensions and clearance.

The source design has 800 training, 50 validation and 50 test cases per family.
This study takes the first 400 accepted training cases and all 50/50 holdouts
per family. The 200-case tuning prefix is nested within those 400 cases.

If `study.json`'s `source_dataset` exists (by default the adjacent SIREN dataset),
generation validates the replay against its case IDs, split identities and
exact operating values, opened read-only. A mismatch stops generation. If the
file is absent, the same values are reconstructed deterministically without
requiring old FEM results. Set `source_dataset` to an empty string for explicit
replay-only use. Keep the working baseline Python/NumPy/SciPy versions for the
closest reproducibility; an available source provides an explicit identity check.

Source case IDs, source geometry IDs and the operating-manifest digest are saved
in the new dataset and dataset audit. Original temperatures are never reused:
all 1,000 cases receive new FEM solutions on the fixed channels. Repeated
geometry IDs are allowed; duplicate geometry/load/flow cases across splits are
rejected. Auxiliary paired-load FEM references are additional evaluation solves,
not training cases, and are cached only in this study.

| Split | Circle | Rectangle | Total |
|---|---:|---:|---:|
| Training pool / final training | 400 | 400 | 800 |
| Tuning training prefix | 200 | 200 | 400 (part of the pool) |
| Validation | 50 | 50 | 100 |
| Test | 50 | 50 | 100 |

Temperature and operating normalisation use only the full new 800-case training
pool; SDF normalisation uses the selected training prefix, following the original
normalisation algorithm. The old 1,600-case pool is not solved for this study.

## Hyperparameter protocol

DeepONet uses the original MLP branch and trunk with GELU hidden activations,
linear latent outputs, latent dimension 128 and the original inner product and
bias. It keeps flattened SDF plus six operating inputs in its branch and
`(x/Lx, y/Ly, local SDF)` in its trunk. Both networks use the same depth/width
choice during the original architecture search; they are not tuned independently.

| Model | Architecture stage | Following stages | Tuning runs |
|---|---|---|---:|
| GELU-DeepONet | Layers 2/4/6/8/10 x neurons 10/20/40/80/160 | LR 3e-4/1e-3/3e-3 on selected architecture | 25 + 3 = 28 |
| GELU FNO | Blocks 2/3/4/5/6 x width 16/24/32/48/64 | y modes 8/12/16/20, then LR 3e-4/1e-3/3e-3 | 25 + 4 + 3 = 32 |

FNO retains its original nine coefficient-input channels and padding of 8. Its
x modes follow `round(modes_y * Nx / Ny)`: 11/16/21/27 for the default grid.
This is the original staged search, not a joint Cartesian search across every
architecture/mode/LR combination. Architecture search starts at LR 1e-3.

Tuning seed is 123; each tuning run has up to 5,000 epochs. Selection uses the
lowest validation mean-case relative L2 in kelvin. Test data are not evaluated
for tuning candidates. Adam, masked loss, scheduler, clipping, early stopping,
batch size and precision follow the existing study. Validation heatmaps and
LR/mode curves are saved alongside each stage's winner and CSV.

Each winner is then trained from scratch on 800 cases for up to 5,000 epochs,
with seeds 321, 777, 2026, 31415 and 27182. Total: **60 tuning + 10 final runs**.
The earlier FNO winner is not substituted for this dataset's tuning result.

## Sunbird setup

After committing/pushing the new folder and pulling on Sunbird:

```bash
cd "/scratch/$USER/First_wall_Deeponet_withCNN/Fixed Geometry Study"
export SBATCH_ACCOUNT=YOUR_ALLOCATION
export MAX_PARALLEL=5
export STUDY_PYTHON="$(cd '../Siren Study' && pwd)/.venv/sunbird312/bin/python"
mkdir -p outputs/slurm plans
"$STUDY_PYTHON" --version
bash -c 'source jobs/sunbird/common.sh'
"$STUDY_PYTHON" run.py config
```

Reuse the same working Python 3.12 environment and module setup as the completed
baseline jobs. If it is elsewhere, set the actual absolute interpreter path.
The launcher requires `STUDY_PYTHON` and checks Python/dependencies explicitly;
it does not fall back to the old Python 3.9 environment. No reinstall is needed
for a working baseline environment. Repeat the exports after reconnecting.

CPU jobs use `compute`, four cores, 16 GB RAM and 24 hours. Training tasks use
`accel_ai`, one A100, four cores, 32 GB RAM and 24 hours. `MAX_PARALLEL` throttles
each array, not the whole study: two model arrays can run up to ten GPUs with
the default setting. Running the hybrid study concurrently adds its own tasks.

## Automatic submission

```bash
bash jobs/sunbird/start.sh
```

A CPU job generates and audits the FEM dataset. An `afterok` controller submits
the two architecture arrays, validation selectors, subsequent tuning stages,
two final arrays and CPU comparison. Batch controllers require the site's usual
permission to submit Slurm jobs from compute nodes. Failed prerequisites stop
the dependent chain. Submission records are in `plans/submissions/`.

## Manual submission

Use this route OR automatic submission. Run each stage only after its stated
prerequisites show `COMPLETED` with exit code `0:0`.

```bash
# 1. CPU data generation and audit; wait for completion.
sbatch --account="$SBATCH_ACCOUNT" --job-name=fixed_fem \
  jobs/sunbird/cpu.sh generate --cpu-threads 4

# 2. Architecture searches; each command also submits its dependent selector.
bash jobs/sunbird/submit.sh deeponet architecture plans/deeponet_architecture.json
bash jobs/sunbird/submit.sh fno architecture plans/fno_architecture.json

# 3. After both architecture selectors complete:
bash jobs/sunbird/submit.sh deeponet lr plans/deeponet_lr.json \
  --winner plans/deeponet_architecture.winner.json
bash jobs/sunbird/submit.sh fno modes plans/fno_modes.json \
  --winner plans/fno_architecture.winner.json

# 4. After the FNO modes selector completes:
bash jobs/sunbird/submit.sh fno lr plans/fno_lr.json \
  --winner plans/fno_modes.winner.json

# 5. After both LR selectors complete:
bash jobs/sunbird/submit.sh deeponet final plans/deeponet_final.json \
  --winner plans/deeponet_lr.winner.json
bash jobs/sunbird/submit.sh fno final plans/fno_final.json \
  --winner plans/fno_lr.winner.json

# 6. After all ten final tasks complete:
sbatch --account="$SBATCH_ACCOUNT" --job-name=fixed_comparison \
  jobs/sunbird/cpu.sh compare
```

Monitor jobs and logs:

```bash
squeue -u "$USER"
sacct -X -u "$USER" --starttime="$(date -d '7 days ago' +%F)" \
  --format=JobID%22,JobName%30,State%20,ExitCode,Elapsed
ls -lt outputs/slurm | head -n 20
tail -F outputs/slurm/YOUR_JOB_LOG.out
```

Repeat an identical individual-stage submission to recover an interrupted
array: matching completed work is skipped, and incomplete training resumes
weights, optimizer, scheduler and loader/Torch RNG state. Cancel obsolete
pending selectors/controllers before submitting a replacement chain. Plans are
immutable; changed settings require a new plan and experiment/data namespace.

## Outputs and interpretation

- `outputs/dataset_audit/`: geometry, original operating-case mapping, split,
  normalisation and source-code identities.
- `plans/`: immutable stage plans, validation winners, architecture heatmaps,
  LR/mode curves and per-stage CSVs.
- `experiments/GELU_DeepONet/outputs/` and `experiments/FNO/outputs/`: checkpoints,
  losses, timing, predictions, physical errors, paired-load responses and probes.
- `outputs/comparison/`: matched-seed accuracy/cost summaries, family metrics,
  convergence, response plots, contours and seven temperature/error probes.

Default field figures show three operating cases per geometry (low/median/high
DeepONet test RMSE), at seed 321. Generate figures for all 100 test cases with:

```bash
sbatch --account="$SBATCH_ACCOUNT" --job-name=fixed_all_figures \
  jobs/sunbird/cpu.sh compare --all-cases
```

For offline plotting, download `plans/` and the complete two model result
exports (including cached predictions and probes) into this study. Comparison
figures do not require FEM data or model weights. Hyperparameter conclusions
are validation-only; final errors measure new operating conditions on the two
known shapes. They do not measure generalisation to unseen geometries. Both
activation and geometry differ from the earlier SIREN study, so a change in
accuracy alone does not isolate the effect of geometry.

## Software checks

```bash
"$STUDY_PYTHON" tests/run_checks.py --unit-only
"$STUDY_PYTHON" tests/run_checks.py
```

The full check uses tiny real FEM data, a reduced search and two epochs under
ignored `verification/`. It checks the complete two-model workflow, fixed
geometry identity, original load/flow values, test separation, exact training
resumption and report exports. Run the full check in a CPU allocation rather
than on the login node. Its errors are not production accuracy estimates.
