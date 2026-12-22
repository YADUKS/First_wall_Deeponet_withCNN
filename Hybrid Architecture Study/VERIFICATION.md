# Local software verification

18 December 2026. No production jobs were submitted to Sunbird.

- Ten focused checks passed. The default immutable grid contains exactly
  400 distinct trials, with the agreed depths, widths, four frequencies and
  four learning rates. Both networks share each selected depth/width; hidden
  frequency stays 30, tuning size is 400 total and the five final seeds and
  800-case training size are retained.
- GELU/SIREN checkpoint reconstruction, chunked/full gradients and unchanged
  updates with diagnostic logging were checked. Original data processing,
  FEM physics and DeepONet/FNO model source copies remain byte-identical.
- Mocked Slurm tests cover afterany dependencies, batching, prioritising an
  unfinished trial, skipping completed trials, releasing selection only when
  all candidates finish, fatal/cancelled job handling and bounded allocation
  retries. Tests submit no actual scheduler jobs.
- A real-NGSolve workflow created tiny FNO/data fixtures only under ignored
  `verification/`, froze all reference-file hashes, bound them read-only,
  deliberately paused hybrid training after epoch one and verified that
  selection rejected it. It then resumed, completed a 16-configuration joint
  grid and two final seeds, evaluated grid/physical/paired-load errors,
  exported probes and benchmarks, and rendered the hybrid-versus-FNO report.
- Four-epoch interrupted and uninterrupted CPU runs produced exactly equal
  weights, optimiser and scheduler state, loss/diagnostic histories and RNG
  state. Cases covered cooperative epoch-boundary stops, signal requests,
  fallback to the best checkpoint, and restoration after the best-model file
  was deliberately made inconsistent with its recovery checkpoint.
- Physical evaluation was paused after one case; the next invocation reused
  that case's journal and evaluated only the remaining case.
- No tuning candidate produced test metrics. Final cached fields/probes,
  completion markers and the two-model report were checked. Repeated execution
  reused completed trials. Every frozen reference file remained unchanged.
- The full end-to-end workflow passed, then passed a repeated complete check
  after recovery safeguards were added. A transient OneDrive replacement lock
  observed during verification is handled with a bounded Windows-only retry;
  atomic replacement retains the previous file if replacement cannot finish.
- All Python files compiled. All five Sunbird scripts passed `bash -n` and have
  LF line endings. A joint-search heatmap and final contour figure were inspected.
- SHA-256 verification of all **288 previously tracked repository files** found
  no changes. New source and generated checks stay inside this study folder.

The FEM fixture uses a coarse 24 x 16 grid, first-order elements, reduced model
sizes and two training epochs for workflow verification. Its errors are not
production accuracy estimates. Checks used the workspace Python 3.14/PyTorch
2.11 environment on CPU. Production should reuse the baseline Python
3.12/PyTorch 2.6 environment on Sunbird.

Real Slurm signal delivery, accounting permissions and CUDA continuation have
not been exercised locally. They must be verified on Sunbird. Abrupt termination
can replay work since the latest safe checkpoint; exact GPU bitwise equivalence
across different hardware or library versions is not promised. The controller
requires the site's normal ability to submit batch jobs from CPU compute jobs.

## Accounting-access correction

Sunbird logs subsequently showed all ten tasks in a submitted batch completing
successfully while its continuation CPU job failed to reach the accounting
database. The controller queried `sacct` before checking the completion markers.

The correction defers scheduler queries until an unfinished submitted task is
found. Fully completed batches advance without accounting access. Failed
accounting requests are cached, and recent job states can fall back to
`scontrol`. Unknown or purged states are still reported explicitly; they do not
imply success or permission to retry a cancellation.

All 15 focused tests passed, including five new regressions: the exact
400-trial scenario with tasks 0--9 complete advances to 10--19 without calling
accounting; unavailable accounting uses the controller fallback once per task;
array identities and states are parsed correctly; loss of both state sources
does not guess a result; delayed cancellation records retain the stop policy.
Python sources compiled. Scientific settings, plans, checkpoints, worker code
and all other studies were left unchanged by this correction. Live Sunbird
scheduler access still requires verification after deploying the fix.

## Sequential search route

The additional `staged_run.py` route uses separate controls, plans, run names
and output directories. Its production counts are 25 architecture, four
frequency, four learning-rate and five final-seed trials. Architecture begins
at initial LR 3e-5 and first omega 30; hidden omega remains 30 throughout.

- All 19 focused tests passed: the existing 15 joint-search/controller checks
  and four staged-search checks. New checks cover counts/settings, freezing
  preceding winners, phase-specific provenance, plan immutability, output/run
  separation, invalid initial values and incomplete-candidate rejection.
- `tests/run_staged_checks.py` passed a real-FEM workflow with a tiny grid of
  four architectures, two frequencies, two learning rates and two final seeds.
  A deliberate epoch-one pause exited 75, could not reach winner selection,
  and resumed to completion. Every tuning phase produced validation metrics
  only. Final runs produced test fields, physical/response diagnostics, probes
  and benchmarks, and completed trials were reused on repeat execution.
- Per-phase validation CSVs and PNG/PDF figures, final two-model CSVs,
  contours and probe figures were checked. The architecture heatmap and one
  final contour figure were inspected. All frozen FEM/FNO reference hashes
  were unchanged.
- The existing joint-search comparison command also completed after the
  shared report loader gained a separate fallback path for staged downloads.
  Python compilation and the two new Sunbird launch-script syntax checks
  passed; these checks submitted no cluster jobs.

The fixture uses a coarse grid and two training epochs; it verifies workflow
correctness rather than predictive performance. Production staged search has
not been run. GPU/Slurm signal delivery still requires Sunbird verification.
Manual phase submission retains safe checkpoints but requires the user to
resubmit paused tasks and explicitly launch each subsequent phase.

## Hidden-frequency extension

The additional `hidden_frequency_run.py` route freezes the completed staged
winner at two hidden layers of 40 neurons, first omega 10, latent size 128
and initial LR 3e-5. It creates five new tuning tasks for hidden frequencies
1, 5, 10, 20 and 50, and includes the completed hidden-30 tuning result as
the sixth validation candidate. The reused candidate is identified from the
actual staged LR plan/winner; no metric is hard-coded into the implementation.

- All **24 focused checks passed**: the existing 15 joint/controller checks,
  four staged checks and five hidden-frequency checks. New checks cover the
  exact five-new/six-total design, fixed settings, seed/size preservation,
  frequency-dependent sine/output initialization, checkpoint reconstruction,
  six-way selection, baseline ties, changed-source rejection, immutable plans
  and both final-run reuse/training decisions. Model size remains 505,737.
- `tests/run_hidden_frequency_checks.py` passed a tiny real-FEM workflow.
  It constructed a completed two-hidden-layer staged reference, froze its
  hashes, deliberately paused/resumed one new trial, completed five new
  frequencies and ranked all six candidates using validation only. A new
  winning frequency completed two fixture final seeds and the FNO report.
- A second tiny fixture compared hidden frequency 1 against the actual
  completed hidden-30 candidate. The old candidate won; the final plan
  reported zero new training tasks, reused both original final runs and
  produced the standard FNO comparison. Its new experiment files were
  unchanged by the final reuse calls.
- Every source staged/FNO/FEM file hash remained unchanged. No new tuning
  trial produced test metrics. Per-frequency CSVs and the PNG/PDF sweep,
  final contours/probes and study provenance were checked. The six-candidate
  validation figure was inspected and marks the reused candidate explicitly.
- Shared staged-worker changes are optional protocol hooks; the default
  staged route also ran through its original preparation, tuning phases and
  final workers in the fixture. The final report loader retains its existing
  behavior and additionally recognizes the hidden-frequency binding location.
  Python compilation, LF endings and `bash -n` checks passed for both new
  Sunbird launchers. No jobs were submitted.

Fixture training uses a coarse 24 x 16 FEM grid, width 8, latent size 8 and
two epochs. Its winners/errors are software checks rather than production
results. Actual Sunbird/CUDA operation and signal delivery remain untested
for this extension. The existing checkpoint/resume mechanism is retained;
paused jobs and later phases are submitted manually.
