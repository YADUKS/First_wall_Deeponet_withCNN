# Verification performed locally

Date: 15 December 2026. This is software verification, not a production
accuracy comparison. The full Sunbird experiment has not been submitted.

- Seven unit/regression checks passed: original FEM/data source identity,
  original experiment sizes/seeds/mode candidates, bounded reproducible load
  sampling, SIREN initialisation/gradients/checkpoint reconstruction,
  original-versus-new FNO initial weights and predictions, plan/path guards,
  and the Slurm array/selector dependency graph (mocked; no jobs submitted).
- A tiny real NGSolve dataset passed the complete two-model workflow:
  architecture/mode/LR tuning, validation-only selection, final models with
  two seeds, test grids, physical quadrature and paired-response metrics,
  exact interface probes, inference benchmarking and comparison CSV/PNG/PDFs.
- An interrupted SIREN run resumed to exactly the same weights and loss
  history as uninterrupted training. Repeating a completed final run reused
  its matching outputs.
- All four Sunbird shell scripts passed Bash syntax checking; Python sources
  compiled successfully.
- SHA-256 checks confirmed that all **133 pre-existing files** in
  `First_wall_Deeponet_withCNN` remained unchanged. All new files are beneath
  `Siren Study/`.

The tiny fixture uses a coarse mesh/grid, two epochs and a reduced search;
its errors are not estimates of production model accuracy. Generated check
artifacts are ignored beneath `verification/`. The local environment used
Python 3.14.3, PyTorch 2.11.0+cu128 (CPU execution), and SciPy 1.18.1; these
are not asserted to match the colleague's Sunbird environment.

Production GPU execution, allocation/partition availability and numerical
reproduction of the colleague's FNO winner still require the Sunbird run.
