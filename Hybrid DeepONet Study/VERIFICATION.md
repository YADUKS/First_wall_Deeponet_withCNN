# Local software verification

17 December 2026. Production GPU jobs have not been submitted.

- Hybrid architecture and parameter count match the controlled four-layer,
  width-20, latent-128 baseline. The GELU branch initialises identically to
  the original dense branch; only the trunk uses SIREN initialisation.
- Checkpoint reconstruction reproduces predictions exactly. Full and chunked
  gradients agree to floating-point tolerance. Diagnostic logging is checked
  to leave training losses and updated parameters unchanged.
- The default grid contains 12 frequency/LR candidates and retains the
  original data protocol, tuning size, final size and group seeds.
- Source-data/physics copies match the existing study. Output guards reject
  writes into the original study; frozen reference metadata changes are rejected.
- The Slurm dependency graph was checked with mocked submissions, and all five
  shell scripts passed Bash syntax checking.
- A tiny real-NGSolve workflow created two-seed reference fixtures beneath this
  folder's ignored verification directory, froze their hashes, bound their data
  and results, ran a reduced hybrid tuning grid, evaluated validation load
  responses, selected using validation relative L2, trained final models and
  rendered the three-way comparison, contours, probes and diagnostic heatmaps.
- Every fixture baseline file remained byte-identical throughout hybrid work.
  Tuning candidates produced validation diagnostics without test evaluations.
- Interrupted and uninterrupted hybrid runs produced identical final weights
  and loss histories; completed work was reused on repeated execution.

The fixture uses a coarse grid/mesh and two epochs to check software behaviour.
Its errors are not production accuracy estimates. Local checks used Python
3.14.3 and PyTorch 2.11.0+cu128 on CPU. Sunbird should reuse the working Python
3.12/PyTorch 2.6 environment from the completed baseline experiment.
