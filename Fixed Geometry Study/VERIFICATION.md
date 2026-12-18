# Local software verification

17 December 2026. No production GPU jobs have been submitted.

- All eight focused checks passed: exact channel outlines and clearances,
  geometry identity in the dataset configuration, the 70-run production budget,
  original GELU DeepONet/FNO initialisation, checkpoint reconstruction, chunked
  gradients, original load/flow identity and nested prefixes, read-only source
  validation and mismatch rejection, unchanged physics/model sources, output
  isolation and mocked Slurm dependencies.
- The complete production operating design was reconstructed without FEM:
  1,000 unique geometry/load/flow cases, exactly two geometry identities,
  400 training + 50 validation + 50 test cases per family. Its operating manifest
  digest in the local environment was
  `757402510c441776046f4a2e33a557860cd259f9ff3c2b5bfb62d31f11133a38`.
- A small real-NGSolve end-to-end run used the agreed channel dimensions,
  a 24 x 16 grid, coarse first-order FEM, a reduced depth/width/mode/LR search,
  two epochs and two final seeds per model. It completed generation, dataset
  auditing, both staged searches, validation selection, final training, held-out
  grid/physical errors, paired-load response checks, probes, timing benchmarks,
  convergence figures and comparison contours/probes.
- Dataset checks verified identical SDF/masks within each fixed family, unique
  operating cases across splits and exact correspondence to replayed original
  load/flow inputs. No tuning candidate produced test metrics.
- Interrupted and uninterrupted GELU-DeepONet training produced exactly equal
  final weights and loss histories. Repeating completed work reused it.
- All five Sunbird scripts passed `bash -n`; all Python sources compiled.
  A generated comparison contour was inspected for geometry, units and labels.
- SHA-256 checks across all 235 previously tracked repository files found no
  changes. Only the new `Fixed Geometry Study` folder was added.

The coarse two-epoch run verifies software behaviour, not comparative accuracy.
Its artifacts remain under ignored `verification/`. Local checks used the
workspace Python 3.14/PyTorch 2.11 environment on CPU. Sunbird should reuse the
working Python 3.12/PyTorch 2.6 environment from the completed baseline study.
The production source dataset was not available locally; the read-only source
verification path was checked with an original-format operating-data fixture.
An available Sunbird source dataset is checked again before FEM generation.
