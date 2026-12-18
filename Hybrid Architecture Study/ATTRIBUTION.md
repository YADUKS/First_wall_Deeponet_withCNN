# Attribution

This isolated follow-up inherits the spatial first-wall physics, data processing,
training and evaluation from the adjacent `Hybrid DeepONet Study` and
`Siren Study`. Existing studies and
their source/results are preserved. Original notices and the GPL-3.0 licence
are retained; see LICENSE and the adjacent studies' attribution files.

The hybrid uses a GELU branch with the original dense-network initialisation,
and a SIREN trunk following Sitzmann et al., *Implicit Neural Representations
with Periodic Activation Functions*, NeurIPS 2020,
https://github.com/vsitzmann/siren. It retains the DeepONet latent inner product
of Lu et al., *Learning nonlinear operators via DeepONet based on the universal
approximation theorem of operators*, Nature Machine Intelligence (2021).

The joint depth/width/frequency/learning-rate planner, allocation controller,
checkpoint continuation, case journals and validation search figures are new
local additions. They preserve the original mathematical solver and model
implementations while extending experiment orchestration and recovery.
