# Fixed Geometry Diagnostic Study: operating-input transmission

Status: proposed protocol for discussion. This document authorises no job
submission and contains no implementation changes. The diagnostic study precedes
any new final DeepONet--FNO comparison.

## 1. Question and evidence

Determine why the existing GELU DeepONet loses operating-input sensitivity, and
identify a training formulation that retains the independent effects of mass
flow and spatial heat flux across both known geometries.

Checkpoint inspection established the following:

- All ten first-branch GELU outputs are numerically zero on the audited inputs
  for final seeds 2026, 31415 and 27182. Their branch outputs are essentially
  constant, and their test RMSEs are approximately 51 K.
- Final seeds 321 and 777 retain two responsive first-layer neurons. Their
  operating-input Jacobians have two significant directions at the inspected
  reference conditions, with weak responses to several spatial coefficients.
- Of the 25 architecture-stage best checkpoints, 21 have effectively constant
  branch outputs within both families, and four retain appreciable sensitivity
  in only one family.
- The operating inputs are present and normalised. The confirmed failure
  mechanism is saturation inside the trained branch. The exact optimisation
  event that causes saturation remains unverified.

These observations motivate input scaling and learning-rate controls. They do
not establish that either intervention will solve the problem or that GELU or
DeepONet is generally unsuitable.

## 2. Fixed scope

- Wall: 36 x 21 mm.
- Circle: diameter 12 mm.
- Rounded rectangle: width 15 mm, height 12 mm, corner radius 1 mm.
- Both channel centres: (18, 12) mm; top solid clearance: 3 mm.
- One combined model learns both families in every experiment.
- Heat flux: two-harmonic Fourier profiles, pointwise 0.2--0.5 MW/m2.
- Mass flow: 0.01--0.1 kg/s per channel.
- Preserve the original constant material/fluid properties, convection
  calculation, boundary conditions, 128 x 96 learning grid, 0.8 mm maximum mesh
  size, second-order FEM and polygonal boundary resolution.
- All networks retain GELU. This study is separate from the hybrid/SIREN work.
- The original results, checkpoints, dataset and source remain a reference.
  Future implementation uses an isolated `diagnostics/operating_inputs_v1/`
  namespace beneath this study, including separate plans and outputs.

## 3. Preparation and numerical checks

The downloaded exports contain checkpoints, predictions, histories and plans,
but no complete FEM training dataset. Before execution, read the original data
on HPC or copy the required training/validation arrays and FEM caches into the
isolated diagnostic namespace. Do not infer training temperatures from test
predictions or solve the existing cases again unnecessarily.

Check dataset/checkpoint identities, operating values, geometry/SDF identity,
masking and temperature units. Confirm that changing each scalar reaches the
expected branch columns and FNO channels. Check first-layer decomposition and
input derivatives against finite differences on frozen checkpoints.

For this mechanistic study, freeze the original 800-case training-pool
normalisation from the audit/checkpoints for temperature, SDF and operating
inputs. Use it for every task and arm, including constant input dimensions;
record that these statistics come from the larger original training pool.
Do not describe these experiments as training-size/scaling comparisons.
Allow normalised temperatures outside [0, 1]; do not clip them.

All test cases already inspected are development information. Neither they nor
the new diagnostic probes are an untouched final test set. A future final
comparison requires a separate, freshly reserved test set after design choices
are frozen. No final-test generation or evaluation is part of this plan.

## 4. Phase A: twelve short runs using existing training data

Purpose: observe when saturation begins and separate an SDF-scaling effect from
a learning-rate effect before generating new FEM cases.

Use the first 16 original training cases per family: 32 cases total, nested in
the existing pool. This is an attempt to fit a small training set, not an
accuracy/generalisation estimate. Use the original validation cases only for
development plots; do not select checkpoints by test performance.

Keep four hidden layers of width 10 in both branch and trunk, latent dimension
128, original output bias initialisation, Adam, batch size 8, masked MSE, FP32,
gradient clipping at 1.0 and the original trunk inputs. Use the same initial
parameter tensors and minibatch order within each seed across all four arms.

Let `s = (SDF - original_sdf_mean) / original_sdf_std` and `N = 128 * 96`.

| Arm | Branch SDF input | Operating input | Constant learning rate |
|---|---|---|---:|
| A0 | `s` | Original six z-scored scalars | 3e-4 |
| A1 | `s` | Original six z-scored scalars | 3e-5 |
| A2 | `s / sqrt(N)` | Original six z-scored scalars | 3e-4 |
| A3 | `s / sqrt(N)` | Original six z-scored scalars | 3e-5 |

The SDF intervention is a deterministic change of scale, retaining every input
and parameter. Do not add centring, an encoder, another activation, different
initialisation or extra regularisation to these arms. A0 is the original input
and initial-LR control on this small subset, not an exact replay of an old
800-case run.

Seeds: 777, 2026 and 31415, matched across arms. They deliberately include one
previously better seed and two collapsed seeds. Their frequency of failure is
a diagnostic observation, not an unbiased estimate over random seeds.

Budget: 4 arms x 3 seeds = 12 runs, up to 1,000 epochs each (4,000 optimiser
updates at batch size 8). Use constant LR and no scheduler or patience stopping
in all arms to isolate the two factors. Stop only for nonfinite values or an
execution failure, and retain the failed run's diagnostics.

Record at initialisation, every update for the first 200 updates, and every
20 updates thereafter:

- Training/validation RMSE and temperature-rise relative L2, separately by
  family; also mean bias and peak-temperature error.
- Pre- and post-GELU distributions for every branch layer; GELU derivative
  magnitudes, numerical-zero fractions and per-neuron operating variation.
- Contributions `W_sdf * s`, `W_op * o` and bias to the first layer. Calculate
  them on training/probe inputs, not from weight norms alone.
- Gradient norms before/after clipping for SDF columns, operating columns,
  subsequent branch layers and trunk; actual parameter-update norms.
- Branch-latent variation within each family and the singular values of the
  operating-input Jacobian, using fixed reference scales.
- Physical-field sensitivity to each operating input for each family. Record
  finite differences alongside automatic derivatives.

Save early checkpoints at updates 1, 2, 5, 10, 20, 50, 100, 200, 500, 1,000,
2,000 and 4,000, plus the best training and final states. Ensure diagnostic
monitoring does not change RNG state, minibatch order or model parameters.

### Phase A decision

Compare all four arms; report the two main effects and their interaction.
Prioritise retaining the operating pathways consistently across all three
seeds and both families, then training-fit quality. A mean training RMSE below
1 K is an aspirational fit target, not an engineering acceptance threshold or
proof of adequate capacity. Failure to meet it is recorded and investigated.

Report both complete saturation and partial loss of independent directions.
For Jacobian spectra, use a declared numerical-rank tolerance
`max(1e-4 K per reference input SD, 1e-3 * largest singular value)` after
weighting spatial rows to give a physical RMS norm. Report the singular values
as well as the rank; do not equate a nonzero numerical response with a correct
physical response.

Advance one reproducibly healthy intervention to Phase B. If several qualify,
prefer an intervention that changes one factor; use development-validation
temperature-rise error to break a remaining tie. If none qualifies, diagnose
the trace before expanding the run matrix. Additional centring, separate
learning rates or a compact geometry representation then require a new,
explicitly documented arm rather than an unreported combination of changes.

## 5. Phase B: separate the physical dependencies

Use the reference condition

`mass flow = 0.055 kg/s; [q0,a1,b1,a2,b2] = [350000,0,0,0,0] W/m2`.

| Task | Varying quantities | Fixed quantities | Training / validation cases |
|---|---|---|---:|
| H: heating amplitude | Uniform `q0` over 0.2--0.5 MW/m2 | Reference flow; harmonics zero | 128 / 32 |
| S: heating pattern | `a1,b1,a2,b2` | Reference flow; `q0=0.35 MW/m2` | 128 / 32 |
| M: mass flow | Flow over 0.01--0.1 kg/s | Reference uniform heat flux | 128 / 32 |
| J: joint operating problem | Flow and all five Fourier coefficients | The two known geometries | 128 / 32 |

Each split is balanced between families. For J, reuse the first 64 training
and first 16 validation cases per family from the original corresponding
splits. Do not move cases between roles. These splits remain nested in the
original 400-case tuning prefix and validation set.

For H, S and M, use deterministic scrambled-Halton designs with the seed and
traversal saved in a manifest. The dimensions represent only the variables
listed for that controlled task. This is deliberately a new diagnostic design,
not a claim to preserve the original operating samples for those three tasks.

For S enforce analytically

`sqrt(a1^2+b1^2) + sqrt(a2^2+b2^2) <= 150000 W/m2`.

Check the resulting sampled grid profiles too. Preserve independently varied
sine/cosine directions rather than using a single amplitude multiplier of one
fixed profile. Record distributions, correlations and split coverage.

Reserve the probe cases below before drawing training/validation cases; reject
duplicate geometry/load/flow keys across roles. Sharing a case across tasks in
the same diagnostic role is allowed and recorded; it is not an independent
observation. Keep manifests and FEM caches immutable.

### Explicit diagnostic probes

For each geometry, reserve the following 14 operating conditions:

1. The reference condition.
2. Two `q0` perturbations: reference +/- 50000 W/m2.
3. Eight harmonic perturbations: +/- 50000 W/m2 in each of `a1,b1,a2,b2`
   independently, with all other quantities at reference values.
4. Two mass-flow cases: 0.02 and 0.09 kg/s at reference heating.
5. One midpoint case: `a1=b1=25000 W/m2`, other harmonics zero, at reference
   `q0` and flow. It is the midpoint of the positive-a1 and positive-b1 probes.

All these flux profiles satisfy the bounds. The midpoint supplies an explicit
bounded linearity check in temperature rise, independently of contour quality.

Use the relevant probes for each controlled task and all thirteen single-input
reference/perturbation cases for J. These are openly inspected diagnostics,
not final test cases. Use a shared FEM cache for repeated probe conditions.

New FEM budget: H/S/M each need 128 + 32 = 160 unique training/validation
cases, plus 14 probes per family shared across tasks: 480 + 28 = 508 new solves
if there are no previously cached identical cases. J adds no new training or
validation solves. Save heat-balance residuals for every solve and common
physical quadrature for probes. Direct solves are the reference for this study;
do not replace their labels with neural-network predictions or inferred scaling.

### Models and training budget

Train from scratch on each task:

- D0: original four-layer, width-10 GELU DeepONet, original input scale,
  initial LR 3e-4.
- D1: the single intervention selected by Phase A, retaining the same
  architecture. Serialize its input transform and apply it identically during
  training, validation, arbitrary queries and checkpoint reconstruction.
- F0: fixed previous FNO winner: GELU, four blocks, width 16, y/x modes 20/27,
  padding 8, nine coefficient-input channels, initial LR 1e-3.

Use matched seeds 777, 2026 and 31415; original masked MSE, bias rule, batch
size, FP32, Adam and clipping. Use the original validation-MSE scheduler
(patience 200, factor 0.5) and early-stopping patience 800, with a maximum of
2,000 epochs. Apply the same validation checkpoint rule to every model.

For each task and seed, D0/D1 share initial weights and minibatch order.
Report actual LR histories and timing. F0 is a positive control, not a new FNO
search and not a parameter-matched model.

Budget: 4 tasks x 3 models x 3 seeds = 36 runs. No architecture or activation
search is part of this phase. Do not interpret differences between tasks as
sample-efficiency results: the functions, sampling and reference distributions
differ despite matched case counts.

## 6. Reference checks, outputs and interpretation

Before scoring surrogates, verify the FEM midpoint identity for fixed geometry
and flow in temperature rise above 300 K. Use common query points; record
absolute/relative discrepancy, linear-system heat balance and discretisation.
Check the reference peak-temperature trend with mass flow. If an expected
reference identity fails materially beyond numerical tolerance, investigate
the labels before interpreting model failures.

For every trained model report:

- Training and development-validation mean-case RMSE and temperature-rise
  relative L2, by family, with every seed displayed.
- Mean and worst peak-temperature errors and signed peak underprediction.
- Solid/interface physical errors at the explicit probes, with grid
  reconstruction error reported separately for FNO.
- Probe response relative L2, magnitude/gain and spatial alignment. Use heat
  flux units for heating gains and kg/s for mass-flow gains; do not put flow
  perturbations into the heat-flux gain formula.
- Linearity defect for the midpoint; mass-flow response and peak trend.
- Complete and partial branch saturation, derivatives and effective response
  rank. Compare model response directions with the FEM finite-difference
  directions on the same points and reference input scales.
- Valid denominators and counts for every ratio/alignment. Leave undefined
  values undefined, and always state how many cases/seeds were included.
- Parameter counts and synchronized training/validation time. Report diagnostic
  overhead separately; do not claim an FEM speedup without a matching benchmark.

Proposed working targets for a successful diagnostic are: no sustained branch
collapse; representation of all FEM-resolved varying directions; development
temperature-rise relative L2 <= 2%; and mean probe response relative L2 <= 10%
for each family, with individual probes and seed failures retained. These are
diagnostic targets, not safety/design tolerances or evidence of final test
accuracy. A correct trend or linearity identity alone cannot pass a model with
an incorrect response magnitude.

## 7. Conditional capacity check and stopping decisions

If operating sensitivity survives but training fit remains poor, separate
capacity from signal loss on one diagnosed task:

- Wb: increase only branch hidden width from 10 to 80.
- Wt: increase only trunk hidden width from 10 to 80.

Keep four layers, latent 128 and the selected conditioning/training settings;
use the three matched seeds. This adds at most six runs, on a single task,
after documenting why it was selected. This is a contingency, not an automatic
extension or a substitute for a final search.

Interpret outcomes explicitly:

- Scaling helps at both LRs: evidence for sensitivity to the SDF input scale.
- Lower LR helps both representations: evidence for optimisation step-size
  sensitivity.
- Only their combination helps: report the interaction; do not attribute the
  result to either factor alone.
- Healthy branch but poor fit: examine capacity, trunk representation and
  optimisation using the controlled tasks and conditional capacity check.
- Components succeed but J fails: investigate joint conditioning/sample demand;
  do not claim the complete operating problem is solved.
- FNO also fails a controlled task: inspect data, budget and reference checks
  before interpreting the task as a DeepONet-specific limitation.

Maximum planned budget: 12 short Phase A runs, followed conditionally by 36
Phase B runs; up to six additional capacity runs only if justified. Do not
launch all phases as one automatic chain. Review the Phase A traces first.

## 8. Deliverable and boundary

The diagnostic report should show the first saturation event in representative
traces; paired effects of scaling/LR; results for H/S/M/J; independent response
directions; all seed outcomes; and a supported recommendation for the next
comparison. Preserve the unsuccessful controls as results.

This plan does not authorise implementation or execution. After discussing it,
the next action is to implement and verify the isolated diagnostic workflow,
then execute Phase A when requested. A new final comparison, fresh final test
set, broader architecture tuning, mesh-convergence study and hybrid/SIREN
experiments remain separate subsequent work.
