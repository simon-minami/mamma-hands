# Multiview MANO fitting baseline

`tools/fit_multiview.py` fits each hand independently to eight synchronized
exocentric views. It takes the existing ARCTIC viewer/overfit manifest and either
an exported `predictions.npz` or explicitly requested GT 2D observations.
`configs/fitting_baseline.json` holds all numerical settings.

The fitter uses the same MANO assets, landmark ordering, and mean-pose convention
as the target generator. Intrinsics come from the manifest and world-to-camera
extrinsics from its `source_root/meta/misc.json`. Positions are world metres;
reprojection errors are original-image pixels. Left predictions are unmirrored
with `255-x` before undoing the crop. No GT hand parameters or mesh vertices are
used for initialization or optimization. The existing crops themselves are
annotation-derived.

## Run

Use the existing `mamma` environment, or install the optional fitting dependencies
with `pip install -e '.[fitting]'`. MANO model files must already be available.
The default model directory is the one used by the dataset preparation tool.

```sh
# Clean-observation diagnostic; source image numbers, not annotation row indices.
python tools/fit_multiview.py --ground-truth --frames 80 235 \
  --output runs/fitting_gt_baseline

# Controlled 2-pixel Gaussian noise, measured at 256x256 crop resolution.
python tools/fit_multiview.py --ground-truth --noise-crop-px 2 --frames 80 \
  --output runs/fitting_gt_noise2

# Actual network predictions; omit --frames to process all manifest frames.
python tools/fit_multiview.py \
  --predictions runs/notebook_setup_check/predictions.npz --frames 80 235 \
  --output runs/fitting_vitpose_baseline
```

Use `--side left|right|both`, `--device cpu|cuda:0`, or `--weighting
uniform|uncertainty|uncertainty_visibility`. CPU float64 with two threads is the
default. Existing nonempty output directories are rejected. Predictions are
matched by source-frame/camera/side, not by their row order; missing observations
are excluded. Landmark IDs must exactly match the baseline selection.

## Objective and stages

The stages are rigid palm alignment, full articulation, then pose plus shape.
Mean pose/shape are used initially. Wrist/palm landmarks are selected by dominant
root skinning weight among the 64 vertices. Pair-hypothesis triangulation requires
three inlier views, a minimum ray angle of 2 degrees, and a normalized pixel-error
threshold of 4. Weighted DLT uses row multipliers `sqrt(visibility_weight)/sigma`.
A rigid SVD alignment supplies the starting rotation and translation; stage one
refines them against the triangulated palm points with a squared 3D residual
scaled by 0.01 m. No independent scale is fitted.

Stages two and three minimize `weight * e²/(8²+e²)` per coordinate, where
`e = reprojection_residual/sigma_effective`, averaged over valid observations.
The weight is `max(p_visible,0.2)`. Predicted sigma is floored at one crop pixel
before conversion to original-image units and remains fixed while fitting.
Missing/nonfinite/out-of-crop/out-of-image observations are excluded. There is no
uncertainty upper cap, dynamic uncertainty update, or explicit pose prior.

In stage three, add `0.0001 * mean(beta²)` for 10 shape coefficients. A depth
barrier `1e4 * mean(relu(0.001-depth_m)²)` discourages landmarks behind cameras.
The complete optimization uses float64 and a translation parameter scale of
0.1 m. This changes optimizer conditioning, not the physical model or objective.

L-BFGS uses strong-Wolfe line search and at most 25/50/25 outer steps with 20
internal iterations per step. Three successive sufficiently small changes stop
a stage early. Budgets, robust scale, and prior weight are provisional. Stage
loss, outer steps, and closure evaluations are recorded; a finite solution can
still be in a local minimum or hit its iteration budget.

Uniform weighting uses one crop pixel as a fixed sigma and weight one; the
uncertainty-only mode uses predicted sigma and weight one. Both preserve the
same crop/image unit conversion as the baseline. Visibility is predicted for
network runs and oracle in GT-observation diagnostics.

## Outputs and verification

Each frame/hand produces a JSON fit record, NPZ containing the parameters,
full mesh/joints, reprojections, triangulation support, and effective weights,
and a 2x4 crop overlay (green GT landmark circles; red fitted crosses).
`run.json` records configuration, input/model hashes, crop scale and diagnostic
mode; `summary.json` collects results. The output translation is in metres,
orientation/hand-pose are MANO axis-angle inputs (pose offsets from its mean),
and betas are the standard shape coefficients.

GT mesh vertices are transformed back from the first camera only after fitting
for evaluation. Report mean world-space vertex error and vertex error after
aligning a mesh-regressed wrist, along with reprojection error. This wrist-aligned
metric is explicitly not the official ARCTIC joint metric or a Procrustes metric.
Initialization failure is recorded rather than replaced with a GT-based fallback.

Tests cover crop/flip inverses, uncertainty-unit conversion, floors and invalid
observations, robust loss gradients, triangulation with an outlier, degenerate
camera geometry, and reflection-free rigid initialization. Clean and noisy MANO
recovery runs exercise the full optimization separately.

## Initial validation results

Validated on `s01/notebook_use_01`, source frames 80 and 235, both hands:

| Observations / configuration | Fits | Mean world-space vertex error per fit |
| --- | ---: | --- |
| Clean GT projections, baseline | 4 | 0.71–1.82 mm |
| GT + 2 crop-pixel Gaussian noise, frame 80 | 2 | 1.39–1.70 mm |
| ViTPose run final predictions, baseline | 4 | 2.43–5.44 mm |

Clean baseline reprojection error was 0.44–0.87 original-image pixels. These are
small-subset diagnostics, not held-out results. All baseline shape-refinement
stages reached their iteration cap; `ok` means a finite front-facing solution,
not proven convergence or correct anatomy. The fitter records cap termination.

A separate diagnostic on frame 235 left, with no shape prior and 100 shape-stage
outer steps, reached 0.076 px reprojection error and 1.00 mm full-mesh error. This
shows the remaining baseline error is affected by budget/regularization, while
matching 64 landmarks closely does not by itself establish exact full-mesh
recovery. Keep the agreed baseline budgets for comparison; consider longer
refinement and a pose prior as explicit experiments.

Artifacts are under `runs/fitting_gt_baseline`, `runs/fitting_gt_noise2`,
`runs/fitting_vitpose_baseline`, and `runs/fitting_recovery_diagnostic`.
Nineteen repository tests passed after implementation, including the four new
fitting geometry/weighting tests.

## Extended ViTPose run (step 6,000)

Fitted all 16 synchronized source frames, both hands (32 independent fits), using
the unchanged baseline configuration and final predictions from the lower-LR
continuation. All fits returned finite front-facing solutions; all 32 reached an
iteration cap. Mean world-space vertex error was **1.819 mm**, with per-fit values
of 1.145–2.911 mm. Mean reprojection residual was **1.205 original-image pixels**.
On the same four frame/hand pairs previously tested, mean mesh error fell from
4.073 mm to 1.613 mm. These are training-subset results, not generalization scores.

Inputs are snapshotted at `runs/notebook_vitpose_step6000_inputs` from the completed
shared-memory training run; the snapshot contains predictions and metadata, not
large model checkpoints. Outputs and aggregate metrics are in
`runs/fitting_vitpose_step6000`. Reproduce with:

```sh
python tools/fit_multiview.py \
  --predictions runs/notebook_vitpose_step6000_inputs/predictions.npz \
  --output runs/fitting_vitpose_step6000_new
```

The existing ARCTIC viewer on port 8766 now defaults to these training frames,
with independent GT/network/fitted-landmark and GT/fitted-MANO toggles. Its
original target sample remains available in the dataset selector. Chromium checks
passed for all toggles, both hands, mirroring, full-image mode, first/last frames,
and dataset switching, without JavaScript or HTTP errors.
