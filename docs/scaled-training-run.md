# Scaled unfrozen run: initial ten-epoch review

Launched 2026-11-25 12:54 UTC, PID 920862, GPUs 0/1. Fully unfrozen pretrained ViTPose-B with fresh decoder (seed 0), effective batch 128 (64 per GPU), BF16. Prepared dataset: 516,515 training crops, 33,878 s05 validation crops. Offscreen landmarks are excluded from both losses and evaluation; in-image occluded landmarks supervise coordinates and visibility=false.

Decoder LR 1e-4, encoder LR 1e-5, AdamW decay 1e-4, gradient clipping 1, coordinate/visibility weights 100:1, residual cap 25, existing augmentation. Warmup 500 steps, cosine schedule over 40 epochs to 10% LR. Stop for review after 10 epochs; 23-hour safety budget. A review stop does not shorten the LR schedule. Best checkpoint uses s05 seen-object 2D error; held-out mixer is reported separately.

Active output directory: `/run/user/1023/mamma-scaled-unfrozen-b128`. This is volatile RAM-backed storage, chosen because the root filesystem had less than 1 GB free at launch. Background sync publishes SHA256-verified snapshots to `/mnt/nas/clay4d/arctic/experiments/mamma-hands-scaled-v1-unfrozen-b128`. NAS acknowledgement establishes durability. Local disk space subsequently increased after relocating HAMBA/Haptic weights; active output location is unchanged to avoid disrupting the run.

Launch command and PID: `outputs/scaled-data/training/launch.json`. Training log: `outputs/scaled-data/training/train.log`. Read-only persistent monitoring: `outputs/scaled-data/training/monitor.json`. Monitor checks trainer liveness, errors, checkpoint staging free space and epoch/NAS progress. No automatic optimization changes. First-three-epoch review completed successfully; epoch 4 observed training, and epoch 3 was verified on NAS.

## First three epochs monitored

| Epoch | Fixed train probe error (crop px) | Full s05 error (crop px) | Mixer error (crop px) | Visibility balanced accuracy |
|---|---:|---:|---:|---:|
| 1 | 5.176 | 6.634 | 6.902 | 85.43% |
| 2 | 4.201 | 5.896 | 6.119 | 87.30% |
| 3 | 3.853 | 5.753 | 5.934 | 88.12% |

Training took 1887.1 / 1881.2 / 1884.0 seconds; evaluation 75.6 / 74.4 / 74.7 seconds; local output writing 3.94 / 2.97 / 2.90 seconds. Total recurring epoch time approximately 32.7 minutes. GPU memory stayed around 13.6 GiB each, GPU utilization ~96–100% during sampled training checks; staging retained ~47.5 GiB free. No nonfinite loss/gradient, OOM, distributed error or observed training stall. Clipping remained active as configured; validation capped residual fraction was 0.052%, 0.084%, 0.177%. Continue monitoring this alongside errors and uncertainty, not clipping frequency alone.

The NAS publisher still experienced latency: epoch 2 took roughly six minutes to acknowledge, but epoch 3 proceeded during the upload. All three epoch snapshots were eventually SHA256-verified and acknowledged; epoch 4 started normally. Thus NAS latency persists, but did not delay the observed epoch transitions. Epoch-1 and epoch-3 checkpoints safely loaded with optimizer and both rank RNG states; epoch-3 model tensors checked finite. Epoch-1 and epoch-3 galleries showed no obvious systematic coordinate/mirroring failure; this is a small visual sanity check, not an exhaustive prediction audit.

Details: `outputs/scaled-data/training/first-three-epochs.json`; curves: `outputs/scaled-data/training/first-three-curves.png`. Training remains active with the authorized epoch-10 review stop. The read-only persistent monitor continues through the run; the bounded interactive three-epoch watcher has exited successfully.

## Epoch-10 review and five-epoch continuation

Initial run completed all 10 epochs without monitor alerts; final NAS generation acknowledged. Epoch 10 selected as best by seen-object validation error 5.1531 px; full validation 5.1661 px, mixer 5.2961 px, fixed train probe 2.4493 px, visibility balanced accuracy 89.87%. Epoch 8 mixer error was slightly lower (5.2690 px).

User authorized five more epochs with reduced learning rates. Resumed from epoch-10 `last.pt`, preserving optimizer moments, sample RNG, and rank RNG. Stop after epoch 15. The original 40-epoch cosine schedule is multiplied by 0.3446245420875924, giving decoder/backbone 3e-5/3e-6 at the first resumed step and gradual decay thereafter. Batch size, augmentation, losses, weight decay, and clipping are unchanged. `--resume-lr-scale` is explicit and persisted in checkpoint metadata; subsequent resumes inherit it unless overridden. Original hyperparameter compatibility checks remain enforced.

Continuation launch/log/monitor: `outputs/scaled-data/training/continuation-launch.json`, `continuation.log`, `continuation-monitor.json`. Local staging and background NAS publisher are unchanged. Epoch 11 step 40400 verified decoder LR 2.99917e-5 with finite loss and gradients.

## Fixed epoch-10 fitting evaluation

Pinned `runs/scaled-epoch10-fitting/best.pt`, SHA256 `67ed4d52907ec200b75540e2562ce06f0b76b051508994665322bd995ac03f6b`. This checkpoint is independent of subsequent training updates. Runner: `tools/evaluate_scaled_epoch10.py`; progress: `runs/scaled-epoch10-fitting/evaluation.log` and per-dataset `summary.json`.

Full current s05 validation: 33,878 selected camera crops grouped into 4,400 hand/frame fits. Exact previously selected DexYCB (24 groups/169 crops) and OakInk (24 groups/91 crops) subsets reused, without regenerating selection/crops. All use existing `configs/fitting_pose_weak.json`, predicted visibility/uncertainty, triangulated initialization, and the same optimization budget; no fitting retuning. CPU FP32 small-subset inference, GPU BF16 s05 inference as in preceding evaluations. CPU fitting: 24 workers for small subsets, 12 for full s05, alongside training on GPUs 0/1; GPU 2 reserved for s05 inference only.

Report full-set results and paired successful fits shared with the previous epoch-19 pilot evaluation; expanded s05 averages are not directly comparable to the smaller pilot set. Metrics: absolute and wrist-translation-aligned 21-joint/778-vertex errors in mm, successful-fit coverage and iteration caps. Evaluation artifacts and pinned checkpoint publish to `/mnt/nas/clay4d/experiments/mamma-hands-scaled-epoch10-fitting` after completion.

## Continuation completed; epoch-13 fitting evaluation

Five additional epochs completed without monitor alerts and final epoch-15 outputs synced to NAS. Best checkpoint is epoch 13: full s05 5.0496 crop px, seen-object 5.0351, mixer 5.1937. Epoch 15 full s05 5.0616 px. Training stopped at the authorized review point.

User authorized fitting evaluation of the new best checkpoint. Pinned epoch 13 at `runs/scaled-epoch13-fitting/best.pt` (SHA256 `d85593439037d3814c767f3714852dd7cc6d03475f5f985c56f47060516a031f`). Runner `tools/evaluate_scaled_epoch13.py` reuses the epoch-10 subsets, configuration, precision, and optimization budget, evaluating full s05 plus DexYCB/OakInk. Comparisons now use scaled epoch 10 and explicitly assert identical hand/frame identities and selected cameras. Logs and progress are under `runs/scaled-epoch13-fitting`; final publication destination `/mnt/nas/clay4d/experiments/mamma-hands-scaled-epoch13-fitting`.
