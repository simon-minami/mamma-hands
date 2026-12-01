# Multiview hand reconstruction

Hand-specific transformer landmark prediction followed by calibrated multiview MANO fitting.
The final model fine-tunes a ViTPose-B backbone and uses 64 learned queries, six decoder layers,
a coordinate/uncertainty MLP and a linear visibility head. Each view is processed independently;
multiview coupling occurs during fitting.

## Setup

Python 3.10+, PyTorch with CUDA/BF16 support for training, and a C++ compiler (`g++`) for visibility.
Install PyTorch appropriate for your CUDA environment, then:

```bash
python -m pip install -e '.[fitting,data,test]'
git clone https://github.com/cuevhv/mamma.git third_party/mamma
git -C third_party/mamma checkout 588492f18876e2ed6888b2d26929047cb6b575e7
python tools/download_vitpose.py --output checkpoints/vitpose-b-multi-coco.pth
export VITPOSE_CHECKPOINT="$PWD/checkpoints/vitpose-b-multi-coco.pth"
```

The upstream MAMMA checkout supplies the ViT and DETR modules; it is not bundled or installed
as a Python package. Its code/weights retain upstream licenses. The ViTPose download is hash-checked
against `configs/vitpose_b.json`. No training data or licensed body-model assets are included.
Obtain MANO, SMPL-X and ARCTIC through their respective official access/license procedures.
See [data setup](docs/data-setup.md) for paths and preparation.

## Trained checkpoint

[Download best.pt from Google Drive](https://drive.google.com/file/d/1X7d7rI0OuJL8wMbw9NK2AvvP0wQGwxm3/view?usp=sharing)

This is the selected **scaled-run epoch-13** checkpoint. It includes the fine-tuned ViT encoder,
transformer decoder, learned landmark queries, and coordinate/uncertainty and visibility heads
in one file. Separate pretrained ViTPose weights are only needed to start training, not to
evaluate this checkpoint. The pinned MAMMA source checkout above is still required.

Save the downloaded file as `checkpoints/best.pt`, then verify it on Linux:

```bash
sha256sum checkpoints/best.pt
```

Expected SHA256: `d85593439037d3814c767f3714852dd7cc6d03475f5f985c56f47060516a031f`.

To use the evaluation commands below with the downloaded checkpoint:

```bash
export RUN_OUTPUT="$PWD/checkpoints"
```

MANO files and camera calibration are additionally required for multiview mesh fitting.
Prepared ARCTIC data is required for the ARCTIC evaluation command; the external evaluation
commands below download their own small subsets.

## Train the final configuration

`configs/scaled_training.json` records the final hyperparameters. `--batch-size` is the **global**
batch across GPUs. The historical filename `train_pilot.py` also implements the scaled trainer.

```bash
export TRAIN_DATA=/path/to/prepared/scaled-dataset
export RUN_OUTPUT=/path/to/durable/experiment
export FAST_OUTPUT=/path/to/local/experiment
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 tools/train_pilot.py \
  --dataset "$TRAIN_DATA" --output "$RUN_OUTPUT" --local-output "$FAST_OUTPUT" \
  --unfreeze --epochs 40 --stop-after-epochs 10 --batch-size 128 --workers 2
```

The run uses BF16, AdamW, decoder/backbone LR 1e-4/1e-5, weight decay 1e-4,
coordinate NLL/visibility BCE weights 100:1, residual cap 25, and gradient clipping 1.
Keep at least 8 GiB available for local output staging; checkpoint publication runs in the background.
If local output staging is not needed, omit `--local-output`.

The reported continuation preserves optimizer/RNG state and the original 40-epoch schedule:
repeat the command with `--resume --stop-after-epochs 15 --resume-lr-scale 0.3446245420875924`.
The selected checkpoint was epoch 13. Selection was based on s05 validation; this is not an untouched test set.

## Evaluate

```bash
export MANO_ROOT=/path/to/mano  # contains MANO_LEFT.pkl and MANO_RIGHT.pkl
export ARCTIC_DATA_ROOT=/path/to/arctic_data/data
python tools/evaluate_pilot_fitting.py --dataset "$TRAIN_DATA" \
  --checkpoint "$RUN_OUTPUT/best.pt" --output runs/arctic-final \
  --config configs/fitting_pose_weak.json --mano "$MANO_ROOT" \
  --data-root "$ARCTIC_DATA_ROOT" --device cuda:0 --workers 12
```

For the small external subsets (not official benchmark evaluations):

```bash
mkdir -p outputs runs
python tools/download_dexycb_subset.py
python tools/download_oakink_subset.py
export EVAL_CHECKPOINT="$RUN_OUTPUT/best.pt"
EVAL_OUTPUT="$PWD/runs/dexycb-final" python tools/evaluate_dexycb.py
EVAL_OUTPUT="$PWD/runs/oakink-final" python tools/evaluate_oakink.py
```

Use a fresh evaluation output directory for each checkpoint/configuration. Downloaders store RGB/GT
under ignored `outputs/`; evaluation writes under ignored `runs/`. Network availability and upstream
access requirements may change. Exact retained external sample identities are in `metadata/results/`.

## Results and verification

| Evaluation | MPJPE (mm) | PVE (mm) |
|---|---:|---:|
| ARCTIC s05 | 4.95 | 5.07 |
| Seen objects | 4.92 | 5.04 |
| Held-out mixer | 5.22 | 5.37 |
| DexYCB subset | 13.96 | 13.88 |
| OakInk subset | 22.12 | 21.15 |

These are absolute calibrated-coordinate errors over successful fits, using 21 MANO-based joints
and 778 vertices. ARCTIC: 4,400 fits; DexYCB: 24; OakInk: 23 of 24 candidates. GT-derived 2× crops
are used. s05 also informed fitting development. Most ARCTIC fits reached a stage iteration cap.
The external samples are small convenience subsets, not evidence of matched benchmark performance.
Compact summaries and sample identities are in `metadata/results/`; no checkpoints are bundled.
Final checkpoint SHA256: `d85593439037d3814c767f3714852dd7cc6d03475f5f985c56f47060516a031f`.

```bash
python -m unittest discover -s tests -v
```

The repository keeps the final pipeline and its shared utilities. Historical pilots, comparison
runners, generated galleries, datasets, weights, logs and poster drafts are excluded.
