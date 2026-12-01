# Local training outputs and background NAS synchronization

The pilot previously wrote metrics, checkpoints, plots, and galleries directly to NAS at every epoch boundary. Processes repeatedly blocked in NFS wait states, including unrelated reads. Training images were already cached in RAM; training-only throughput remained stable. This identifies NAS I/O as the immediate cause of long epoch-boundary pauses, but does not establish the server-side root cause. Full-archive downloads also publish to the shared NAS and may contribute to contention. No global mount or server settings have been changed.

`tools/train_pilot.py` now accepts `--local-output`. `--output` retains the durable NAS destination. All active writes go to the local directory; a separate publisher process synchronizes snapshots. The publisher survives trainer exit and holds no GPU tensors. Evaluation frequency, optimizer settings, and checkpoint selection are unchanged. Normal validation, checkpoint serialization, and local disk-write overhead remain.

The local queue contains at most one in-flight snapshot and one pending snapshot. A newer pending snapshot supersedes an older pending one. Checkpoints use hard links to immutable, atomically replaced files; reports and mutable files are copied. The live local `last.pt` and `best.pt` are retained regardless of NAS availability. This preserves latest/best recovery, not an archive of every intermediate epoch checkpoint. Each remote file is SHA256-verified before atomic replacement. `sync_complete.json` is published only after all files in that snapshot have been verified. A failed upload retains the in-flight snapshot and retries. Slow NAS work never holds the local queue lock.

Training can stop and release its GPU while synchronization finishes. A local `status.json` means training is complete; a matching final NAS `sync_complete.json` confirms remote durability. A process crash does not remove current local checkpoints or queued snapshots. Restart an interrupted publisher with:

```bash
python mamma_hands/output_sync.py --local /path/to/local/run
```

## Storage location

The root/home filesystem has less than 2 GB free. `/data` is local NVMe with approximately 650 GB free, but `clay4d` lacks permission to create a user directory there. Do not use another person's directory. An administrator or sudo-capable user can create the dedicated directory:

```bash
sudo install -d -o clay4d -g clay4d -m 700 /data/clay4d
```

Use `/data/clay4d/mamma-hands/runs/` thereafter. The trainer checks for at least 8 GiB free at startup per run, and the two-run supervisor requires 16 GiB. A bounded queue prevents unbounded growth during NAS stalls; other workloads can still consume the shared filesystem. RAM-backed `/dev/shm` is usable for temporary tests, but is volatile and space-constrained; it is not the preferred persistent location.

## Resuming the completed pilot

Do not resume automatically: the existing experiment stopped for the ten-epoch convergence review. When continuation is authorized, preserve the original dataset and scheduling arguments and add a distinct local directory for each mode, for example:

```bash
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python tools/train_pilot.py \
  --dataset /mnt/nas/clay4d/arctic/experiments/mamma-hands-pilot-v2 \
  --output /mnt/nas/clay4d/arctic/experiments/mamma-hands-pilot-v2-comparison/unfrozen \
  --local-output /data/clay4d/mamma-hands/runs/pilot-v2-unfrozen \
  --epochs 100 --stop-after-epochs 20 --hours 23 --batch-size 64 \
  --unfreeze --resume
```

The example stops at epoch 20; choose the continuation boundary during review. When a local resume checkpoint is absent, the trainer first copies and verifies the existing NAS resume files. That initial NAS read can still pause startup. Subsequent epochs do not read or write NAS in the training loop. Dataset startup loading likewise remains a one-time NAS read unless the dataset is staged locally.

The supervised two-run launcher uses `MAMMA_LOCAL_RUN_ROOT`, defaulting to `/data/clay4d/mamma-hands/runs/pilot-v2-comparison`, and passes `--local-output` to both runs. It reports training completion separately from final NAS synchronization.

## Monitoring

- Local `.sync/worker_status.json`: syncing, retrying, synced, or complete.
- Local `.sync/ack.json`: latest verified remote snapshot.
- Local `.sync/worker.log`: retry messages and final completion.
- NAS `sync_complete.json`: snapshot generation, epoch, final flag, and hashes.
- Epoch logs include `evaluation_seconds` and an `OUTPUT` event with local output time, separating evaluation from saving.

Validation includes blocked-writer/nonblocking-enqueue tests, pending-snapshot replacement, immutable snapshot checks, interrupted-copy recovery, independent-worker completion, and resume behavior. A real GPU smoke run uses isolated paths, not the production checkpoints. Its training process exits independently of a delayed NAS upload.

Real-checkpoint validation: the isolated 64-crop/6-validation-crop GPU smoke completed two epochs and exited while NAS was still syncing epoch 1. It then resumed locally through epoch 3 without waiting for that upload; epoch-3 local output generation took 2.56 seconds and evaluation 0.58 seconds. The bounded queue retained only in-flight epoch 1 and pending epoch 3. These timings describe the RAM-backed smoke test, not a full-dataset evaluation or an NVMe benchmark. The successful durability check is recorded separately once the final remote snapshot completes.

The real publisher subsequently reached `complete` at epoch 3. Its final NAS generation and local acknowledgement match. Remote checkpoints are checked separately with safe `weights_only=True` loading, including epoch/step/history and optimizer/RNG presence. Production ten-epoch runs remain stopped for review.
