# Scaled ARCTIC preparation

Status (2026-11-24): downloads and box annotations are complete. The active selection is 240 train and 22 validation sequences after the capsule-machine exclusion. The combined export is `outputs/scaled-data/final-box-annotations/` (262 selected annotations and manifest); sources/review evidence for the original 263 sequences are retained. All 516,515 training crops and 33,878 validation crops are materialized and pass full target validation. CPU loader benchmarking also passed; the dataset is ready and no training was launched.

## Selection

`configs/scaled_data_proposal.json` defines 262 selected sequences. `outputs/scaled-data/inventory.json` retains all 263 reviewed candidates with an exclusion flag:

- Train: 240 sequences, subjects s01/s02/s04/s06/s07/s08/s09/s10, all ten non-mixer object categories; grab/use and repetitions where available.
- Validation: 22 s05 sequences, two per object across all eleven categories. Preserve the old twelve sequence choices and original pilot validation identities as a separately reportable subset.
- Hidden-test s03 excluded. Mixer absent from training.
- Initial sampling targets: 140 train timesteps/sequence and 100 validation timesteps/sequence; eight exo views and both hands. These give 537,600 / 35,200 candidate crops before eligibility checks. Retained training count will be approximately 500k; finalize after review and partial-hand eligibility counts.
- 2× full GT mesh-derived crops, 256×256, 64 fingertip-seeded landmarks. Retain partial hands with in-image supervision; exclude no-supervision crops. Existing pilot data remains unchanged.

## Storage and downloads

Preflight measured 206 missing archives totaling 420,960,251,059 additional bytes; 52 valid ZIPs and five complete extracted exocentric sequences already available. NAS free space was 2,202,260,865,024 bytes. Preserve a 300 GiB NAS reserve. Archives are reused without bulk extraction.

Direct NAS writes interrupted network transfers. Downloads now use sixteen bounded RAM staging slots under `/run/user/1023/mamma-scaled-download-staging`, publishing each CRC-checked archive to `/mnt/nas/clay4d/arctic/downloads/images` and deleting staging only afterward. This separate user-owned tmpfs has about 51 GiB capacity and avoids the nearly full shared `/dev/shm`. It remains volatile staging, not persistent storage. HTTP transfers use resumable 256 MiB ranges. The verified-archive hook prepares dense review patches directly from RAM before publication, avoiding a second full NAS archive read. Local ready receipts feed the annotation supervisor; they do not mark downloads or annotations complete. Largest archive is about 3.14 GB; preserve 8 GiB scratch free and 300 GiB NAS free. Do not start a second worker against the same queue/status paths.

Resume only after confirming the existing process has exited:

```bash
source ~/.credentials
export AUDIT_ROOT="$PWD/outputs/scaled-data/zip-index"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/home/clay4d/miniconda3/envs/mamma/bin/python -u tools/data_audit/download_sequences.py \
  --inventory outputs/scaled-data/download-queue.json \
  --status-name scaled-download-status --workers 16 --reserve-gib 300 \
  --scratch-reserve-gib 8 --scratch-dir /run/user/1023/mamma-scaled-download-staging \
  --local-status outputs/scaled-data/download-staging/status \
  --source-audit outputs/scaled-data/storage-preflight.json \
  --verified-archive-hook tools/scaled_data/prepare_verified_archive.py
```

Logs: `outputs/scaled-data/download.log`; per-sequence local status: `download-staging/status`; completed status also published to NAS `scaled-download-status`.

## Box annotation and visibility

52 existing pilot sequence annotations are user-approved. The additional **211 sequences** now have completed reference and temporal reviews. Do not transfer an existing box placement to a new sequence as approved geometry.

- `tools/scaled_data/prepare_review.py`: eight-view reference, opening frames in all eight cameras, and 17 sparse temporal samples in cameras 1/7. These are review inputs, not evidence of no motion between samples.
- `annotation_sheets.py`: crops reference images into the earlier corner-marking format. Subject fallback outlines only choose a display crop; they do not provide geometry.
- `configs/scaled_box_corner_annotations.json`: manually selected new support-box corners.
- `tools/box_cuboids/fit.py --data-root outputs/scaled-data/box-cuboids --annotations configs/scaled_box_corner_annotations.json --output outputs/scaled-data/box-cuboids/fit`: triangulation plus robust calibrated orthogonal cuboid fitting, unchanged fitting method.
- `change_reference.py SEQUENCE FRAME`: fetch a visually chosen frame when the default reference hides box corners.
- `prepare_motion.py`: 5-source-frame stride, all eight views, calibrated box patches for currently fitted sequences.
- Existing `tools/box_timeline/track.py` accepts `BOX_CUBOID_FIT_ROOT` and `BOX_TIMELINE_ROOT` for new-sequence motion proposals. Tracking results require visual checks and additional manual anchors where needed, exactly as in the pilot.

`render_ready.py` builds local clips independently of NAS patch archiving, using per-sequence locks shared with the supervisor.

All 211 new reference placements are complete: 26 manual fits and 185 visually checked multiview feature transfers. `reference-completion-audit.json` records counts; this does **not** imply temporal approval. `motion_supervisor.py` prepares dense clips as full sources arrive and archives their patches to NAS after checksum verification.

Temporal visual reviews are recorded explicitly in `configs/scaled_box_temporal_review.json`, including scope, evidence and final annotation hash. Review samples cover four cameras, uniform checkpoints and displacement extrema; difficult sequences additionally include keyframes and uncertainty/movement boundaries. Every source frame is not inspected. Additional corner anchors are in `configs/scaled_box_timeline_manual.json`; explicitly reviewed static intervals are in `configs/scaled_box_static_intervals.json`. Automatic tracking alone never approves a sequence.

Viewers: `http://localhost:8772/scaled-review.html` for references and `http://localhost:8772/scaled-timeline.html` for eight-view playback, interval overlays and timeline flags. All 211 new sequences are available for playback. Local `preparation-status.json` is refreshed alongside the viewer index.

Correction provenance: `configs/scaled_box_track_rejections.json` records original-reference false matches that were invalidated before alternate-anchor recovery. For a forced rebuild of s01/box_use_02, apply manual anchors, invalidate original-reference frames 611/616/621, then recover from anchors 611, 461 and 516 in that order. The subsequent user-reported fast-motion correction adds manual placements at 501, 506, 516 and 536. Do not invalidate the already recovered tracks. Rebuild annotations and repeat visual review afterward.

All 211 new sequences pass the full-frame opening exposure check in all eight cameras (`configs/scaled_dark_frame_exclusions.json`); conservative minimum source frames are 11 or 12 depending on subject offset. `audit_sparse_exposure.py` generates that evidence.

Opening exposure: `audit_opening_exposure.py` checks the first eight stride-five samples in all cameras against their normal exposure level. This validates the conservative opening exclusion, not an exact dark-frame boundary.

Boundary correction: s06/notebook_use_01 images end at source674, although GT extends to681. Its inventory `image_last_frame` limits review and must also limit final sampling.

Final source audit: all 263 sequences pass expected frame-name coverage in all eight exocentric cameras (`outputs/scaled-data/source-coverage-audit.json`). Newly downloaded archives also passed CRC checks before publication. This does not re-decode every source JPEG. NAS snapshots are under `/mnt/nas/clay4d/arctic/experiments/mamma-hands-scaled-box-review/snapshots/`; `outputs/scaled-data/latest-review-backup.json` records the latest completed checksum-verified copy.

## Validation scope

Downloads, temporal box review and opening-exposure verification are complete. All 211 new review clips pass full video decoding and opening-exposure checks. The two extra-occluder cases are resolved: exclude s01/capsulemachine_use_01; withdraw the erroneous warning for s01/espressomachine_grab_01. The completed selection preserves all 8,819 original pilot validation identities, retains 14,885 partially clipped hand crops across both splits, and masks 426,494 out-of-image landmark targets. Every crop was decoded and hashed; all target projections and masks were checked. Maximum projection round-trip discrepancy is 0.00000763 crop pixels (a numerical consistency check, not a measure of GT accuracy). Separate NumPy ray tests matched 1,536 landmark visibility labels, including independently triangulated custom boxes. Six representative normal-crop overlays were visually inspected. See `dataset-build/final-report.json` and the durable `validation_report.json`.

## Selection revision (2026-11-24)

Exclude `s01/capsulemachine_use_01` at user request because of the separate manipulated cup. Active selection is now 240 train / 22 validation sequences (537,600 / 35,200 candidate crops). Retain downloaded sources and review artifacts for all 263 reviewed sequences. The final geometry manifest defines the 262 selected sequences. The earlier extra-cup warning for `s01/espressomachine_grab_01` was withdrawn after targeted inspection of camera 8 at frames 321, 326 and 663: the protrusion appears part of the manipulated prop, with no separate cup visible.

## Materialization pipeline

The 262-sequence dataset is stored at `/mnt/nas/clay4d/arctic/experiments/mamma-hands-scaled-v1`. Four CPU workers stage one source archive each in `/run/user/1023/mamma-scaled-build`, generate padded native-image crops and visibility targets, decode/hash all crops, then publish per-sequence TAR shards and labels. Scratch is deleted only after NAS readback checksums pass. No GPU training is launched. The sequence manifest and `context.json` pin geometry, calibration, sampling, exposure policy and exclusions.

`prepare_dataset.py` retains at least one in-image landmark, positive camera depth and a minimum 32-pixel expanded crop. It preserves pilot validation timesteps before filling the 100-timestep selection by temporal spacing. `finish_dataset.py` waits for receipts, independently checks visibility, validates all target projections and split identities, publishes global manifests and benchmarks cached JPEG loading. `PilotDataset` supports indexed TAR shards and masks out-of-image coordinates and visibility, including after left-hand mirroring.

Local progress: `outputs/scaled-data/dataset-build/status.json` and `finish-status.json`; logs: `dataset-build.log` and per-sequence `dataset-build/logs/`. Final checks and crop gallery are under `dataset-build/`; viewer: `http://localhost:8772/scaled-dataset.html`.

Resume only after checking that existing workers are no longer active:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 /home/clay4d/miniconda3/envs/mamma/bin/python -u tools/scaled_data/prepare_dataset.py --output /mnt/nas/clay4d/arctic/experiments/mamma-hands-scaled-v1 --scratch /run/user/1023/mamma-scaled-build --workers 4
```

Final manifests: `train_manifest.json`, `validation_manifest.json`, and the separately reportable `pilot_validation_manifest.json`. Crop TARs total 10.30 GiB; indexed access avoids scanning TAR headers for every sample. Use `PilotDataset(manifest, cache_images=True)` for training so epoch reads come from cached JPEGs.

Observed CPU loader benchmark (4 workers, 8,192 sampled crops per split): train 940.6 crops/s; validation 1,251.3 crops/s. Loading JPEGs into RAM took 28.56 s / 1.56 s in this run (not a cold-NAS guarantee). Encoded caches total about 9.38 GiB. Cached and indexed direct reads matched for 40 samples per split, including clipped hands. This measures CPU decoding/transforms/collation, not model training throughput. Nine targeted dataset/body/geometry unit tests passed.
