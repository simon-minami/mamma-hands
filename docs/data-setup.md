# Data and geometry setup

The scaled selection has 516,515 training crops across 240 sequences (subjects s01, s02, s04,
s06, s07, s08, s09, s10) and 33,878 validation crops across 22 s05 sequences. Hidden-test s03
is excluded; mixer appears only in validation. `configs/scaled_data_proposal.json` defines the split.

## Required external assets

Set paths before running preparation; these variables override the original workstation defaults:

```bash
export ARCTIC_DATA_ROOT=/path/to/arctic_data/data
export ARCTIC_IMAGE_ARCHIVES=/path/to/arctic/downloads/images
export MANO_ROOT=/path/to/mano
export SMPLX_ROOT=/path/to/smplx_locked_head
export MANO_SMPLX_MAPPING=/path/to/mano_smplx_vertex_ids.json
export AUDIT_ROOT="$PWD/outputs/archive-index"
```

ARCTIC_DATA_ROOT must contain `raw_seqs`, `meta/misc.json`, subject templates and object templates.
Image ZIPs are organized as `$ARCTIC_IMAGE_ARCHIVES/<subject>/<sequence>.zip`, with native JPEGs
for cameras 1–8. Obtain images and annotations via https://arctic.is.tue.mpg.de/.
The included `tools/data_audit/download_sequences.py` supports authenticated archive downloads;
inspect `--help` and provide ARCTIC_USERNAME / ARCTIC_PASSWORD through environment variables.
Do not put credentials in repository files.

Obtain MANO from https://mano.is.tue.mpg.de/ and SMPL-X from https://smpl-x.is.tue.mpg.de/.
Use the ARCTIC-compatible locked-head SMPL-X assets used by MAMMA. SMPL-X body vertices are
posed with ARCTIC subject templates and the flat-hand mean. The JSON hand mapping must contain
`left_hand` and `right_hand`, each with 778 indices into SMPL-X; it removes duplicated hand
surfaces from body occlusion. This model-specific mapping and licensed geometry are external
assets, not generated automatically by this repository. Check projected body geometry if changing
model asset versions.

## Versioned annotations

`metadata/scaled/final-box-annotations/` preserves the reviewed, frame-dependent background-box
geometry for all selected sequences. `inventory.json` and `calibration.json` preserve selection
inputs. `preserved_validation.json` records the earlier validation identities retained in the final
split; no old pilot run is required. Supporting manual corner/temporal annotations and opening-frame
exclusions are in `configs/`. Annotation coordinates alone contain no source RGB or body meshes.

## Build and validate

```bash
python tools/scaled_data/prepare_dataset.py --output /path/to/prepared/scaled-dataset \
  --scratch /path/to/fast/build-scratch --workers 4
python tools/scaled_data/check_visibility.py --dataset /path/to/prepared/scaled-dataset
python tools/scaled_data/finalize_dataset.py --dataset /path/to/prepared/scaled-dataset \
  --scratch /path/to/fast/finalize-scratch
```

Preparation resumes from sequence receipts. Start a new destination after changing annotations or
selection. Use fast scratch with room for several complete source ZIPs and sequence crops. Output
contains JPEG TAR shards, targets, indexed manifests, context and a validation report; training
requires a passing report. Generated status and diagnostic images remain in ignored `outputs/`.
The archive downloader is optional when all source ZIPs are already present.

Targets are 64 fixed fingertip-seeded MANO surface vertices. Visibility includes both hands,
SMPL-X body, articulated manipulated objects and reviewed background boxes. Opening dark frames
and unsupported box intervals are excluded. Partially clipped hands remain; offscreen landmarks
are masked from coordinate and visibility losses. Occluded in-image landmarks retain coordinate
supervision. Crops use 2× mesh bounds, 256×256 RGB and right-hand canonicalization in the loader.

Some reusable helpers retain historical `pilot` or `viewer` filenames; they are dependencies of
this build, not separate experiments. The original detailed preparation record is in
`scaled-data-preparation.md`; its workstation paths and monitoring commands describe the historical
run. Use the commands above for portable rebuilding.
