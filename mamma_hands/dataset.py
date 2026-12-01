"""Fixed ARCTIC crops for memorization experiments, with explicit handedness."""
import hashlib
import io
import tarfile
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .landmarks import MANO_FINGERTIP_FPS_128
from .transforms import normalize_images, pixels_to_normalized


class OverfitDataset(Dataset):
    def __init__(self, manifest, *, limit_samples=None):
        self.manifest_path = Path(manifest).resolve()
        raw = self.manifest_path.read_bytes()
        data = json.loads(raw)
        self.validate_selection(data)
        if data['vertex_ids'] != list(MANO_FINGERTIP_FPS_128[:64]):
            raise ValueError('Manifest landmark order does not match the 64-point baseline')
        if data.get('missing_images', 0):
            raise ValueError('Cannot train on a geometry-only manifest with missing images')

        if limit_samples is not None and limit_samples <= 0:
            raise ValueError('limit_samples must be positive')
        self.records = []
        digest = hashlib.sha256(raw)
        for frame in data['frames']:
            if sorted(v['camera'] for v in frame['views']) != list(range(1,9)):
                raise ValueError('Each frame must contain all eight exocentric cameras once')
            for view in frame['views']:
                for side in ('left', 'right'):
                    if limit_samples is not None and len(self.records) >= limit_samples:
                        continue
                    hand = view[side]
                    if not hand.get('image'):
                        raise ValueError('Missing crop image')
                    path = self.manifest_path.parent.parent / hand['image']
                    encoded = path.read_bytes()
                    digest.update(encoded)
                    image = Image.open(io.BytesIO(encoded)).convert('RGB')
                    if image.size != (256,256):
                        raise ValueError(f'Expected a 256x256 crop: {path}')
                    rgb = torch.from_numpy(np.asarray(image).copy()).permute(2,0,1)
                    xy = torch.tensor(hand['crop_xy'], dtype=torch.float32)
                    visibility = torch.tensor(hand['visible'], dtype=torch.float32).reshape(-1,1)
                    in_image = torch.tensor(hand['in_image'], dtype=torch.bool)
                    if xy.shape != (64,2) or visibility.shape != (64,1) or in_image.shape != (64,):
                        raise ValueError('Malformed landmark targets')
                    valid = in_image & torch.isfinite(xy).all(-1) & (xy>=0).all(-1) & (xy<256).all(-1)
                    if side == 'left':
                        rgb = rgb.flip(-1)
                        # Pixel-center convention: index 0 maps to index W-1.
                        xy[:,0] = 255 - xy[:,0]
                    valid &= (xy>=0).all(-1) & (xy<256).all(-1)
                    self.records.append(dict(rgb=rgb.contiguous(), coordinates=pixels_to_normalized(xy),
                                             visibility=visibility, coordinate_valid=valid,
                                             visibility_valid=valid.clone(), source_frame=frame['image_frame'],
                                             camera=view['camera'], side=side, crop_path=str(path)))
        if not self.records:
            raise ValueError('Empty overfit dataset')
        ids = [(r['source_frame'],r['camera'],r['side']) for r in self.records]
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate crop identities in manifest')
        digest.update(json.dumps(ids).encode())
        self.fingerprint = digest.hexdigest()
        self.source_frames = sorted({r['source_frame'] for r in self.records})
        self.vertex_ids = data['vertex_ids']

    def validate_selection(self, data):
        if data['sequence'] != 's01/notebook_use_01':
            raise ValueError('Expected training sequence s01/notebook_use_01')
        if not data['frames'] or any(not 80 <= f['image_frame'] <= 370 for f in data['frames']):
            raise ValueError('Use only approved source frames 80–370; regenerate with tools/prepare_overfit.py')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        return dict(image=normalize_images(row['rgb'][None].float()/255)[0],
                    coordinates=row['coordinates'], visibility=row['visibility'],
                    coordinate_valid=row['coordinate_valid'], visibility_valid=row['visibility_valid'],
                    index=index)


class EvaluationDataset(OverfitDataset):
    """Same crop transform as training, with an explicit evaluation selection."""
    def __init__(self, manifest, selection):
        self.selection = selection
        super().__init__(manifest)

    def validate_selection(self, data):
        if data['sequence'] != self.selection['sequence']:
            raise ValueError('Evaluation sequence differs from approved selection')
        if [f['image_frame'] for f in data['frames']] != self.selection['source_frames']:
            raise ValueError('Evaluation frames differ from approved selection')


class PilotDataset(Dataset):
    """Multi-sequence pilot with per-hand/camera selection and lazy crop loading.

    Optional encoded-image caching keeps NAS reads out of subsequent epochs
    without keeping thousands of decoded float images in memory.
    """
    def __init__(self, manifest, *, cache_images=False):
        self.manifest_path = Path(manifest).resolve()
        data = json.loads(self.manifest_path.read_bytes())
        if data.get('format') != 'mamma_hands_pilot_v1':
            raise ValueError('Expected pilot v1 manifest')
        if data['vertex_ids'] != list(MANO_FINGERTIP_FPS_128[:64]):
            raise ValueError('Unexpected landmark order')
        self.records = data['samples']
        self.vertex_ids = data['vertex_ids']
        self.split = data['split']
        self.fingerprint = hashlib.sha256(self.manifest_path.read_bytes()).hexdigest()
        with np.load(self.manifest_path.parent / data['targets']) as targets:
            self.xy = targets['crop_xy'].copy()
            self.visibility = targets['visible'].copy()
            self.in_image = targets['in_image'].copy()
        n = len(self.records)
        if n == 0 or self.xy.shape != (n, 64, 2) or self.visibility.shape != (n, 64) or self.in_image.shape != (n, 64):
            raise ValueError('Malformed or empty pilot targets')
        if not np.isfinite(self.xy).all():
            raise ValueError('Nonfinite target coordinates')
        identities = [(r['sequence'], r['source_frame'], r['camera'], r['side']) for r in self.records]
        if len(set(identities)) != n:
            raise ValueError('Duplicate pilot crop identity')
        subjects = {r['sequence'].split('/')[0] for r in self.records}
        if self.split == 'train':
            if not subjects <= {'s01', 's02', 's04', 's06', 's07', 's08', 's09', 's10'} or any(r['object'] == 'mixer' for r in self.records):
                raise ValueError('Training split leakage')
        elif self.split != 'validation' or subjects != {'s05'}:
            raise ValueError('Validation must use s05 exclusively')
        self.encoded = None
        self.archive_path = self.manifest_path.parent / 'crops.tar'
        self.sharded = any('crop_archive' in r for r in self.records)
        if self.sharded and not all('crop_archive' in r and 'image_offset' in r and 'image_bytes' in r for r in self.records):
            raise ValueError('Incomplete crop shard index')
        if cache_images and self.sharded:
            self.encoded = [None] * len(self.records)
            groups = {}
            for i, r in enumerate(self.records):
                groups.setdefault(r['crop_archive'], []).append((i, r))
            for name, rows in groups.items():
                with (self.manifest_path.parent / name).open('rb') as archive:
                    for i, row in sorted(rows, key=lambda item: item[1]['image_offset']):
                        archive.seek(row['image_offset'])
                        value = archive.read(row['image_bytes'])
                        if len(value) != row['image_bytes'] or hashlib.sha256(value).hexdigest() != row['sha256']:
                            raise ValueError('Crop shard member checksum mismatch')
                        self.encoded[i] = value
        elif cache_images and self.archive_path.exists():
            self.encoded = [None] * len(self.records)
            lookup = {}
            for i, r in enumerate(self.records):
                lookup.setdefault(r['image'], []).append(i)
            with tarfile.open(self.archive_path, 'r:') as archive:
                for member in archive:
                    name = member.name.removeprefix('./')
                    if name in lookup:
                        encoded = archive.extractfile(member).read()
                        for i in lookup[name]:
                            self.encoded[i] = encoded
            if any(value is None for value in self.encoded):
                raise ValueError('Crop archive is missing manifest images')
        elif cache_images:
            paths = [self.manifest_path.parent / r['image'] for r in self.records]
            with ThreadPoolExecutor(max_workers=8) as pool:
                self.encoded = list(pool.map(Path.read_bytes, paths))

    def __len__(self):
        return len(self.records)

    def __del__(self):
        archive = getattr(self, '_archive', None)
        if archive is not None:
            archive.close()
        for handle in getattr(self, '_shard_handles', {}).values():
            handle.close()

    def __getitem__(self, index):
        row = self.records[index]
        if self.encoded is not None:
            source = io.BytesIO(self.encoded[index])
        elif self.sharded:
            import os
            from collections import OrderedDict
            if getattr(self, '_shard_pid', None) != os.getpid():
                for handle in getattr(self, '_shard_handles', {}).values():
                    handle.close()
                self._shard_handles = OrderedDict()
                self._shard_pid = os.getpid()
            name = row['crop_archive']
            if name not in self._shard_handles:
                if len(self._shard_handles) >= 8:
                    self._shard_handles.popitem(last=False)[1].close()
                self._shard_handles[name] = (self.manifest_path.parent / name).open('rb')
            self._shard_handles.move_to_end(name)
            handle = self._shard_handles[name]
            handle.seek(row['image_offset'])
            encoded = handle.read(row['image_bytes'])
            if len(encoded) != row['image_bytes']:
                raise ValueError('Truncated crop shard member')
            source = io.BytesIO(encoded)
        elif self.archive_path.exists():
            # Per-process handle: DataLoader workers must not share a seek position.
            import os
            if getattr(self, '_archive_pid', None) != os.getpid():
                self._archive = tarfile.open(self.archive_path, 'r:')
                self._archive_pid = os.getpid()
            source = io.BytesIO(self._archive.extractfile(row['image']).read())
        else:
            source = self.manifest_path.parent / row['image']
        with Image.open(source) as image:
            image = image.convert('RGB')
            if image.size != (256, 256):
                raise ValueError('Pilot crop must be 256x256')
            rgb = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)
        xy = torch.from_numpy(self.xy[index].copy())
        if row['side'] == 'left':
            rgb = rgb.flip(-1)
            xy[:, 0] = 255 - xy[:, 0]
        valid = torch.from_numpy(self.in_image[index].copy()).bool() & (xy >= 0).all(-1) & (xy < 256).all(-1)
        return dict(image=normalize_images(rgb[None].float()/255)[0],
                    coordinates=pixels_to_normalized(xy),
                    visibility=torch.from_numpy(self.visibility[index].copy()).float().reshape(64, 1),
                    coordinate_valid=valid, visibility_valid=valid.clone(), index=index)
