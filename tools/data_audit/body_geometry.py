"""ARCTIC subject-specific body occluder, without duplicate SMPL-X hands.

Coordinates are world-space metres, as in the official ARCTIC preprocessing.
The caller must validate the chosen SMPL-X model assets against image overlays.
"""
import json
from pathlib import Path

import numpy as np


def non_hand_faces(faces, mapping):
    """Remove any triangle touching either mapped MANO hand (including seam).

This conservative boundary avoids a second hand surface covering MANO targets.
It leaves an open wrist boundary, which requires visual validation.
"""
    ids = np.concatenate([np.asarray(mapping[k], dtype=int)
                          for k in ('left_hand', 'right_hand')])
    if ids.shape != (1556,) or len(np.unique(ids)) != 1556:
        raise ValueError('Expected two disjoint 778-vertex hand mappings')
    return np.asarray(faces)[~np.isin(faces, ids).any(axis=1)]


def decode_body(data_root, subject, sequence, frames, model_root, mapping_path):
    """Decode selected GT rows using ARCTIC's subject template and flat mean."""
    import smplx
    import torch

    root = Path(data_root)
    frames = np.asarray(frames, dtype=int)
    if frames.ndim != 1 or len(frames) == 0:
        raise ValueError('Expected nonempty GT row indices')
    meta = json.loads((root / 'meta/misc.json').read_text())[subject]
    raw = np.load(root / f'raw_seqs/{subject}/{sequence}.smplx.npy',
                  allow_pickle=True).item()
    if np.any(frames < 0) or np.any(frames >= len(raw['transl'])):
        raise ValueError('GT row outside SMPL-X annotation range')
    template = np.asarray([
        [float(x) for x in line.split()[1:4]]
        for line in (root / f'meta/subject_vtemplates/{subject}.obj').read_text().splitlines()
        if line.startswith('v ')
    ], dtype=np.float32)
    if template.shape != (10475, 3):
        raise ValueError(f'Unexpected subject template shape: {template.shape}')
    model = smplx.create(str(model_root), model_type='smplx', ext='npz',
                         gender=meta['gender'], num_pca_comps=45,
                         v_template=torch.as_tensor(template),
                         flat_hand_mean=True, use_pca=False, batch_size=len(frames))
    fields = ('transl', 'global_orient', 'body_pose', 'jaw_pose',
              'leye_pose', 'reye_pose', 'left_hand_pose', 'right_hand_pose')
    values = {k: torch.as_tensor(raw[k][frames], dtype=torch.float32) for k in fields}
    with torch.no_grad():
        vertices = model(**values).vertices.numpy()
    if not np.isfinite(vertices).all():
        raise ValueError('Nonfinite body vertices')
    mapping = json.loads(Path(mapping_path).read_text())
    return vertices, non_hand_faces(model.faces, mapping)
