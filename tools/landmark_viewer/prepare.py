"""Export local MANO geometry and reproducible landmark selections for the viewer."""
import argparse
import ast
import hashlib
import json
import pickle
import re
from pathlib import Path

import joblib
import numpy as np


class LegacyChumpy:
    def __setstate__(self, state):
        self.__dict__.update(state)


class ModelUnpickler(pickle.Unpickler):
    # MANO contains unused legacy Chumpy fields; only ndarray geometry is read.
    def find_class(self, module, name):
        if module.startswith('chumpy'):
            return LegacyChumpy
        return super().find_class(module, name)


def sample_fps(vertices, seeds, count=64):
    selected = list(seeds)
    assert len(set(selected)) == len(selected) <= count <= len(vertices)
    distances = ((vertices[:, None] - vertices[selected][None, :]) ** 2).sum(axis=2).min(axis=1)
    while len(selected) < count:
        distances[selected] = -1
        next_id = int(distances.argmax())
        selected.append(next_id)
        distances = np.minimum(distances, ((vertices - vertices[next_id]) ** 2).sum(axis=1))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mano', type=Path, default=Path('/home/clay4d/models/hand-baselines/hamer/_DATA/data/mano/MANO_RIGHT.pkl'))
    parser.add_argument('--mapping', type=Path, default=Path(__import__('os').environ.get('MANO_SMPLX_MAPPING', '/home/clay4d/clay4d/scripts/arctic/resources/mano_smplx_vertex_ids.json')))
    parser.add_argument('--mamma', type=Path, default=Path(__file__).resolve().parents[2] / 'third_party/mamma')
    args = parser.parse_args()
    config = args.mamma / 'landmarks/configs/train/models_2d/config_mammanet_mask_512.yaml'
    selector_path = args.mamma / 'data/body_models/downsampled_verts/verts_512.pkl'
    smplx_path = args.mamma / 'data/body_models/smplx_locked_head/smplx/SMPLX_NEUTRAL.npz'
    with args.mano.open('rb') as f:
        model = ModelUnpickler(f, encoding='latin1').load()
    vertices = np.asarray(model['v_template'], dtype=float)
    faces = np.asarray(model['f'], dtype=int)
    assert vertices.shape == (778, 3) and faces.shape == (1538, 3)
    mapping = json.loads(args.mapping.read_text())
    mano_to_smplx = np.asarray(mapping['right_hand'], dtype=int)
    inverse = {int(v): i for i, v in enumerate(mano_to_smplx)}
    selector = joblib.load(selector_path).numpy()
    assert selector.shape == (512, 10475)
    assert np.all((selector != 0).sum(axis=1) == 1) and np.allclose(selector.sum(axis=1), 1)
    landmark_rows = ast.literal_eval(re.search(r'^r_hand_idx: (\[[^]]*\])', config.read_text(), re.M)[1])
    assert len(landmark_rows) == 63
    smplx = np.load(smplx_path)['v_template']
    landmarks = []
    for row in landmark_rows:
        vertex = int(selector[row].argmax())
        exact = vertex in inverse
        distances = np.linalg.norm(smplx[mano_to_smplx] - smplx[vertex], axis=1)
        mano_id = inverse[vertex] if exact else int(distances.argmin())
        landmarks.append(dict(query=row, smplx_vertex=vertex, mano_vertex=mano_id,
                              exact=exact, distance_mm=float(distances[mano_id] * 1000)))
    # Fixed Euclidean FPS on the unposed, mean-shape template; seed = vertex 0.
    fps = sample_fps(vertices, [0])
    # Standard MANO tip IDs: thumb, index, middle, ring, pinky.
    fingertip_seeds = [744, 320, 443, 554, 671]
    seeded_fps = sample_fps(vertices, fingertip_seeds)
    seeded_fps128 = sample_fps(vertices, fingertip_seeds, count=128)
    assert seeded_fps128[:64] == seeded_fps
    assert len(set(fps)) == 64
    # Approximate anatomical partition by summed MANO skinning weights.
    regions = {'Palm/wrist': [0], 'Thumb': [13, 14, 15], 'Index': [1, 2, 3],
               'Middle': [4, 5, 6], 'Ring': [10, 11, 12], 'Pinky': [7, 8, 9]}
    weights = np.asarray(model['weights'])
    region_scores = np.stack([weights[:, joints].sum(axis=1) for joints in regions.values()], axis=1)
    vertex_regions = region_scores.argmax(axis=1).tolist()
    # Rigid display alignment only; does not change FPS distances.
    centered = vertices - vertices.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    wrist = np.asarray(model['J_regressor'] @ vertices)[0]
    y = axes[0]
    if (vertices.mean(axis=0) - wrist) @ y < 0:
        y = -y
    x = axes[1]
    z = np.cross(x, y)
    displayed = centered @ np.stack([x, y, z], axis=1) * 1000
    ids = [p['mano_vertex'] for p in landmarks]
    def coverage(sample):
        d = np.linalg.norm(vertices[:, None] - vertices[sample][None, :], axis=2).min(axis=1) * 1000
        return dict(mean_mm=float(d.mean()), max_mm=float(d.max()))
    data = dict(vertices=displayed.round(6).tolist(), faces=faces.tolist(), fps=fps,
                mamma=landmarks, unique_mamma=len(set(ids)), overlap=len(set(fps) & set(ids)),
                seeded_fps=seeded_fps, fingertip_seeds=fingertip_seeds,
                seeded_fps128=seeded_fps128,
                region_names=list(regions), vertex_regions=vertex_regions,
                coverage=dict(fps=coverage(fps), seeded=coverage(seeded_fps), seeded128=coverage(seeded_fps128), mamma=coverage(ids)),
                template='MANO_RIGHT v_template (unposed, mean shape)', fps_seed=0,
                mapping_source=mapping['source'],
                sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (args.mano, args.mapping, config, selector_path, smplx_path)})
    output = Path(__file__).parent / 'dist/data.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(data, separators=(',', ':')))
    print(json.dumps({k: data[k] for k in ('unique_mamma', 'overlap', 'coverage')}, indent=2))
    print('Approximate mappings:', [p for p in landmarks if not p['exact']])
    print('Wrote', output)


if __name__ == '__main__':
    main()
