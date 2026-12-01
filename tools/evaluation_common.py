"""Shared fixed-crop inference and multiview fitting for external datasets."""
from pathlib import Path
import sys, json, shutil, multiprocessing as mp, tarfile
from types import SimpleNamespace
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from PIL import Image
from mamma_hands import MammaHandsConfig, MammaHandsNet
from mamma_hands.transforms import normalize_images
from mamma_hands.fitting_geometry import undo_crop
from mamma_hands.overfit import file_hash
from mamma_hands.output_sync import copy_verified
from evaluate_pilot_fitting import infer, worker_init, fit_one, aggregate, save_json, METRICS

MANO = Path(__import__('os').environ.get('MANO_ROOT', '/home/clay4d/models/hand-baselines/hamer/_DATA/data/mano'))


def dex_infer(checkpoint, dest, rows):
    path = dest/'predictions.npz'
    if path.exists():
        assert json.loads((dest/'inference.json').read_text())['checkpoint_sha256'] == file_hash(checkpoint)
        return dict(np.load(path))
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = MammaHandsNet(MammaHandsConfig(**saved['metadata']['model_config']), allow_random_init=True)
    model.load_state_dict(saved['model'], strict=True)
    model.eval()
    values = defaultdict(list)
    with torch.inference_mode():
        for start in range(0, len(rows), 16):
            images = []
            for r in rows[start:start+16]:
                rgb = torch.tensor(np.array(Image.open(r['crop_path'])), dtype=torch.float32).permute(2,0,1)/255
                if r['side'] == 'left': rgb = rgb.flip(-1)
                images.append(rgb)
            for k,v in model(normalize_images(torch.stack(images))).items():
                values[k].append(v.numpy())
            print('DEX INFERENCE', min(start+16,len(rows)), '/', len(rows), flush=True)
    pred = {k:np.concatenate(v) for k,v in values.items()}
    assert all(np.isfinite(v).all() for v in pred.values())
    np.savez_compressed(path, **pred)
    save_json(dest/'inference.json', dict(checkpoint_epoch=saved['epoch'], checkpoint_sha256=file_hash(checkpoint), inference='CPU FP32, eval, fixed evaluation crops'))
    return pred


def prepare_inputs(source, dest, run, rows, pred, dimensions, indices):
    (dest/'inputs').mkdir(exist_ok=True)
    (dest/'fits').mkdir(exist_ok=True)
    for job in run['jobs']:
        with np.load(source/'inputs'/f"{job['stem']}.npz") as raw:
            values = {k:raw[k].copy() for k in ['intrinsics','extrinsics','gt_vertices','gt_joints']}
            old_sizes = raw['crop_sizes'].copy()
        obs = defaultdict(list)
        ix = indices(job)
        assert [rows[i]['camera'] for i in ix] == job['cameras']
        for i in ix:
            r = rows[i]
            xy,sigma,valid = undo_crop(pred['coordinates'][i], pred['log_sigma'][i], r['crop_box'], r['side'])
            width,height = dimensions(r)
            valid &= (xy[:,0]>=0)&(xy[:,0]<width)&(xy[:,1]>=0)&(xy[:,1]<height)
            vis = pred['visibility_probability'][i,:,0] if 'visibility_probability' in pred else 1/(1+np.exp(-pred['visibility_logits'][i,:,0]))
            for k,v in dict(xy=xy,sigma=sigma,valid=valid,visibility=vis,crop_sizes=r['crop_box'][2]).items(): obs[k].append(v)
        np.testing.assert_array_equal(obs['crop_sizes'], old_sizes)
        np.savez_compressed(dest/'inputs'/f"{job['stem']}.npz", **values, **obs)
    save_json(dest/'fitting_run.json', run)


def fit_dataset(dest, run):
    results=[]; pending=[]
    for j in run['jobs']:
        path=dest/'fits'/f"{j['stem']}.json"
        if path.exists(): results.append(json.loads(path.read_text()))
        else: pending.append(j)
    with ProcessPoolExecutor(max_workers=24, mp_context=mp.get_context('spawn'), initializer=worker_init,
            initargs=(str(dest),str(MANO),run['config'],run['vertex_ids'])) as pool:
        for future in as_completed([pool.submit(fit_one,j) for j in pending]):
            r=future.result();results.append(r)
            print('FIT',dest.name,len(results),'/',len(run['jobs']),r['stem'],r['status'],flush=True)
            if len(results)%20==0: save_json(dest/'summary.json',dict(complete=False,completed=len(results),all=aggregate(results),results=results))
    summary=dict(complete=len(results)==len(run['jobs']),completed=len(results),all=aggregate(results),results=results,
                 by_object={o:aggregate([r for r in results if r['object']==o]) for o in sorted({r['object'] for r in results})})
    save_json(dest/'summary.json',summary)
    return summary
