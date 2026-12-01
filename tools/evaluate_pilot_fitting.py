"""Full pilot-validation inference and independent multiview MANO fitting.

One fit per selected (sequence, source frame, hand), using selected cameras only.
GT is decoded for evaluation and checked against the dataset, never used by fit_hand.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader
from mamma_hands import MammaHandsConfig, MammaHandsNet
from mamma_hands.dataset import PilotDataset
from mamma_hands.fitting import FittingConfig, fit_hand, load_mano
from mamma_hands.fitting_geometry import undo_crop
from mamma_hands.overfit import file_hash

TIPS = [744, 320, 443, 554, 671]  # thumb, index, middle, ring, little
METRICS = ['mpjpe_mm', 'mpvpe_mm', 'wrist_aligned_mpjpe_mm', 'wrist_aligned_mpvpe_mm']


def save_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def errors(vertices, joints, gt_vertices, gt_joints):
    """21 joints (MANO 16 plus mesh fingertips), 778 vertices, metres -> mm."""
    assert vertices.shape == gt_vertices.shape == (778, 3)
    assert joints.shape == gt_joints.shape == (21, 3)
    assert all(np.isfinite(x).all() for x in [vertices, joints, gt_vertices, gt_joints])
    offset = joints[0] - gt_joints[0]
    mean = lambda x: float(np.linalg.norm(x, axis=-1).mean() * 1000)
    return dict(mpjpe_mm=mean(joints-gt_joints), mpvpe_mm=mean(vertices-gt_vertices),
                wrist_aligned_mpjpe_mm=mean(joints-offset-gt_joints),
                wrist_aligned_mpvpe_mm=mean(vertices-offset-gt_vertices))


def infer(a, manifest):
    target = a.output/'predictions.npz'
    checkpoint_sha = file_hash(a.checkpoint)
    fingerprint = file_hash(manifest)
    if target.exists():
        meta = json.loads((a.output/'inference.json').read_text())
        assert meta['checkpoint_sha256'] == checkpoint_sha and meta['manifest_sha256'] == fingerprint
        return
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    assert saved['metadata']['validation_fingerprint'] == fingerprint
    model = MammaHandsNet(MammaHandsConfig(**saved['metadata']['model_config']), allow_random_init=True)
    model.load_state_dict(saved['model'], strict=True)
    model.to(a.device).eval()
    ds = PilotDataset(manifest, cache_images=True)
    assert ds.split == 'validation'
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2)
    values = defaultdict(list)
    with torch.inference_mode():
        for batch in loader:
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.device.startswith('cuda')):
                pred = model(batch['image'].to(a.device))
            for k in ['coordinates', 'log_sigma']:
                values[k].append(pred[k].float().cpu().numpy())
            values['visibility_probability'].append(pred['visibility_logits'].float().sigmoid().cpu().numpy())
            values['indices'].append(batch['index'].numpy())
    arrays = {k: np.concatenate(v) for k, v in values.items()}
    np.testing.assert_array_equal(arrays['indices'], np.arange(len(ds)))
    assert all(np.isfinite(x).all() for x in arrays.values())
    np.savez_compressed(target, **arrays)
    save_json(a.output/'inference.json', dict(checkpoint=str(a.checkpoint), checkpoint_sha256=checkpoint_sha,
        checkpoint_epoch=saved['epoch'], checkpoint_step=saved['step'], manifest_sha256=fingerprint,
        crops=len(ds), encoder_frozen_during_training=saved['metadata']['model_config']['freeze_encoder'],
        inference='eval, BF16, no augmentation or adaptation'))
    print('INFERENCE COMPLETE', len(ds), 'checkpoint epoch', saved['epoch'], flush=True)
    del model, saved, ds, loader
    if a.device.startswith('cuda'): torch.cuda.empty_cache()


def prepare(a, manifest):
    m = json.loads(manifest.read_text())
    meta_path = a.data_root/'meta/misc.json'
    meta = json.loads(meta_path.read_text())
    pred = dict(np.load(a.output/'predictions.npz'))
    groups = defaultdict(list)
    for i, r in enumerate(m['samples']):
        groups[(r['sequence'], r['source_frame'], r['side'])].append(i)
    jobs = []
    cfg = FittingConfig(**json.loads(a.config.read_text()))
    (a.output/'inputs').mkdir(exist_ok=True)
    (a.output/'fits').mkdir(exist_ok=True)
    models = {s: load_mano(a.mano, s) for s in ['left', 'right']}
    with np.load(a.dataset/'validation_targets.npz') as t:
        world_landmarks = t['xyz_world'].copy()
    raw_hashes = {}
    for seq in sorted({k[0] for k in groups}):
        subject = seq.split('/')[0]
        raw_path = a.data_root/'raw_seqs'/f'{seq}.mano.npy'
        raw_hashes[seq] = file_hash(raw_path)
        raw = np.load(raw_path, allow_pickle=True).item()
        for key in sorted(k for k in groups if k[0] == seq):
            _, frame, side = key
            indices = sorted(groups[key], key=lambda i: m['samples'][i]['camera'])
            rows = [m['samples'][i] for i in indices]
            assert len({r['camera'] for r in rows}) == len(rows)
            gtrow = frame-int(meta[subject]['ioi_offset'])
            assert all(r['gt_row'] == gtrow for r in rows)
            # GT is produced separately, and passed only to metric computation after fitting.
            params = {dst: torch.as_tensor(raw[side][src][gtrow:gtrow+1], dtype=torch.float64)
                for src, dst in [('rot', 'global_orient'), ('pose', 'hand_pose'), ('trans', 'transl')]}
            params['betas'] = torch.as_tensor(raw[side]['shape'], dtype=torch.float64).reshape(1,10)
            with torch.no_grad(): gt = models[side](**params)
            gv = gt.vertices[0].numpy()
            gj = np.concatenate([gt.joints[0,:16].numpy(), gv[TIPS]])
            np.testing.assert_allclose(gv[m['vertex_ids']], world_landmarks[indices[0]], atol=2e-6, rtol=0)
            xy, sigma, vis, valid, sizes, K, E = [], [], [], [], [], [], []
            for i, r in zip(indices, rows):
                c = r['camera']; cal = meta[subject]
                u, s, ok = undo_crop(pred['coordinates'][i], pred['log_sigma'][i], r['crop_box'], side)
                width, height = cal['image_size'][c]
                ok &= (u[:,0]>=0)&(u[:,0]<width)&(u[:,1]>=0)&(u[:,1]<height)
                xy.append(u); sigma.append(s); valid.append(ok)
                vis.append(pred['visibility_probability'][i,:,0]); sizes.append(r['crop_box'][2])
                K.append(cal['intris_mat'][c-1]); ext = np.asarray(cal['world2cam'][c-1])
                if ext.shape == (3,4): ext = np.vstack([ext,[0,0,0,1]])
                E.append(ext)
            stem = seq.replace('/', '-')+f'-{frame:05d}-{side}'
            np.savez_compressed(a.output/'inputs'/f'{stem}.npz', xy=xy, sigma=sigma, visibility=vis,
                valid=valid, crop_sizes=sizes, intrinsics=K, extrinsics=E, gt_vertices=gv, gt_joints=gj)
            jobs.append(dict(stem=stem, sequence=seq, source_frame=frame, side=side,
                             object=rows[0]['object'], cameras=[r['camera'] for r in rows]))
        print('PREPARED', seq, flush=True)
    run = dict(inference=json.loads((a.output/'inference.json').read_text()), config=asdict(cfg),
        vertex_ids=m['vertex_ids'], jobs=jobs, calibration_sha256=file_hash(meta_path), raw_mano_sha256=raw_hashes,
        mano_sha256={s:file_hash(a.mano/f'MANO_{s.upper()}.pkl') for s in models},
        metrics='Mean Euclidean error in mm; absolute world coordinates and wrist-translation aligned; no rotation/scale alignment. 21 joints = MANO 16 + thumb/index/middle/ring/little mesh tips. 778 vertices.',
        aggregation='Equal weight per successful sequence/frame/hand fit, not per crop. Failures and view counts reported.',
        initialization='Triangulated predicted palm, mean MANO pose/shape; no GT initialization.',
        observations='Selected validation cameras only; predicted uncertainty and visibility; no GT visibility weighting.')
    save_json(a.output/'fitting_run.json', run)
    return run


_CONTEXT = None

def worker_init(output, mano, config, vertex_ids):
    global _CONTEXT
    torch.set_num_threads(1)
    _CONTEXT = (Path(output), {s:load_mano(mano,s) for s in ['left','right']}, FittingConfig(**config), vertex_ids)


def fit_one(job):
    out, models, cfg, ids = _CONTEXT
    row = dict(job); start = time.monotonic()
    with np.load(out/'inputs'/f"{job['stem']}.npz") as inp:
        try:
            result = fit_hand(models[job['side']], ids, **{k:inp[k] for k in
                ['xy','sigma','visibility','valid','crop_sizes','intrinsics','extrinsics']}, config=cfg)
            if len(job['cameras']) < cfg.triangulation_min_views:
                result = dict(status='insufficient_selected_views', reason=f'Requires {cfg.triangulation_min_views} views; validation selected {len(job["cameras"])}')
            row.update({k:v for k,v in result.items() if not isinstance(v,np.ndarray) and k!='config'})
            arrays = {k:v for k,v in result.items() if isinstance(v,np.ndarray)}
            if 'vertices' in result:
                v = result['vertices']; j = np.concatenate([result['joints'][:16],v[TIPS]])
                row.update(errors(v,j,inp['gt_vertices'],inp['gt_joints']))
                arrays['joints_21'] = j
                np.savez_compressed(out/'fits'/f"{job['stem']}.npz", **arrays)
        except (FloatingPointError, RuntimeError, ValueError) as e:
            row.update(status='failed_exception', reason=f'{type(e).__name__}: {e}')
    row['seconds'] = time.monotonic()-start
    save_json(out/'fits'/f"{job['stem']}.json",row)
    return row


def aggregate(rows):
    good = [r for r in rows if r['status']=='ok']
    return dict(attempted=len(rows),successful=len(good),failures=dict(Counter(r['status'] for r in rows if r['status']!='ok')),
        iteration_caps=sum(bool(r.get('iteration_cap_reached')) for r in good),
        view_counts=dict(Counter(str(len(r['cameras'])) for r in rows)),
        **{k:dict(mean=float(np.mean([r[k] for r in good])),median=float(np.median([r[k] for r in good])),
                  p90=float(np.percentile([r[k] for r in good],90))) if good else None for k in METRICS})


def summarize(out, run, rows):
    groups={'all':rows,'seen_objects':[r for r in rows if r['object']!='mixer'],
            'unseen_mixer':[r for r in rows if r['object']=='mixer']}
    groups.update({o:[r for r in rows if r['object']==o] for o in sorted({j['object'] for j in run['jobs']})})
    result=dict(expected=len(run['jobs']),completed=len(rows),complete=len(rows)==len(run['jobs']),
                groups={k:aggregate(v) for k,v in groups.items()},results=sorted(rows,key=lambda r:r['stem']))
    save_json(out/'summary.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int)
    p.add_argument('--stage',choices=['prepare','fit','all'],default='all')
    p.add_argument('--config',type=Path,default=ROOT/'configs/fitting_pose_weak.json')
    p.add_argument('--mano',type=Path,default=Path(__import__('os').environ.get('MANO_ROOT', '/home/clay4d/models/hand-baselines/hamer/_DATA/data/mano')))
    p.add_argument('--data-root',type=Path,default=Path(__import__('os').environ.get('ARCTIC_DATA_ROOT', '/mnt/nas/clay4d/arctic/arctic_data/data')))
    a=p.parse_args();torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=True)
    if a.stage in ['prepare','all']:
        infer(a,a.dataset/'validation_manifest.json');run=prepare(a,a.dataset/'validation_manifest.json')
    else:run=json.loads((a.output/'fitting_run.json').read_text())
    if a.stage=='prepare':return
    rows=[];pending=[]
    for job in run['jobs']:
        path=a.output/'fits'/f"{job['stem']}.json"
        if path.exists():rows.append(json.loads(path.read_text()))
        else:pending.append(job)
    if a.limit is not None:pending=pending[:a.limit]
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('spawn'),initializer=worker_init,
            initargs=(str(a.output),str(a.mano),run['config'],run['vertex_ids'])) as pool:
        tasks={pool.submit(fit_one,j):j for j in pending}
        for task in as_completed(tasks):
            row=task.result();rows.append(row)
            print('FIT',len(rows),'/',len(run['jobs']),row['stem'],row['status'],round(row['seconds'],1),
                  {k:round(row[k],2) for k in METRICS if k in row},flush=True)
            if len(rows)%10==0:summarize(a.output,run,rows)
    summary=summarize(a.output,run,rows)
    print('SUMMARY',json.dumps({k:v for k,v in summary.items() if k!='results'}),flush=True)

if __name__=='__main__':main()
