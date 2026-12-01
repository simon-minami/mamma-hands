"""Fit independent MANO hands to synchronized ARCTIC landmark predictions."""
import argparse
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from PIL import Image,ImageDraw
from mamma_hands.fitting import FittingConfig,fit_hand,load_mano
from mamma_hands.fitting_geometry import undo_crop
from mamma_hands.landmarks import MANO_FINGERTIP_FPS_128


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def overlays(path,manifest_path,views,side,uv):
    canvas=Image.new('RGB',(4*256,2*280),(20,25,30))
    for i,view in enumerate(views):
        hand=view[side];im=Image.open(manifest_path.parent.parent/hand['image']).convert('RGB')
        draw=ImageDraw.Draw(im)
        box=np.asarray(hand['crop_box']);pred=(uv[i]-box[:2])*256/box[2]
        for gt,point in zip(hand['crop_xy'],pred):
            x,y=point;gx,gy=gt
            if np.isfinite(point).all() and max(abs(x),abs(y))<10000:
                draw.line((gx,gy,x,y),fill=(170,170,170))
                draw.line((x-2,y,x+2,y),fill=(255,100,100));draw.line((x,y-2,x,y+2),fill=(255,100,100))
            draw.ellipse((gx-2,gy-2,gx+2,gy+2),outline=(80,240,150))
        left=(i%4)*256;top=(i//4)*280;canvas.paste(im,(left,top))
        ImageDraw.Draw(canvas).text((left+4,top+258),f'Camera {view["camera"]} | {side}',fill='white')
    canvas.save(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=ROOT/'data/overfit_notebook/data/manifest.json')
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--predictions',type=Path)
    source.add_argument('--ground-truth',action='store_true',help='Oracle 2D observations only; never GT initialization')
    p.add_argument('--config',type=Path,default=ROOT/'configs/fitting_pose_weak.json')
    p.add_argument('--mano',type=Path,default=Path(__import__('os').environ.get('MANO_ROOT', '/home/clay4d/models/hand-baselines/hamer/_DATA/data/mano')))
    p.add_argument('--frames',type=int,nargs='+',help='Source image frame numbers; default all manifest frames')
    p.add_argument('--side',choices=['left','right','both'],default='both')
    p.add_argument('--weighting',choices=['uniform','uncertainty','uncertainty_visibility'])
    p.add_argument('--noise-crop-px',type=float,default=0.,help='GT observation diagnostic only')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device',default='cpu')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.noise_crop_px<0 or (args.noise_crop_px and not args.ground_truth):p.error('Noise requires GT observations and nonnegative sigma')
    torch.set_num_threads(args.threads)
    cfg=FittingConfig(**json.loads(args.config.read_text()))
    if args.weighting:cfg=replace(cfg,weighting=args.weighting)
    manifest=json.loads(args.manifest.read_text());ids=manifest['vertex_ids']
    if ids!=list(MANO_FINGERTIP_FPS_128[:64]):p.error('Manifest must use the baseline 64 landmarks in order')
    subject=manifest['sequence'].split('/')[0]
    metadata=Path(manifest['source_root'])/'meta/misc.json'
    calibration=json.loads(metadata.read_text())[subject]
    frames=[f for f in manifest['frames'] if args.frames is None or f['image_frame'] in args.frames]
    if not frames or (args.frames and set(args.frames)!={f['image_frame'] for f in frames}):p.error('Requested source frame absent from manifest')
    predictions=None;lookup={}
    if args.predictions:
        predictions=np.load(args.predictions,allow_pickle=False)
        if predictions['landmark_vertex_ids'].tolist()!=ids:p.error('Prediction landmark order differs')
        keys=list(zip(predictions['source_frame'].tolist(),predictions['camera'].tolist(),predictions['side'].tolist()))
        if len(set(keys))!=len(keys):p.error('Duplicate prediction identities')
        lookup={key:i for i,key in enumerate(keys)}
        size=len(keys)
        for key,shape in [('coordinates',(size,64,2)),('log_sigma',(size,64,1)),('visibility_probability',(size,64,1))]:
            if predictions[key].shape!=shape:p.error(f'Invalid {key} shape')
    if args.output.exists() and any(args.output.iterdir()):p.error('Output is not empty; choose a new directory')
    args.output.mkdir(parents=True,exist_ok=True)
    sides=['left','right'] if args.side=='both' else [args.side]
    models={side:load_mano(args.mano,side,args.device) for side in sides}
    run=dict(config=asdict(cfg),sequence=manifest['sequence'],source_frames=[f['image_frame'] for f in frames],
             sides=sides,observation_source='GT projections' if args.ground_truth else str(args.predictions.resolve()),
             prediction_sha256=file_hash(args.predictions) if args.predictions else None,
             manifest_sha256=file_hash(args.manifest),calibration_sha256=file_hash(metadata),
             mano_sha256={s:file_hash(args.mano/f'MANO_{s.upper()}.pkl') for s in sides},
             crop_padding=manifest.get('crop_padding'),units='world metres; reprojection original-image pixels',
             initialization='mean pose/shape and triangulated palm only; no GT pose/shape',
             noise_crop_px=args.noise_crop_px,seed=args.seed,device=args.device,
             scope='Independent frames/hands; no temporal/contact terms; annotation-derived crops')
    (args.output/'run.json').write_text(json.dumps(run,indent=2)+'\n')
    rng=np.random.default_rng(args.seed);results=[]
    for frame in frames:
        views=sorted(frame['views'],key=lambda v:v['camera'])
        if [v['camera'] for v in views]!=list(range(1,9)):raise ValueError('Expected exactly eight exocentric views')
        K=np.asarray([v['intrinsics'] for v in views]);E=np.asarray([calibration['world2cam'][v['camera']-1] for v in views])
        if E.shape==(8,3,4):E=np.concatenate((E,np.tile([[[0,0,0,1]]],(8,1,1))),axis=1)
        for side in sides:
            xy=[];sig=[];vis=[];valid=[];sizes=[]
            for view in views:
                hand=view[side];box=hand['crop_box'];sizes.append(box[2])
                if args.ground_truth:
                    u=np.asarray(hand['xy'],float)
                    u=u+rng.normal(size=u.shape)*args.noise_crop_px*box[2]/256
                    s=np.full(64,max(args.noise_crop_px,1.)*box[2]/256)
                    v=np.asarray(hand['visible'],float)
                    crop=(u-np.asarray(box[:2]))*256/box[2]
                    ok=(crop>=0).all(-1)&(crop<256).all(-1)
                else:
                    key=(frame['image_frame'],view['camera'],side)
                    if key not in lookup:
                        u=np.zeros((64,2));s=np.ones(64);v=np.zeros(64);ok=np.zeros(64,bool)
                    else:
                        i=lookup[key]
                        u,s,ok=undo_crop(predictions['coordinates'][i],predictions['log_sigma'][i],box,side)
                        v=predictions['visibility_probability'][i,:,0]
                ok &= (u[:,0]>=0)&(u[:,0]<view['width'])&(u[:,1]>=0)&(u[:,1]<view['height'])
                xy.append(u);sig.append(s);vis.append(v);valid.append(ok)
            start=time.monotonic()
            result=fit_hand(models[side],ids,np.asarray(xy),np.asarray(sig),np.asarray(vis),np.asarray(valid),np.asarray(sizes),K,E,cfg)
            row={k:v for k,v in result.items() if not isinstance(v,np.ndarray) and k!='config'}
            row.update(source_frame=frame['image_frame'],side=side,seconds=time.monotonic()-start)
            stem=f'{frame["image_frame"]:05d}_{side}'
            arrays={k:v for k,v in result.items() if isinstance(v,np.ndarray)}
            if arrays:
                # GT mesh is used ONLY after fitting, for evaluation.
                gt_cam=np.asarray(views[0][side]['mesh_camera'])
                gt_world=(gt_cam-E[0,:3,3])@E[0,:3,:3]
                error=np.linalg.norm(result['vertices']-gt_world,axis=-1)*1000
                reg=models[side].J_regressor[0].detach().cpu().numpy()
                offset=reg@result['vertices']-reg@gt_world
                row['mean_vertex_error_mm']=float(error.mean())
                row['mesh_wrist_aligned_vertex_error_mm']=float(np.linalg.norm(result['vertices']-offset-gt_world,axis=-1).mean()*1000)
                arrays.update(faces=models[side].faces,landmark_vertex_ids=np.asarray(ids))
                np.savez_compressed(args.output/f'{stem}.npz',**arrays)
                overlays(args.output/f'{stem}.jpg',args.manifest,views,side,result['projected_xy'])
            (args.output/f'{stem}.json').write_text(json.dumps(row,indent=2)+'\n')
            results.append(row);print(json.dumps(row),flush=True)
            (args.output/'summary.json').write_text(json.dumps(dict(run=run,results=results),indent=2)+'\n')
    if predictions is not None:predictions.close()


if __name__=='__main__':main()
