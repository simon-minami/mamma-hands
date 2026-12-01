"""Checkpoint evaluation with the fixed weak-prior fitter on OakInk-Image."""
from pathlib import Path
import sys,json,base64,re
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from PIL import Image,ImageDraw
from mamma_hands.fitting import load_mano
from mamma_hands.fitting_geometry import project,undo_crop
from mamma_hands.landmarks import MANO_FINGERTIP_FPS_128
from mamma_hands.overfit import file_hash
from evaluate_pilot_fitting import TIPS,save_json,METRICS
from evaluation_common import dex_infer,fit_dataset

DATA=ROOT/'outputs/oakink-small';OUT=Path(__import__('os').environ.get('EVAL_OUTPUT', str(ROOT/'runs/oakink')))
CHECKPOINT=Path(__import__('os').environ['EVAL_CHECKPOINT'])
ORDER=[0,5,6,7,9,10,11,17,18,19,13,14,15,1,2,3]
IDS=list(MANO_FINGERTIP_FPS_128[:64])

def prepare():
    for name in ['inputs','fits','crops']:(OUT/name).mkdir(parents=True,exist_ok=True)
    selection=json.loads((DATA/'selection.json').read_text());rows=[];jobs=[];excluded=[];checks=[]
    for s in selection['samples']:
        folder=DATA/s['stem'];g=dict(np.load(folder/'geometry.npz'))
        vc=g['verts_3d'].astype(float);jc=g['joints_3d'].astype(float);E=g['cam_extr'].astype(float);K=g['cam_intr'].astype(float)
        inverse=np.linalg.inv(E)
        vw=np.einsum('cvi,cji->cvj',vc,inverse[:,:3,:3])+inverse[:,None,:3,3]
        jw=np.einsum('cvi,cji->cvj',jc,inverse[:,:3,:3])+inverse[:,None,:3,3]
        world_error=max(float(abs(vw-vw[0]).max()),float(abs(jw-jw[0]).max()))
        assert world_error<2e-5,(s['stem'],world_error)
        proj=np.einsum('cvi,cji->cvj',jc,K);proj=proj[:,:,:2]/proj[:,:,2:]
        joint_projection_error=float(abs(proj-g['joints_2d']).max());assert joint_projection_error<.01
        seq='/'.join(s['image_paths'][0].split('/')[-3:-1]);obj=seq.split('_')[0]
        frame=int(Path(s['image_paths'][0]).stem.split('_')[-1]);indices=[];cams=[];camera_ids=[]
        for c in range(4):
            image=Image.open(folder/f'image_{c}.png').convert('RGB');width,height=image.size
            assert [width,height]==list(g['raw_size'][c])
            uv=vc[c]@K[c].T;uv=uv[:,:2]/uv[:,2:]
            lo,hi=uv.min(0),uv.max(0);size=float(2*max(hi-lo));center=(lo+hi)/2;box=[*(center-size/2),size,size]
            identity=dict(sequence=seq,source_frame=frame,side='right',object=obj,camera=s['cameras'][c],source_stem=s['stem'])
            reason=None
            if not np.isfinite(uv).all() or (vc[c,:,2]<=0).any():reason='invalid_geometry'
            elif (uv[:,0]<0).any() or (uv[:,0]>=width).any() or (uv[:,1]<0).any() or (uv[:,1]>=height).any():reason='hand_out_of_image'
            elif size<32:reason='tiny_hand'
            if reason:excluded.append(identity|dict(reason=reason));continue
            x,y,w,h=box;crop=image.transform((256,256),Image.Transform.EXTENT,(x,y,x+w,y+h),Image.Resampling.BICUBIC)
            crop_path=OUT/'crops'/f"{s['stem']}-{c}.jpg";crop.save(crop_path,quality=95)
            indices.append(len(rows));cams.append(s['cameras'][c]);camera_ids.append(c)
            rows.append(identity|dict(crop_box=box,crop_path=str(crop_path),image_path=str(folder/f'image_{c}.png'),
                width=width,height=height,gt_native_xy=uv[IDS].tolist(),gt_crop_xy=((uv[IDS]-[x,y])*256/w).tolist()))
        # Keep annotated MANO skeletal joints, reordered to MANO16, plus the same mesh tips as ARCTIC/DexYCB.
        gj=np.concatenate([jw[0,ORDER],vw[0,TIPS]])
        np.savez_compressed(OUT/'inputs'/f"{s['stem']}-geometry.npz",intrinsics=K[camera_ids],extrinsics=E[camera_ids],gt_vertices=vw[0],gt_joints=gj)
        jobs.append(dict(stem=s['stem'],sequence=seq,source_frame=frame,side='right',object=obj,cameras=cams,indices=indices))
        checks.append(dict(stem=s['stem'],world_consistency_max_m=world_error,joint_projection_max_px=joint_projection_error))
    # Geometry checks and fixed sample identities are saved before any network inference.
    run=dict(dataset='OakInk-Image: POEM-v2 public right-hand SP2 test shards; small convenience subset',jobs=jobs,crops=rows,excluded=excluded,
        selection=selection,geometry_checks=checks,vertex_ids=IDS,config=json.loads((ROOT/'configs/fitting_pose_weak.json').read_text()),
        checkpoint_epoch=int(torch.load(CHECKPOINT,map_location="cpu",weights_only=True,mmap=True)["epoch"]),checkpoint_sha256=file_hash(CHECKPOINT),inference='CPU FP32, eval, no adaptation',
        crop='GT projected mesh bounds, square expanded 2x, 256x256 bicubic JPEG95; same complete-hand-in-image filter as DexYCB',
        joints='Provided joints reordered to MANO16, plus baseline mesh tips [744,320,443,554,671]; native OakInk fingertip definitions differ.',
        visibility='Predicted visibility and uncertainty used in fitting; no GT visibility accuracy measured.',
        source='https://huggingface.co/datasets/JubSteven/POEM-v2')
    save_json(OUT/'preparation.json',run)
    print('PREPARED',len(rows),'crops',len(jobs),'groups; excluded',len(excluded),flush=True)
    pred=dex_infer(CHECKPOINT,OUT,rows)
    for i,r in enumerate(rows):
        xy,_,_=undo_crop(pred['coordinates'][i],pred['log_sigma'][i],r['crop_box'],r['side']);crop=(xy-r['crop_box'][:2])*256/r['crop_box'][2]
        r.update(prediction_native_xy=xy.tolist(),prediction_crop_xy=crop.tolist(),mean_error_crop_px=float(np.linalg.norm(crop-r['gt_crop_xy'],axis=-1).mean()),mean_error_native_px=float(np.linalg.norm(xy-r['gt_native_xy'],axis=-1).mean()))
    for j in jobs:
        obs=defaultdict(list)
        for i in j['indices']:
            r=rows[i];xy,sigma,valid=undo_crop(pred['coordinates'][i],pred['log_sigma'][i],r['crop_box'],r['side'])
            valid&=(xy[:,0]>=0)&(xy[:,0]<r['width'])&(xy[:,1]>=0)&(xy[:,1]<r['height'])
            for k,v in dict(xy=xy,sigma=sigma,valid=valid,visibility=1/(1+np.exp(-pred['visibility_logits'][i,:,0])),crop_sizes=r['crop_box'][2]).items():obs[k].append(v)
        with np.load(OUT/'inputs'/f"{j['stem']}-geometry.npz") as raw:np.savez_compressed(OUT/'inputs'/f"{j['stem']}.npz",**dict(raw),**obs)
        if len(j['cameras'])<3:save_json(OUT/'fits'/f"{j['stem']}.json",j|dict(status='insufficient_selected_views',seconds=0))
    save_json(OUT/'evaluation.json',run)
    return run

def main():
    torch.set_num_threads(4)
    run=json.loads((OUT/'evaluation.json').read_text()) if (OUT/'evaluation.json').exists() else prepare()
    assert run['checkpoint_sha256']==file_hash(CHECKPOINT), 'Use a new output directory for a different checkpoint'
    summary=fit_dataset(OUT,run)
    summary['inference']={k:float(np.mean([r[k] for r in run['crops']])) for k in ['mean_error_crop_px','mean_error_native_px']}
    save_json(OUT/'summary.json',summary)
    print('COMPLETE',summary['all'],flush=True)
if __name__=='__main__':main()
