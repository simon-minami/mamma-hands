"""Zero-shot DexYCB subset evaluation with the unchanged ARCTIC crop/fitting baseline."""
from pathlib import Path
import sys,json,io,time
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch,yaml
from PIL import Image,ImageDraw
from mamma_hands import MammaHandsConfig,MammaHandsNet
from mamma_hands.landmarks import MANO_FINGERTIP_FPS_128
from mamma_hands.fitting import load_mano,ModelUnpickler,FittingConfig
from mamma_hands.fitting_geometry import undo_crop,project,triangulate
from mamma_hands.transforms import normalize_images
from mamma_hands.overfit import file_hash
from evaluate_pilot_fitting import TIPS,worker_init,fit_one,aggregate,save_json

DATA=ROOT/'outputs/dexycb-small';OUT=Path(__import__('os').environ.get('EVAL_OUTPUT', str(ROOT/'runs/dexycb')));MANO=Path(__import__('os').environ.get('MANO_ROOT', '/home/clay4d/models/hand-baselines/hamer/_DATA/data/mano'))
IDS=list(MANO_FINGERTIP_FPS_128[:64]);ORDER=[0,5,6,7,9,10,11,17,18,19,13,14,15,1,2,3]
OBJECTS={1:'master_chef_can',2:'cracker_box',3:'sugar_box',4:'tomato_soup_can',5:'mustard_bottle',6:'tuna_fish_can',7:'pudding_box',8:'gelatin_box',9:'potted_meat_can',10:'banana',11:'pitcher',12:'bleach_cleanser',13:'bowl',14:'mug',15:'power_drill',16:'wood_block',17:'scissors',18:'marker',19:'large_clamp',20:'extra_large_clamp',21:'foam_brick'}
class Loader(yaml.SafeLoader):pass
Loader.add_constructor('tag:yaml.org,2002:python/tuple',lambda loader,node:tuple(loader.construct_sequence(node)))
def read_yaml(path):return yaml.load(path.read_text(),Loader=Loader)
def cam_project(v,k):
 q=v@k.T;return q[:,:2]/q[:,2:]

def prepare():
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'inputs').mkdir(exist_ok=True);(OUT/'fits').mkdir(exist_ok=True);(OUT/'crops').mkdir(exist_ok=True)
 models={s:load_mano(MANO,s) for s in ['left','right']};components={}
 for s in models:
  with (MANO/f'MANO_{s.upper()}.pkl').open('rb') as f:components[s]=torch.tensor(ModelUnpickler(f,encoding='latin1').load()['hands_components'],dtype=torch.float64)
 jobs=[];rows=[];excluded=[];checks=[]
 for selection in sorted(DATA.glob('*-download.json')):
  selection=json.loads(selection.read_text())
  for sequence,entry in selection['sequences'].items():
   meta=entry['metadata'];side=meta['mano_sides'][0];obj=OBJECTS[meta['ycb_ids'][meta['ycb_grasp_ind']]]
   beta=read_yaml(DATA/('calibration/mano_'+meta['mano_calib'][0])/'mano.yml')['betas']
   cal=read_yaml(DATA/('calibration/extrinsics_'+meta['extrinsics'])/'extrinsics.yml')
   for frame in entry['frames']:
    indices=[];world_vertices=[];world_joints=[];native_uv=[];ks=[];es=[]
    stem=sequence.replace('/','-')+f'-{frame:06d}-{side}'
    for camera in meta['serials']:
     folder=DATA/sequence/camera;lab=np.load(folder/f'labels_{frame:06d}.npz');p=torch.tensor(lab['pose_m'],dtype=torch.float64)
     identity=dict(sequence=sequence,source_frame=frame,camera=camera,side=side,object=obj)
     if not torch.any(p):excluded.append(dict(**identity,reason='missing_pose'));continue
     with torch.no_grad():gt=models[side](global_orient=p[:,:3],hand_pose=p[:,3:48]@components[side],transl=p[:,48:],betas=torch.tensor([beta],dtype=torch.float64))
     vc=gt.vertices[0].numpy();jc=gt.joints[0,:16].numpy()
     joint_error=float(abs(jc-lab['joint_3d'][0,ORDER]).max());assert joint_error<2e-5,(identity,joint_error)
     intr=read_yaml(DATA/'calibration/intrinsics'/f'{camera}_640x480.yml')['color'];k=np.array([[intr['fx'],0,intr['ppx']],[0,intr['fy'],intr['ppy']],[0,0,1]])
     jp=cam_project(lab['joint_3d'][0],k);joint_pixel_error=float(abs(jp-lab['joint_2d'][0]).max());assert joint_pixel_error<.01
     c2w=np.eye(4);c2w[:3]=np.array(cal['extrinsics'][camera]).reshape(3,4);e=np.linalg.inv(c2w)
     vw=vc@c2w[:3,:3].T+c2w[:3,3];jw=np.concatenate([jc,vc[TIPS]])@c2w[:3,:3].T+c2w[:3,3]
     uv=cam_project(vc,k);lo,hi=uv.min(0),uv.max(0);size=float(2*max(hi-lo));center=(lo+hi)/2;box=[*(center-size/2),size,size]
     reason=None
     if not np.isfinite(uv).all() or (vc[:,2]<=0).any():reason='invalid_geometry'
     elif (uv[:,0]<0).any() or (uv[:,0]>=640).any() or (uv[:,1]<0).any() or (uv[:,1]>=480).any():reason='hand_out_of_image'
     elif size<32:reason='tiny_hand'
     if reason:excluded.append(dict(**identity,reason=reason));continue
     rgb=Image.open(folder/f'color_{frame:06d}.jpg').convert('RGB');x,y,w,h=box
     crop=rgb.transform((256,256),Image.Transform.EXTENT,(x,y,x+w,y+h),Image.Resampling.BICUBIC)
     path=OUT/'crops'/f'{stem}-{camera}.jpg';crop.save(path,quality=95)
     xy=(uv[IDS]-[x,y])*256/size
     indices.append(len(rows));rows.append(dict(**identity,crop_box=box,crop_path=str(path),image_path=str(folder/f'color_{frame:06d}.jpg'),gt_crop_xy=xy.tolist(),gt_native_xy=uv[IDS].tolist()))
     world_vertices.append(vw);world_joints.append(jw);native_uv.append(uv[IDS]);ks.append(k);es.append(e)
     checks.append(dict(joint_decode_max_m=joint_error,joint_projection_max_px=joint_pixel_error))
    if not indices:
     jobs.append(dict(stem=stem,sequence=sequence,source_frame=frame,side=side,object=obj,cameras=[],indices=[]));continue
    world_error=float(np.max(np.abs(np.asarray(world_vertices)-world_vertices[0])))
    assert world_error<2e-5,(stem,world_error)
    reproj,_=project(world_vertices[0][IDS],np.array(ks),np.array(es));projection_error=float(abs(reproj-native_uv).max());assert projection_error<.02,(stem,projection_error)
    np.savez_compressed(OUT/'inputs'/f'{stem}-geometry.npz',intrinsics=ks,extrinsics=es,gt_vertices=world_vertices[0],gt_joints=world_joints[0])
    jobs.append(dict(stem=stem,sequence=sequence,source_frame=frame,side=side,object=obj,cameras=[rows[i]['camera'] for i in indices],indices=indices,world_consistency_max_m=world_error,multiview_projection_max_px=projection_error))
 saved=torch.load(Path(__import__('os').environ['EVAL_CHECKPOINT']),weights_only=True,map_location='cpu')
 model=MammaHandsNet(MammaHandsConfig(**saved['metadata']['model_config']),allow_random_init=True);model.load_state_dict(saved['model'],strict=True);model.eval()
 pred=defaultdict(list)
 with torch.inference_mode():
  for start in range(0,len(rows),16):
   images=[]
   for r in rows[start:start+16]:
    rgb=torch.tensor(np.array(Image.open(r['crop_path'])),dtype=torch.float32).permute(2,0,1)/255
    if r['side']=='left':rgb=rgb.flip(-1)
    images.append(rgb)
   output=model(normalize_images(torch.stack(images)))
   for k,v in output.items():pred[k].append(v.cpu().numpy())
   print('INFERENCE',min(start+16,len(rows)),'/',len(rows),flush=True)
 pred={k:np.concatenate(v) for k,v in pred.items()};assert all(np.isfinite(v).all() for v in pred.values());np.savez_compressed(OUT/'predictions.npz',**pred)
 for i,r in enumerate(rows):
  xy,sigma,valid=undo_crop(pred['coordinates'][i],pred['log_sigma'][i],r['crop_box'],r['side']);r['prediction_native_xy']=xy.tolist();r['prediction_crop_xy']=((xy-r['crop_box'][:2])*256/r['crop_box'][2]).tolist()
  r['mean_error_crop_px']=float(np.linalg.norm(np.array(r['prediction_crop_xy'])-r['gt_crop_xy'],axis=-1).mean());r['mean_error_native_px']=float(np.linalg.norm(xy-r['gt_native_xy'],axis=-1).mean())
 for job in jobs:
  values=defaultdict(list)
  for i in job['indices']:
   r=rows[i];xy,sigma,valid=undo_crop(pred['coordinates'][i],pred['log_sigma'][i],r['crop_box'],r['side']);valid&=(xy[:,0]>=0)&(xy[:,0]<640)&(xy[:,1]>=0)&(xy[:,1]<480)
   values['xy'].append(xy);values['sigma'].append(sigma);values['valid'].append(valid);values['visibility'].append(1/(1+np.exp(-pred['visibility_logits'][i,:,0])));values['crop_sizes'].append(r['crop_box'][2])
  with np.load(OUT/'inputs'/f"{job['stem']}-geometry.npz") as geometry:np.savez_compressed(OUT/'inputs'/f"{job['stem']}.npz",**values,**dict(geometry))
 config=json.loads((ROOT/'configs/fitting_pose_weak.json').read_text())
 run=dict(dataset='DexYCB small convenience subset; not an official benchmark split',jobs=jobs,crops=rows,excluded=excluded,vertex_ids=IDS,config=config,checkpoint_epoch=saved['epoch'],checkpoint_sha256=file_hash(Path(__import__('os').environ['EVAL_CHECKPOINT'])),inference='CPU FP32, eval, no augmentation or adaptation',crop='GT projected MANO mesh square bounds expanded 2x, bicubic JPEG95 256x256; left-hand mirror; same complete-hand-in-image and 32px minimum crop filters as ARCTIC',visibility='Predicted visibility used in fitting. No visibility accuracy reported: complete occluder geometry was not downloaded.',metrics='Equal-weight per successful hand/frame fit; same 21 joints (MANO16 + baseline tips) as ARCTIC comparison, not official DexYCB joint-tip convention. Absolute master-camera/world and wrist-translation aligned mm.',geometry_checks=dict(max_joint_decode_error_m=max(x['joint_decode_max_m'] for x in checks),max_joint_projection_error_px=max(x['joint_projection_max_px'] for x in checks)),sources=['https://dex-ycb.github.io/','https://github.com/NVlabs/dex-ycb-toolkit/blob/master/examples/visualize_pose.py','https://github.com/NVlabs/dex-ycb-toolkit/blob/master/dex_ycb_toolkit/sequence_loader.py'])
 save_json(OUT/'evaluation.json',run)
 return run

def summary(run,results):
 groups={'all':results,**{o:[r for r in results if r['object']==o] for o in sorted(set(j['object'] for j in run['jobs']))}}
 crop_errors={group:dict(crops=len(rows),mean_error_crop_px=float(np.mean([r['mean_error_crop_px'] for r in rows])),mean_error_native_px=float(np.mean([r['mean_error_native_px'] for r in rows]))) for group,rows in {'all':run['crops'],**{o:[r for r in run['crops'] if r['object']==o] for o in sorted(set(j['object'] for j in run['jobs']))}}.items() if rows}
 s=dict(expected=len(run['jobs']),completed=len(results),complete=len(results)==len(run['jobs']),checkpoint_epoch=run['checkpoint_epoch'],checkpoint_sha256=run['checkpoint_sha256'],inference=crop_errors,excluded=dict(Counter(r['reason'] for r in run['excluded'])),fitting={k:aggregate(v) for k,v in groups.items()},results=results)
 save_json(OUT/'summary.json',s);return s

def gallery(run):
 # Fixed middle-time camera examples: selection is independent of model errors.
 selected=[]
 for seq in sorted(set(r['sequence'] for r in run['crops'])):
  rs=[r for r in run['crops'] if r['sequence']==seq];frames=sorted(set(r['source_frame'] for r in rs));rs=[r for r in rs if r['source_frame']==frames[len(frames)//2]];selected+=rs[::max(1,len(rs)//2)][:2]
 im=Image.new('RGB',(4*256,((len(selected)+3)//4)*286),'#101820');d=ImageDraw.Draw(im)
 for n,r in enumerate(selected):
  crop=Image.open(r['crop_path']).convert('RGB');c=ImageDraw.Draw(crop)
  for (gx,gy),(px,py) in zip(r['gt_crop_xy'],r['prediction_crop_xy']):
   c.ellipse((gx-2,gy-2,gx+2,gy+2),outline='#00ff88');c.line((px-3,py,px+3,py),fill='#ff4655');c.line((px,py-3,px,py+3),fill='#ff4655')
  x=n%4*256;y=n//4*286;im.paste(crop,(x,y));d.text((x+3,y+257),f"{r['object']} {r['side']} f{r['source_frame']} {r['mean_error_crop_px']:.1f}px",fill='white')
 im.save(OUT/'prediction-gallery.jpg',quality=95)

def main():
 torch.set_num_threads(4)
 run=json.loads((OUT/'evaluation.json').read_text()) if (OUT/'evaluation.json').exists() else prepare()
 assert run['checkpoint_sha256']==file_hash(Path(__import__('os').environ['EVAL_CHECKPOINT'])), 'Use a new output directory for a different checkpoint'
 results=[];pending=[]
 for j in run['jobs']:
  p=OUT/'fits'/f"{j['stem']}.json"
  if p.exists():results.append(json.loads(p.read_text()))
  else:pending.append(j)
 with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=worker_init,initargs=(str(OUT),str(MANO),run['config'],IDS)) as pool:
  for task in as_completed([pool.submit(fit_one,j) for j in pending]):
   row=task.result();results.append(row);print('FIT',len(results),'/',len(run['jobs']),row['stem'],row['status'],row.get('mpjpe_mm'),flush=True);summary(run,results)
 print('COMPLETE',json.dumps({k:v for k,v in summary(run,results).items() if k!='results'}),flush=True)
if __name__=='__main__':main()
