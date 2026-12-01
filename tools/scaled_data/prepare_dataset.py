"""Resumable scaled crop/target preparation. Never starts training.

Each sequence is independently planned, materialized and published as a crop TAR.
Publication is bounded by worker count; scratch is retained until readback hashes pass.
"""
import argparse,collections,concurrent.futures,hashlib,importlib.util,json,os,shutil,subprocess,sys,tarfile,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'tools/data_audit')]
from support_filter import project
from mamma_hands.landmarks import MANO_FINGERTIP_FPS_128

def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
geom=module('temporal',ROOT/'tools/box_timeline/geometry.py');prep=module('prep',ROOT/'tools/arctic_viewer/prepare.py')
DATA=Path(__import__('os').environ.get('ARCTIC_DATA_ROOT', '/mnt/nas/clay4d/arctic/arctic_data/data'));D=ROOT/'outputs/scaled-data'

def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,separators=(',',':'),allow_nan=False)+'\n');q.replace(p)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def publish(src,dst):
 dst.parent.mkdir(parents=True,exist_ok=True);h=sha(src)
 if not dst.exists() or sha(dst)!=h:
  tmp=dst.with_suffix(dst.suffix+'.uploading');shutil.copyfile(src,tmp);assert sha(tmp)==h;tmp.replace(dst)
 return h

def worker(seq,args,context):
 import torch
 torch.set_num_threads(2)
 stem=seq.replace('/','-');scratch=Path(args.scratch)/stem;durable=Path(args.output);receipt=durable/'receipts'/f'{stem}.json'
 if receipt.exists():
  r=json.loads(receipt.read_text());assert r['context_sha256']==context['sha256'];return r
 scratch.mkdir(parents=True,exist_ok=True)
 if shutil.disk_usage(scratch).free<8*1024**3:raise RuntimeError('Less than 8 GiB scratch reserve')
 cfg=context['proposal'];subject,name=seq.split('/');split='validation' if subject=='s05' else 'train';ann=context['annotations'][seq];base=context['bases'][seq];meta=context['meta'][subject];policy=context['dark']['sequences'][seq];row=context['inventory'][seq]
 first=max(ann['first'],policy['min_source_frame'],ann.get('approved_source_range',[0])[0]);last=min(ann['last'],row.get('image_last_frame',ann['last']))
 available=[f for f in range(first,last+1) if geom.box_at_frame(base,ann,f)['supported']]
 required=set(context['pilot_frames'].get(seq,[]));assert required<=set(available),(seq,'pilot frames no longer eligible',required-set(available))
 target=min(len(available),cfg['validation_timesteps_per_sequence_target'] if split=='validation' else cfg['train_timesteps_per_sequence_target'])
 frames=set(required)
 # Preserve old validation timesteps; fill remaining positions by maximum spacing.
 if not frames:frames.update(available[i] for i in np.linspace(0,len(available)-1,target).round().astype(int))
 else:
  while len(frames)<target:frames.add(max(available,key=lambda f:min(abs(f-v) for v in frames)))
 frames=np.array(sorted(frames),dtype=int);assert len(frames)==target
 planroot=scratch/'plan';planroot.mkdir(exist_ok=True);cache=planroot/'geometry'/f'{seq}.npz';cache.parent.mkdir(parents=True,exist_ok=True)
 if cache.exists():
  with np.load(cache) as g:assert np.array_equal(g['frames'],frames);hands={s:g[s].copy() for s in ['left','right']};faces={s:g[s+'_faces'].copy() for s in hands}
 else:
  raw=np.load(DATA/f'raw_seqs/{seq}.mano.npy',allow_pickle=True).item();hands,faces=prep.decode_hands(raw,Path(__import__('os').environ.get('MANO_ROOT', '/home/clay4d/models/hand-baselines/hamer/_DATA/data/mano')),frames-int(meta['ioi_offset']));np.savez_compressed(cache,frames=frames,**hands,**{s+'_faces':f for s,f in faces.items()})
 records=[];excluded=[];ids=np.array(MANO_FINGERTIP_FPS_128[:64]);partial=0
 for c in range(1,9):
  ext=np.array(meta['world2cam'][c-1]);K=np.array(meta['intris_mat'][c-1]);w,h=meta['image_size'][c]
  for i,f in enumerate(frames):
   for side in ['left','right']:
    xy,vc=project(hands[side][i],ext,K);ident=dict(sequence=seq,source_frame=int(f),gt_row=int(f-meta['ioi_offset']),camera=c,side=side);reason=None
    if not np.isfinite(xy).all() or (vc[:,2]<=0).any():reason='invalid_geometry'
    inside=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
    if not inside[ids].any():reason='no_in_image_landmarks'
    lo,hi=xy.min(0),xy.max(0);size=float(max(hi-lo)*cfg['crop_padding']);center=(lo+hi)/2
    if size<32:reason='tiny_hand'
    if reason:excluded.append(dict(**ident,reason=reason));continue
    partial+=int(not inside.all());records.append(dict(**ident,split=split,object=name.split('_')[0],geometry_index=i,crop_box=[float(center[0]-size/2),float(center[1]-size/2),size,size],partially_clipped=not bool(inside.all())))
 assert records
 stats=dict(available_timesteps=len(available),selected_timesteps=len(frames),kept_crops=len(records),partial_hand_crops=partial,excluded_crops=len(excluded),preserved_pilot_timesteps=len(required),first=int(frames[0]),last=int(frames[-1]))
 write(planroot/'cuboids.json',{'sequences':{seq:base}});write(planroot/'box_annotations'/f'{stem}.json',ann)
 plan=dict(version=3,records=records,excluded=excluded,stats={seq:stats},vertex_ids=ids.tolist(),crop_padding=2,image_size=256,retain_partially_clipped_hands=True,train_subjects=cfg['train_subjects'],dark_frame_policy={'sequences':{seq:policy}},box_geometry_sha256=context['sha256'],visibility='both MANO hands + SMPL-X non-hand body + articulated GT object + reviewed temporal box; 1mm ray tolerance; out-of-image targets masked',background_policy='Small paper ignored per user; capsulemachine_use_01 excluded; no 2D-overlap rejection',context_sha256=context['sha256'])
 write(planroot/'selection.json',plan);output=scratch/'dataset';env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
 logfile=D/'dataset-build/logs'/f'{stem}.log';logfile.parent.mkdir(parents=True,exist_ok=True)
 with logfile.open('a') as log:
  subprocess.run([sys.executable,str(ROOT/'tools/data_audit/build_pilot.py'),'--plan',str(planroot/'selection.json'),'--output',str(output),'--stage','all','--workers','4','--archive-scratch',str(scratch/'source')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 # Hash/decode validation already performed by finalizer; preserve one-sequence manifest.
 manifest=json.loads((output/f'{split}_manifest.json').read_text());labels=output/f'{split}_targets.npz'
 archive=scratch/f'{stem}.tar'
 with tarfile.open(archive,'w') as tar:
  for r in manifest['samples']:tar.add(output/r['image'],arcname=r['image'],recursive=False)
 files={f'shards/{stem}.tar':archive,f'sequences/{stem}/manifest.json':output/f'{split}_manifest.json',f'sequences/{stem}/targets.npz':labels,f'sequences/{stem}/labels.npz':output/'labels'/f'{stem}.npz',f'sequences/{stem}/selection.json':planroot/'selection.json',f'sequences/{stem}/geometry.npz':cache,f'sequences/{stem}/box.json':planroot/'box_annotations'/f'{stem}.json'}
 hashes={name:publish(src,durable/name) for name,src in files.items()};result=dict(sequence=seq,split=split,context_sha256=context['sha256'],stats=stats,sha256=hashes,archive_bytes=archive.stat().st_size,finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));write(receipt,result);write(D/'dataset-build/receipts'/f'{stem}.json',result);shutil.rmtree(scratch);return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--scratch',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--limit',type=int);args=p.parse_args()
 cfg=json.loads((ROOT/'configs/scaled_data_proposal.json').read_text());seqs=[s+'/'+n for s,names in cfg['sequences'].items() for n in names];export=ROOT/'metadata/scaled/final-box-annotations';bases=json.loads((export/'cuboids.json').read_text())['sequences'];anns={s:json.loads((export/'annotations'/f"{s.replace('/','-')}.json").read_text()) for s in seqs}
 dark=json.loads((ROOT/'configs/dark_frame_exclusions.json').read_text());dark['sequences'].update(json.loads((ROOT/'configs/scaled_dark_frame_exclusions.json').read_text())['sequences'])
 pilot=json.loads((ROOT/'metadata/scaled/preserved_validation.json').read_text());pilot_frames=collections.defaultdict(set)
 for r in pilot['samples']:pilot_frames[r['sequence']].add(r['source_frame'])
 context=dict(proposal=cfg,bases=bases,annotations=anns,dark=dark,meta=json.loads((ROOT/'metadata/scaled/calibration.json').read_text()),inventory={r['sequence']:r for r in json.loads((ROOT/'metadata/scaled/inventory.json').read_text())},pilot_frames={s:sorted(v) for s,v in pilot_frames.items()})
 context['sha256']=hashlib.sha256(json.dumps(context,sort_keys=True,separators=(',',':')).encode()).hexdigest();Path(args.output).mkdir(parents=True,exist_ok=True);Path(args.scratch).mkdir(parents=True,exist_ok=True);write(Path(args.output)/'context.json',context);write(D/'dataset-build/context.json',context)
 if args.limit:seqs=seqs[:args.limit]
 state=D/'dataset-build/status.json';results=[]
 # Processes avoid shared torch/geometry state; only four source archives staged at once.
 with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
  jobs={pool.submit(worker,s,args,context):s for s in seqs}
  for job in concurrent.futures.as_completed(jobs):
   s=jobs[job]
   try:r=job.result()
   except Exception as e:write(state,dict(status='failed',sequence=s,error=repr(e),completed=len(results),total=len(seqs)));raise
   results.append(r);write(state,dict(status='materializing' if len(results)<len(seqs) else 'sequence shards complete; global validation pending',completed=len(results),total=len(seqs),crops=sum(r['stats']['kept_crops'] for r in results),last_sequence=s));print('COMPLETE',s,r['stats'],len(results),'/',len(seqs),flush=True)
if __name__=='__main__':main()
