"""Materialize the pilot: native-resolution crops, combined visibility, split manifests.

Resume is per-sequence labels and per-image crops. No training is launched.
"""
import argparse,collections,hashlib,importlib.util,io,json,os,sys,time,zipfile,threading,shutil
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from body_geometry import decode_body
from fast_visibility import visibility
from support_filter import project
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
spec_t=importlib.util.spec_from_file_location('temporal_geometry',ROOT/'tools/box_timeline/geometry.py');temporal=importlib.util.module_from_spec(spec_t);spec_t.loader.exec_module(temporal);box_at_frame=temporal.box_at_frame
spec_b=importlib.util.spec_from_file_location('box_geometry',ROOT/'tools/box_cuboids/geometry.py');box_geometry=importlib.util.module_from_spec(spec_b);spec_b.loader.exec_module(box_geometry);occludes_landmarks=box_geometry.occludes_landmarks
spec=importlib.util.spec_from_file_location('arctic_prepare',ROOT/'tools/arctic_viewer/prepare.py');prep=importlib.util.module_from_spec(spec);spec.loader.exec_module(prep)
DATA=Path(__import__('os').environ.get('ARCTIC_DATA_ROOT', '/mnt/nas/clay4d/arctic/arctic_data/data'))
MODEL=Path(__import__('os').environ.get('SMPLX_ROOT', '/home/clay4d/clay4d/third_party/mamma/data/body_models/smplx_locked_head'))
MAPPING=Path(__import__('os').environ.get('MANO_SMPLX_MAPPING', '/home/clay4d/clay4d/scripts/arctic/resources/mano_smplx_vertex_ids.json'))


def atomic_json(path,data):
 tmp=path.with_suffix(path.suffix+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n');tmp.replace(path)


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--plan',type=Path,default=Path('/dev/shm/mamma-pilot-build/selection.json'))
 p.add_argument('--output',type=Path,default=Path('/mnt/nas/clay4d/arctic/experiments/mamma-hands-pilot-v1'))
 p.add_argument('--stage',choices=['labels','images','finalize','all'],default='all')
 p.add_argument('--workers',type=int,default=8)
 p.add_argument('--wait-for-archives',action='store_true')
 p.add_argument('--remote-images-only',action='store_true',help='Fetch selected native JPEGs by verified ZIP ranges without NAS image lookups')
 p.add_argument('--archive-scratch',type=Path,help='Copy one source ZIP at a time to fast scratch before extracting selected crops')
 args=p.parse_args();__import__('torch').set_num_threads(2);out=args.output;out.mkdir(parents=True,exist_ok=True);(out/'labels').mkdir(exist_ok=True)
 plan=json.load(open(args.plan));records=plan['records'];meta=json.load(open(DATA/'meta/misc.json'));ids=np.asarray(plan['vertex_ids']);groups=collections.defaultdict(list)
 dark_policy=plan.get('dark_frame_policy',json.load(open(ROOT/'configs/dark_frame_exclusions.json')))['sequences']
 for r in records:
  policy=dark_policy.get(r['sequence'])
  if policy is None or r['source_frame']<policy['min_source_frame']:
   raise ValueError(f"Opening exposure not approved for {r['sequence']} source image {r['source_frame']}; apply configs/dark_frame_exclusions.json before building any split")
  groups[r['sequence']].append(r)
 is_v2=plan.get('version',1)>=2
 if is_v2: bases=json.load(open(args.plan.parent/'cuboids.json'))['sequences']
 visibility_description=plan.get('visibility','both hands + object + body; 1mm tolerance')
 plan_hash=hashlib.sha256(args.plan.read_bytes()).hexdigest()
 if (out/'build.json').exists():
  assert json.load(open(out/'build.json'))['selection_sha256']==plan_hash,'Selection changed: use a new output directory'
 else:atomic_json(out/'build.json',dict(status='building',selection_sha256=plan_hash,visibility=visibility_description,crop_padding=2,image_size=256,model_root=str(MODEL),paper_policy='ignore small paper pieces per user',support_policy=plan.get('background_policy','legacy inflated support-volume filter')))
 atomic_json(out/'selection.json',plan)
 if args.stage in ['labels','all']:
  for seq,rows in groups.items():
   subject,name=seq.split('/');stem=seq.replace('/','-');dest=out/'labels'/f'{stem}.npz'
   if dest.exists():continue
   geometry_root=args.plan.parent/'geometry' if (args.plan.parent/'geometry').is_dir() else args.plan.parent
   geom=np.load(geometry_root/f'{seq}.npz');frames=geom['frames'];m=meta[subject];hands={s:geom[s] for s in ['left','right']};hf={s:geom[s+'_faces'] for s in hands};offset=int(m['ioi_offset'])
   # Decode in small batches to keep temporary SMPL-X skinning tensors bounded.
   bodies=[]
   for start in range(0,len(frames),16):
    body,bf=decode_body(DATA,subject,name,frames[start:start+16]-offset,MODEL,MAPPING);bodies.append(body)
   bodies=np.concatenate(bodies)
   objdir=DATA/'meta/object_vtemplates'/name.split('_')[0];ov,of=prep.load_obj(objdir/'mesh.obj');top=np.asarray(json.load(open(objdir/'parts.json')))==0;op=np.load(DATA/f'raw_seqs/{seq}.object.npy')[frames-offset]
   if is_v2:
    ann=json.load(open(args.plan.parent/'box_annotations'/f'{stem}.json'));boxes=[box_at_frame(bases[seq],ann,int(f)) for f in frames];assert all(b['supported'] for b in boxes)
   targets={};byfc=collections.defaultdict(list)
   for j,r in enumerate(rows):byfc[(r['geometry_index'],r['camera'])].append((j,r))
   xy=np.zeros((len(rows),64,2),np.float32);vis=np.zeros((len(rows),64),bool);in_image=np.zeros_like(vis);world=np.zeros((len(rows),64,3),np.float32)
   box_occ=np.zeros_like(vis)
   for (i,c),items in byfc.items():
    ext=np.asarray(m['world2cam'][c-1]);K=np.asarray(m['intris_mat'][c-1]);transform=lambda v:v@ext[:3,:3].T+ext[:3,3]
    hc={s:transform(v[i]) for s,v in hands.items()};obj=ov.copy();obj[top]=Rotation.from_rotvec([0,0,-op[i,0]]).apply(obj[top]);obj=Rotation.from_rotvec(op[i,1:4]).apply(obj)+op[i,4:]/1000
    triangles=np.concatenate([hc[s][hf[s]] for s in hands]+[transform(obj)[of],transform(bodies[i])[bf]])
    for j,r in items:
     s=r['side'];points=hc[s][ids];uv=points@K.T;uv=uv[:,:2]/uv[:,2:];x,y,size,_=r['crop_box'];xy[j]=(uv-[x,y])*256/size;vis[j]=visibility(points,triangles);w,h=m['image_size'][c];in_image[j]=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h);world[j]=hands[s][i,ids]
     if is_v2:
      camera=-ext[:3,:3].T@ext[:3,3];box_occ[j]=occludes_landmarks(world[j],camera,boxes[i]);vis[j]&=~box_occ[j]
   assert np.isfinite(xy).all() and (in_image.any(axis=1).all() if plan.get('retain_partially_clipped_hands') else in_image.all())
   vis &= in_image
   tmp=dest.with_suffix('.tmp')
   with tmp.open('wb') as file:np.savez_compressed(file,xy=xy,visible=vis,in_image=in_image,xyz_world=world,box_occluded=box_occ)
   tmp.replace(dest)
   print('LABELS',seq,len(rows),'visible',round(float(vis.mean()),3),flush=True)
 if args.stage in ['images','all']:
  tasks=[]
  for seq,rows in groups.items():
   byfc=collections.defaultdict(list)
   for r in rows:byfc[(r['source_frame'],r['camera'])].append(r)
   items=None
   pending=[]
   for (f,c),handrows in byfc.items():
    for r in handrows:
     r['image']=f"crops/{seq}/{f:05d}_{c}_{r['side']}.jpg"
    if not all((out/r['image']).exists() for r in handrows):pending.append((f,c,handrows))
   if not pending:continue
   # Prefer originals already downloaded; never crop resized audit previews.
   archive=Path(__import__('os').environ.get('ARCTIC_IMAGE_ARCHIVES', '/mnt/nas/clay4d/arctic/downloads/images'))/(seq+'.zip')
   if args.wait_for_archives and not args.remote_images_only:
    while not archive.exists() and not any((r/'images'/seq/'1'/f'{pending[0][0]:05d}.jpg').exists() for r in [DATA,Path('/mnt/nas/sminami/arctic/arctic_data/data')]):
     print('WAITING FOR ARCHIVE',seq,flush=True);time.sleep(30)
   if not args.remote_images_only and archive.exists() and args.archive_scratch:
    args.archive_scratch.mkdir(parents=True,exist_ok=True);cached=args.archive_scratch/'source.zip';print('STAGING ARCHIVE',seq,flush=True);shutil.copyfile(archive,cached);archive=cached
   use_archive=not args.remote_images_only and archive.exists()
   local_roots=[] if use_archive or args.remote_images_only else [r for r in [DATA,Path('/mnt/nas/sminami/arctic/arctic_data/data')] if (r/'images'/seq).is_dir()]
   threadlocal=threading.local()
   if use_archive:
    with zipfile.ZipFile(archive) as z: names={(int(parts[-2]),int(Path(parts[-1]).stem)):n for n in z.namelist() if n.endswith('.jpg') and len(parts:=n.split('/'))>=2 and parts[-2].isdigit() and Path(parts[-1]).stem.isdigit()}
   items=None
   if not use_archive and not local_roots:
    from fetch_audit import directory,fetch_raw
    items=directory(seq)
   def crop_one(task):
    f,c,handrows=task
    local=None
    for root in local_roots:
     candidate=root/'images'/seq/str(c)/f'{f:05d}.jpg'
     if candidate.is_file():local=candidate;break
    if local: source=local
    elif use_archive:
     if not hasattr(threadlocal,'archive'):threadlocal.archive=zipfile.ZipFile(archive)
     source=io.BytesIO(threadlocal.archive.read(names[(c,f)]))
    else:
     from fetch_audit import directory,fetch_raw
     source=io.BytesIO(fetch_raw(seq,c,f,items if items is not None else directory(seq)))
    im=Image.open(source).convert('RGB')
    expected=tuple(meta[seq.split('/')[0]]['image_size'][c])
    if im.size!=expected:raise ValueError(f'Expected native {expected}, got {im.size}: {seq} {f} {c}')
    for r in handrows:
     dest=out/r['image'];dest.parent.mkdir(parents=True,exist_ok=True);x,y,w,h=r['crop_box'];crop=im.transform((256,256),Image.Transform.EXTENT,(x,y,x+w,y+h),Image.Resampling.BICUBIC)
     tmp=dest.with_suffix('.tmp');crop.save(tmp,format='JPEG',quality=95);tmp.replace(dest)
    return len(handrows)
   done=0;t0=time.time()
   with ThreadPoolExecutor(max_workers=args.workers) as pool:
    jobs=[pool.submit(crop_one,t) for t in pending]
    for job in as_completed(jobs):
     done+=job.result()
     if done%100<2:print('IMAGES',seq,done,'/',len(rows),'elapsed',round(time.time()-t0),flush=True)
   if args.archive_scratch and archive.parent==args.archive_scratch:archive.unlink()
   print('IMAGES COMPLETE',seq,len(rows),flush=True)
 if args.stage in ['finalize','all']:
  for split in ['train','validation']:
   if not any(r['split']==split for r in records):continue
   samples=[];allxy=[];allvis=[];allinside=[];allworld=[]
   for seq,rows in groups.items():
    if rows[0]['split']!=split:continue
    a=np.load(out/'labels'/f"{seq.replace('/','-')}.npz")
    def checked_record(row):
     r=dict(row);r.pop('geometry_index');r['image']=f"crops/{seq}/{r['source_frame']:05d}_{r['camera']}_{r['side']}.jpg";dest=out/r['image']
     encoded=dest.read_bytes()
     with Image.open(io.BytesIO(encoded)) as im:
      im.load();assert im.size==(256,256)
     r['sha256']=hashlib.sha256(encoded).hexdigest();return r
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
     samples.extend(pool.map(checked_record,rows))
    print('CHECKED',seq,len(rows),flush=True)
    allxy.append(a['xy']);allvis.append(a['visible']);allinside.append(a['in_image']);allworld.append(a['xyz_world'])
   xy=np.concatenate(allxy);visible=np.concatenate(allvis);inside=np.concatenate(allinside);world=np.concatenate(allworld)
   assert len(samples)==len(xy) and np.isfinite(xy).all() and (inside.any(axis=1).all() if plan.get('retain_partially_clipped_hands') else inside.all())
   assert len({(r['sequence'],r['source_frame'],r['camera'],r['side']) for r in samples})==len(samples)
   subjects={r['sequence'].split('/')[0] for r in samples};objects={r['object'] for r in samples}
   assert (subjects<=set(plan.get('train_subjects',['s01','s02','s04','s07'])) and 'mixer' not in objects) if split=='train' else subjects=={'s05'}
   np.savez_compressed(out/f'{split}_targets.npz',crop_xy=xy,visible=visible,in_image=inside,xyz_world=world)
   atomic_json(out/f'{split}_manifest.json',dict(format='mamma_hands_pilot_v1',split=split,vertex_ids=ids.tolist(),targets=f'{split}_targets.npz',samples=samples,selection_sha256=plan_hash,crop_padding=2,image_size=256,canonicalization='Stored unmirrored; flip left image and x -> 255-x in loader',visibility=visibility_description))
   print('FINALIZED',split,len(samples),flush=True)
  info=json.load(open(out/'build.json'));info['status']='materialized';info['counts']={split:sum(r['split']==split for r in records) for split in ['train','validation']};atomic_json(out/'build.json',info)


if __name__=='__main__':main()
