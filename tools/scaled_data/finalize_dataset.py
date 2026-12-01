"""Validate every scaled target, index crop shards and publish training manifests."""
import argparse,collections,hashlib,io,json,os,sys,tarfile,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'tools/scaled_data'),str(ROOT/'tools/data_audit')]
from prepare_dataset import write,publish,sha,module,DATA,geom,prep

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--scratch',type=Path,required=True);p.add_argument('--allow-partial',action='store_true');a=p.parse_args();a.scratch.mkdir(parents=True,exist_ok=True)
 ctx=json.loads((a.dataset/'context.json').read_text());cfg=ctx['proposal'];seqs=[s+'/'+n for s,names in cfg['sequences'].items() for n in names];ids=np.array(__import__('mamma_hands.landmarks',fromlist=['MANO_FINGERTIP_FPS_128']).MANO_FINGERTIP_FPS_128[:64]);by_split=collections.defaultdict(list);arrays=collections.defaultdict(lambda:collections.defaultdict(list));allident=set();report=dict(status='validating',sequences=0,counts={},partial_hand_crops=0,masked_landmarks=0,max_projection_error_px=0.,independent_visibility_landmarks=0,context_sha256=ctx['sha256']);galleries=[];pilot_ids=set()
 pilot=json.loads((ROOT/'metadata/scaled/preserved_validation.json').read_text())
 for r in pilot['samples']:pilot_ids.add((r['sequence'],r['source_frame'],r['camera'],r['side']))
 for seq in seqs:
  stem=seq.replace('/','-');receipt=a.dataset/'receipts'/f'{stem}.json'
  if not receipt.exists():
   if a.allow_partial:continue
   raise ValueError('Unfinished sequence '+seq)
  rc=json.loads(receipt.read_text());assert rc['context_sha256']==ctx['sha256'];sr=a.dataset/'sequences'/stem
  manifest=json.loads((sr/'manifest.json').read_text());selection=json.loads((sr/'selection.json').read_text());rows=manifest['samples'];split=manifest['split'];sm=ctx['meta'][seq.split('/')[0]];policy=ctx['dark']['sequences'][seq]
  with np.load(sr/'targets.npz') as z:targets={k:z[k].copy() for k in z.files}
  with np.load(sr/'geometry.npz') as z:g={k:z[k].copy() for k in z.files}
  with np.load(sr/'labels.npz') as z:boxocc=z['box_occluded'].copy()
  assert len(rows)==len(targets['crop_xy'])==rc['stats']['kept_crops'];assert not (targets['visible']&boxocc).any();assert not (targets['visible']&~targets['in_image']).any();assert targets['in_image'].any(axis=1).all()
  # Batched independent projection and image-boundary checks against stored world targets.
  for c in range(1,9):
   ix=np.array([i for i,r in enumerate(rows) if r['camera']==c],dtype=int)
   if not len(ix):continue
   e=np.array(sm['world2cam'][c-1]);K=np.array(sm['intris_mat'][c-1]);v=targets['xyz_world'][ix]@e[:3,:3].T+e[:3,3];q=v@K.T;uv=q[...,:2]/q[...,2:];boxes=np.array([rows[i]['crop_box'] for i in ix]);expected=(uv-boxes[:,None,:2])*256/boxes[:,None,2:3];error=float(abs(expected-targets['crop_xy'][ix]).max());assert error<.01,(seq,error);report['max_projection_error_px']=max(report['max_projection_error_px'],error);w,h=sm['image_size'][c];inside=(uv[...,0]>=0)&(uv[...,0]<w)&(uv[...,1]>=0)&(uv[...,1]<h);np.testing.assert_array_equal(inside,targets['in_image'][ix])
  selected=selection['records'];assert len(selected)==len(rows)
  for i,r in enumerate(rows):
   identity=(seq,r['source_frame'],r['camera'],r['side']);assert identity not in allident;allident.add(identity);assert r['source_frame']>=policy['min_source_frame'];assert r['gt_row']==r['source_frame']-sm['ioi_offset'];index=selected[i]['geometry_index'];assert g['frames'][index]==r['source_frame'];np.testing.assert_allclose(g[r['side']][index,ids],targets['xyz_world'][i],atol=1e-6,rtol=0);assert geom.box_at_frame(ctx['bases'][seq],ctx['annotations'][seq],r['source_frame'])['supported']
  archive=a.dataset/'shards'/f'{stem}.tar';members={}
  with tarfile.open(archive,'r:') as tar:
   for member in tar:
    if member.isfile():members[member.name]=(member.offset_data,member.size)
  assert len(members)==len(rows)
  for r in rows:r.update(crop_archive=str(archive.relative_to(a.dataset)),image_offset=members[r['image']][0],image_bytes=members[r['image']][1])
  # Images were decoded and hashed before the archive's readback verification.
  # Decode a partial-hand crop (if present) for the review gallery from the final shard.
  sample=next((i for i,r in enumerate(rows) if r.get('partially_clipped')),len(rows)//2)
  r=rows[sample]
  with archive.open('rb') as f:f.seek(r['image_offset']);raw=f.read(r['image_bytes'])
  assert hashlib.sha256(raw).hexdigest()==r['sha256']
  im=Image.open(io.BytesIO(raw)).convert('RGB');draw=ImageDraw.Draw(im)
  for point,vis,inside in zip(targets['crop_xy'][sample],targets['visible'][sample],targets['in_image'][sample]):
   if inside:
    x,y=point;draw.ellipse((x-2,y-2,x+2,y+2),fill='#00ff80' if vis else '#ff5555')
  gal=ROOT/'outputs/scaled-data/dataset-build/gallery';gal.mkdir(parents=True,exist_ok=True);im.save(gal/f'{stem}.jpg');galleries.append(dict(sequence=seq,source_frame=r['source_frame'],camera=r['camera'],side=r['side'],partial=r.get('partially_clipped',False)))
  by_split[split]+=rows
  for k,v in targets.items():arrays[split][k].append(v)
  report['partial_hand_crops']+=sum(r.get('partially_clipped',False) for r in rows);report['masked_landmarks']+=int((~targets['in_image']).sum());report['sequences']+=1
  print('VALIDATED',seq,len(rows),flush=True)
 assert 's01/capsulemachine_use_01' not in {x[0] for x in allident}
 if not a.allow_partial:assert pilot_ids<=allident,('Lost pilot validation identities',len(pilot_ids-allident));assert report['sequences']==len(seqs)
 for split,rows in by_split.items():
  subjects={r['sequence'].split('/')[0] for r in rows};objects={r['object'] for r in rows}
  assert subjects<=set(cfg['train_subjects']) and 'mixer' not in objects if split=='train' else subjects=={'s05'}
  if not a.allow_partial:
   assert subjects==(set(cfg['train_subjects']) if split=='train' else {'s05'})
   assert objects==(set(cfg['train_objects']) if split=='train' else set(cfg['train_objects'])|set(cfg['heldout_objects']))
   assert {r['camera'] for r in rows}==set(range(1,9))
  merged={k:np.concatenate(v) for k,v in arrays[split].items()};np.savez_compressed(a.scratch/f'{split}_targets.npz',**merged)
  manifest=dict(format='mamma_hands_pilot_v1',split=split,vertex_ids=ids.tolist(),targets=f'{split}_targets.npz',samples=rows,context_sha256=ctx['sha256'],crop_padding=2,image_size=256,canonicalization='Stored unmirrored; flip left image and x -> 255-x in loader',retain_partially_clipped_hands=True,visibility='both hands + non-hand SMPL-X body + articulated object + reviewed box; out-of-image masked')
  write(a.scratch/f'{split}_manifest.json',manifest);report['counts'][split]=len(rows)
  if split=='validation':
   subset_indices=[i for i,r in enumerate(rows) if (r['sequence'],r['source_frame'],r['camera'],r['side']) in pilot_ids]
   subset=dict(manifest,targets='pilot_validation_targets.npz',samples=[rows[i] for i in subset_indices],subset='Original pilot validation crop identities')
   np.savez_compressed(a.scratch/'pilot_validation_targets.npz',**{k:v[subset_indices] for k,v in merged.items()})
   write(a.scratch/'pilot_validation_manifest.json',subset)
   write(a.scratch/'pilot_validation_indices.json',subset_indices)
  report.setdefault('by_subject',{})[split]=dict(collections.Counter(r['sequence'].split('/')[0] for r in rows))
  report.setdefault('by_object',{})[split]=dict(collections.Counter(r['object'] for r in rows))
  report.setdefault('visibility_fraction_in_image',{})[split]=float(merged['visible'].sum()/merged['in_image'].sum())
  values,counts=np.unique(merged['in_image'].sum(1),return_counts=True)
  report.setdefault('in_image_landmark_count_histogram',{})[split]={str(int(k)):int(v) for k,v in zip(values,counts)}
 report.update(status='partial validation' if a.allow_partial else 'passed',pilot_validation_identities_preserved=len(pilot_ids&allident),image_validation='Every JPEG decoded and SHA256 hashed before per-sequence TAR readback checksum verification; target projections and image masks checked for every sample',training_started=False)
 write(a.scratch/'validation_report.json',report);write(ROOT/'outputs/scaled-data/dataset-build/gallery/index.json',galleries)
 if not a.allow_partial:
  source_paths=list((ROOT/'tools/scaled_data').glob('*.py'))+[ROOT/'tools/data_audit/build_pilot.py',ROOT/'tools/data_audit/fast_visibility.py',ROOT/'tools/data_audit/visibility.cpp',ROOT/'tools/data_audit/body_geometry.py',ROOT/'mamma_hands/dataset.py',ROOT/'docs/scaled-data-preparation.md']
  with tarfile.open(a.scratch/'preparation_sources.tar','w') as bundle:
   for path in source_paths:bundle.add(path,arcname=str(path.relative_to(ROOT)))
  write(a.scratch/'preparation_sources.json',{str(p.relative_to(ROOT)):sha(p) for p in source_paths})
  visibility=json.loads((a.dataset/'visibility_check.json').read_text());assert visibility['status']=='passed' and visibility['context_sha256']==ctx['sha256']
  report['independent_visibility_landmarks']=visibility['landmarks_compared'];write(a.scratch/'validation_report.json',report)
  for path in a.scratch.glob('*'):
   if path.is_file():publish(path,a.dataset/path.name)
  write(a.dataset/'build.json',dict(status='materialized and validated',counts=report['counts'],context_sha256=ctx['sha256'],training_started=False));write(ROOT/'outputs/scaled-data/dataset-build/final-report.json',report)
 print(json.dumps(report),flush=True)
if __name__=='__main__':main()
