"""Compare materialized labels against NumPy ray tests, including triangulated boxes."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tools/scaled_data'),str(ROOT/'tools/data_audit'),str(ROOT)]
from prepare_dataset import module,prep,geom,DATA,write
from body_geometry import decode_body

def check(root,seq,ctx):
 sr=root/'sequences'/seq.replace('/','-');plan=json.loads((sr/'selection.json').read_text());rows=plan['records'];m=ctx['meta'][seq.split('/')[0]];ids=np.array(plan['vertex_ids']);subject,name=seq.split('/')
 with np.load(sr/'geometry.npz') as z:g={k:z[k].copy() for k in z.files}
 with np.load(sr/'labels.npz') as z:labels={k:z[k].copy() for k in z.files}
 choices=[len(rows)//2,next((i for i,r in enumerate(rows) if r.get('partially_clipped')),0),int(np.argmax(labels['box_occluded'].sum(1)))]
 bodycache={};ov,of=prep.load_obj(DATA/'meta/object_vtemplates'/name.split('_')[0]/'mesh.obj');top=np.asarray(json.load(open(DATA/'meta/object_vtemplates'/name.split('_')[0]/'parts.json')))==0;op=np.load(DATA/f'raw_seqs/{seq}.object.npy');count=0
 for j in sorted(set(choices)):
  r=rows[j];i=r['geometry_index'];f=r['source_frame'];gt=r['gt_row'];c=r['camera'];side=r['side'];e=np.array(m['world2cam'][c-1]);transform=lambda v:v@e[:3,:3].T+e[:3,3]
  if gt not in bodycache:bodycache[gt]=decode_body(DATA,subject,name,[gt],Path(__import__('os').environ.get('SMPLX_ROOT', '/home/clay4d/clay4d/third_party/mamma/data/body_models/smplx_locked_head')),Path(__import__('os').environ.get('MANO_SMPLX_MAPPING', '/home/clay4d/clay4d/scripts/arctic/resources/mano_smplx_vertex_ids.json')))
  body,bf=bodycache[gt];points=transform(g[side][i,ids]);obj=ov.copy();p=op[gt];obj[top]=Rotation.from_rotvec([0,0,-p[0]]).apply(obj[top]);obj=Rotation.from_rotvec(p[1:4]).apply(obj)+p[4:]/1000
  tri=[transform(g[s][i])[g[s+'_faces']] for s in ['left','right']]+[transform(body[0])[bf],transform(obj)[of]]
  visible=np.logical_and.reduce([prep.visibility(points,t) for t in tri]);box=geom.box_at_frame(ctx['bases'][seq],ctx['annotations'][seq],f)
  # Generate a closed box independently from dimensions and rigid transform.
  from scipy.spatial import ConvexHull
  from itertools import product
  local=np.array(list(product([-1,1],repeat=3)))*np.array(box['dimensions'])/2
  corners=local@np.array(box['rotation']).T+np.array(box['center']);faces=ConvexHull(corners).simplices;boxhidden=~prep.visibility(points,transform(corners)[faces]);np.testing.assert_array_equal(boxhidden,labels['box_occluded'][j]);visible&=~boxhidden;visible&=labels['in_image'][j];np.testing.assert_array_equal(visible,labels['visible'][j]);count+=len(ids)
 return dict(sequence=seq,landmarks_compared=count,samples=len(set(choices)))

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--available-only',action='store_true');a=p.parse_args();__import__('torch').set_num_threads(2);ctx=json.loads((a.dataset/'context.json').read_text());seqs=['s01/box_grab_01','s01/box_use_02','s02/notebook_use_01','s04/ketchup_grab_01','s06/laptop_use_01_retake','s08/waffleiron_use_04','s10/phone_use_01_retake','s05/mixer_use_01'];results=[]
 for s in seqs:
  if not (a.dataset/'receipts'/f"{s.replace('/','-')}.json").exists():
   if a.available_only:continue
   raise ValueError('Sequence incomplete '+s)
  r=check(a.dataset,s,ctx);results.append(r);print(r,flush=True)
 report=dict(status='passed',scope='NumPy ray tests per occluder; custom box independently triangulated from dimensions/pose',sequences=results,landmarks_compared=sum(r['landmarks_compared'] for r in results),context_sha256=ctx['sha256']);write(ROOT/'outputs/scaled-data/dataset-build/visibility-check.json',report)
 if not a.available_only:write(a.dataset/'visibility_check.json',report)
if __name__=='__main__':main()
