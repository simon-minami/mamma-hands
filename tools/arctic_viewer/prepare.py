"""Build a small synchronized ARCTIC hand-target viewer dataset (no augmentation)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'landmark_viewer'))
from prepare import ModelUnpickler, sample_fps


def visibility(points, triangles, tolerance=.001):
    """Exact camera rays, two-sided triangles; occluders >1 mm ahead hide a point.

    Ray direction is the target itself, so its ray parameter is 1. Chunking
    bounds memory. No backface test: silhouettes and mesh seams are retained.
    """
    result = np.ones(len(points), dtype=bool)
    for start in range(0, len(triangles), 1024):
        tri = triangles[start:start+1024]
        a, e1, e2 = tri[:, 0], tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]
        p = np.cross(points[:, None], e2[None])
        det = (e1[None]*p).sum(-1)
        good = np.abs(det)>1e-12
        inv = np.divide(1., det, out=np.zeros_like(det), where=good)
        u = (-a[None]*p).sum(-1)*inv
        q = np.cross(-a, e1)
        v = (points[:, None]*q[None]).sum(-1)*inv
        t = (e2*q).sum(-1)[None]*inv
        margin = tolerance / np.maximum(np.linalg.norm(points, axis=-1), 1e-9)
        hit = good & (u>=-1e-7) & (v>=-1e-7) & (u+v<=1+1e-7) & (t>0) & (t<1-margin[:, None])
        result &= ~hit.any(axis=1)
    return result


def decode_hands(raw, model_dir, frames):
    import torch
    import smplx
    from smplx.utils import Struct
    torch.set_num_threads(2)
    meshes, faces = {}, {}
    for side in ('left', 'right'):
        path = model_dir / f'MANO_{side.upper()}.pkl'
        with path.open('rb') as f:
            model_data = ModelUnpickler(f, encoding='latin1').load()
        def array(value):
            if hasattr(value, 'idxs'):
                return array(value.a).reshape(-1)[value.idxs].reshape(value.preferred_shape)
            if hasattr(value, 'x'): return np.asarray(value.x)
            return np.asarray(value)
        model_data['shapedirs'] = array(model_data['shapedirs'])
        model = smplx.MANO(str(path), data_struct=Struct(**model_data),
                           is_rhand=side=='right', use_pca=False, flat_hand_mean=False)
        a = raw[side]
        kwargs = {dst: torch.as_tensor(a[src][frames], dtype=torch.float32)
                  for src, dst in [('rot','global_orient'),('pose','hand_pose'),('trans','transl')]}
        kwargs['betas'] = torch.as_tensor(a['shape'], dtype=torch.float32).reshape(1,10).expand(len(frames),-1)
        with torch.no_grad():
            meshes[side] = model(**kwargs).vertices.numpy().astype(float)
        faces[side] = model.faces
    return meshes, faces


def load_obj(path):
    vertices, faces = [], []
    for line in path.read_text().splitlines():
        a = line.split()
        if not a: continue
        if a[0]=='v': vertices.append([float(x) for x in a[1:4]])
        if a[0]=='f':
            ids=[int(x.split('/')[0])-1 for x in a[1:]]
            faces.extend([[ids[0],ids[i],ids[i+1]] for i in range(1,len(ids)-1)])
    return np.asarray(vertices)/1000, np.asarray(faces)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=Path(__import__('os').environ.get('ARCTIC_DATA_ROOT', '/mnt/nas/clay4d/arctic/arctic_data/data')))
    p.add_argument('--subject',default='s01')
    p.add_argument('--sequence',default='notebook_use_01')
    p.add_argument('--image-root',type=Path,help='Root containing s01/notebook_use_01/1/*.jpg, full-resolution images')
    p.add_argument('--mano',type=Path,default=Path(__import__('os').environ.get('MANO_ROOT', '/home/clay4d/models/hand-baselines/hamer/_DATA/data/mano')))
    p.add_argument('--output',type=Path,default=Path(__file__).parent/'dist/data')
    p.add_argument('--frames',type=int,default=16)
    p.add_argument('--gt-frames',type=int,nargs='+',help='Explicit GT rows; overrides uniform sampling')
    p.add_argument('--start',type=int,default=45)
    p.add_argument('--stop',type=int,default=579,help='Inclusive last GT frame')
    p.add_argument('--allow-missing-images',action='store_true',help='Explicit geometry-only preview, NOT a ready training dataset')
    args=p.parse_args()
    root=args.data_root; image_root=args.image_root or root/'images'; subject=args.subject; sequence=args.sequence
    if not sequence.startswith('notebook_'): p.error('This preparer currently supports notebook sequences only')
    raw=np.load(root/f'raw_seqs/{subject}/{sequence}.mano.npy',allow_pickle=True).item()
    count=len(raw['right']['rot']);stop=args.stop if args.stop is not None else count-1
    if args.gt_frames is not None:
        frames=np.asarray(args.gt_frames,dtype=int)
        if len(set(frames))!=len(frames) or np.any(frames<0) or np.any(frames>=count): p.error('Invalid explicit GT rows')
    else:
        if not 0<=args.start<=stop<count or not 1<=args.frames<=stop-args.start+1: p.error('Invalid frame selection')
        frames=np.linspace(args.start,stop,args.frames).round().astype(int)
    meta=json.loads((root/'meta/misc.json').read_text())[subject]; offset=int(meta['ioi_offset'])
    missing=[image_root/subject/sequence/str(cam)/f'{f+offset:05d}.jpg' for f in frames for cam in range(1,9)
             if not (image_root/subject/sequence/str(cam)/f'{f+offset:05d}.jpg').is_file()]
    if missing and not args.allow_missing_images: raise FileNotFoundError(f'{len(missing)} images missing; first: {missing[0]}')
    with (args.mano/'MANO_RIGHT.pkl').open('rb') as f: template=ModelUnpickler(f,encoding='latin1').load()['v_template']
    ids=sample_fps(np.asarray(template),[744,320,443,554,671])
    meshes,faces=decode_hands(raw,args.mano,frames)
    objdir=root/'meta/object_vtemplates/notebook'; ov,of=load_obj(objdir/'mesh.obj')
    # Official ARCTIC: parts.json == 0 is articulated top; rotate about -Z.
    top=np.asarray(json.loads((objdir/'parts.json').read_text()))==0
    op=np.load(root/f'raw_seqs/{subject}/{sequence}.object.npy')[frames]
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    manifest=dict(sequence=f'{subject}/{sequence}',vertex_ids=ids,mano_faces={s:f.tolist() for s,f in faces.items()},frames=[],missing_images=len(missing),
                  visibility='two-sided ray intersections against both MANO meshes and articulated notebook; 1 mm tolerance',
                  crop_padding=1.5,frame_sampling='explicit GT row indices' if args.gt_frames is not None else 'uniform inclusive GT row indices',source_root=str(root),image_root=str(image_root))
    for fi,f in enumerate(frames):
        obj=ov.copy();obj[top]=Rotation.from_rotvec([0,0,-op[fi,0]]).apply(obj[top])
        obj=Rotation.from_rotvec(op[fi,1:4]).apply(obj)+op[fi,4:]/1000
        row=dict(gt_frame=int(f),image_frame=int(f+offset),views=[])
        for cam in range(1,9):
            ext=np.asarray(meta['world2cam'][cam-1]);K=np.asarray(meta['intris_mat'][cam-1])
            transform=lambda v:v@ext[:3,:3].T+ext[:3,3]
            hands={s:transform(meshes[s][fi]) for s in meshes}; objcam=transform(obj)
            triangles=np.concatenate([hands[s][faces[s]] for s in hands]+[objcam[of]])
            width,height=meta['image_size'][cam]
            image_path=image_root/subject/sequence/str(cam)/f'{f+offset:05d}.jpg'
            im=Image.open(image_path).convert('RGB') if image_path.is_file() else None
            if im is not None and im.size!=(width,height): raise ValueError(f'Expected full-resolution {(width,height)}, got {im.size}: {image_path}')
            stem=f'{f:05d}_{cam}';full=None
            if im is not None:
                preview=im.copy();preview.thumbnail((1000,1000));preview.save(output/f'{stem}.jpg',quality=90);full=f'data/{stem}.jpg'
            view=dict(camera=cam,width=width,height=height,image=full,intrinsics=K.tolist())
            for side,verts in hands.items():
                if np.any(verts[:,2]<=0): raise ValueError('Hand behind camera')
                projected=verts@K.T;xy=projected[:,:2]/projected[:,2:];pts=xy[ids]
                center=(xy.min(0)+xy.max(0))/2;size=float(np.ptp(xy,axis=0).max()*1.5)
                corner=center-size/2; crop_xy=(pts-corner)*256/size
                inside=(pts[:,0]>=0)&(pts[:,0]<width)&(pts[:,1]>=0)&(pts[:,1]<height)
                visible=visibility(verts[ids],triangles)
                crop=None
                if im is not None:
                    box=(*corner,*(corner+size))
                    im.transform((256,256),Image.Transform.EXTENT,box,Image.Resampling.BICUBIC).save(output/f'{stem}_{side}.jpg',quality=95)
                    crop=f'data/{stem}_{side}.jpg'
                view[side]=dict(image=crop,xy=pts.tolist(),crop_xy=crop_xy.tolist(),
                                mesh_camera=verts.round(6).tolist(),
                                visible=visible.tolist(),in_image=inside.tolist(),
                                crop_box=[*corner,size,size],xyz_world=meshes[side][fi,ids].tolist())
            row['views'].append(view)
        manifest['frames'].append(row);print(f'Prepared GT frame {f} ({fi+1}/{len(frames)})',flush=True)
    (output/'manifest.json').write_text(json.dumps(manifest,separators=(',',':'),allow_nan=False))
    from export_viewer import export_viewer
    export_viewer(output)
    print(f'Wrote {output}; missing source images: {len(missing)}')


if __name__=='__main__': main()
