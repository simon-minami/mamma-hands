"""Camera geometry and deterministic robust landmark triangulation (world metres)."""
from itertools import combinations
import numpy as np


def undo_crop(coordinates, log_sigma, crop_box, side):
    """Canonical normalized outputs -> original-image pixels and pixel sigma."""
    xy = (np.asarray(coordinates, dtype=float) + 1) * 128
    if side not in ('left', 'right'):
        raise ValueError('Unknown hand side')
    if side == 'left':
        xy[..., 0] = 255 - xy[..., 0]
    x, y, width, height = crop_box
    if width <= 0 or not np.isclose(width, height):
        raise ValueError('Baseline requires a positive square crop')
    valid = np.isfinite(xy).all(-1) & (xy >= 0).all(-1) & (xy < 256).all(-1)
    logs = np.asarray(log_sigma, dtype=float).reshape(xy.shape[:-1])
    with np.errstate(over='ignore', invalid='ignore'):
        sigma = np.exp(logs) * width / 2
    valid &= np.isfinite(sigma) & (sigma > 0)
    return xy * width / 256 + [x, y], sigma, valid


def project(points, intrinsics, extrinsics):
    camera = np.einsum('cij,nj->cni', extrinsics[:, :3, :3], points) + extrinsics[:, None, :3, 3]
    pixels = np.einsum('cij,cnj->cni', intrinsics, camera)
    with np.errstate(divide='ignore', invalid='ignore'):
        xy = pixels[..., :2] / pixels[..., 2:]
    return xy, camera[..., 2]


def triangulate(xy, sigma, weights, valid, intrinsics, extrinsics,
                threshold=4., min_views=3, min_angle_deg=2.):
    """Exhaustive pair hypotheses, consensus, weighted DLT; reject weak geometry.

    Consensus uses uncertainty-normalized pixel error. DLT rows are normalized
    before multiplying by sqrt(visibility)/sigma (not by inverse variance).
    """
    cameras, count = valid.shape
    projections = intrinsics @ extrinsics[:, :3]
    centers = -np.einsum('cji,cj->ci', extrinsics[:, :3, :3], extrinsics[:, :3, 3])
    points = np.full((count, 3), np.nan)
    accepted = np.zeros(count, dtype=bool)
    support = np.zeros((cameras, count), dtype=bool)

    def solve(ids, landmark):
        rows=[]
        for c in ids:
            p=projections[c]; u,v=xy[c,landmark]
            for row in (u*p[2]-p[0], v*p[2]-p[1]):
                rows.append(row/max(np.linalg.norm(row[:3]),1e-12)
                            *np.sqrt(weights[c,landmark])/sigma[c,landmark])
        _,_,vh=np.linalg.svd(rows)
        h=vh[-1]
        return h[:3]/h[3] if abs(h[3])>1e-12 else np.full(3,np.nan)

    def errors(point, landmark):
        uv,z=project(point[None],intrinsics,extrinsics)
        err=np.linalg.norm(uv[:,0]-xy[:,landmark],axis=-1)/sigma[:,landmark]
        err[(z[:,0]<=0)|~valid[:,landmark]|~np.isfinite(err)]=np.inf
        return err

    for i in range(count):
        ids=np.flatnonzero(valid[:,i])
        if len(ids)<min_views: continue
        best=None; best_score=None
        for pair in combinations(ids,2):
            point=solve(pair,i)
            if not np.isfinite(point).all(): continue
            err=errors(point,i); mask=err<=threshold
            score=(int(mask.sum()),-float(np.minimum(err[ids],threshold).sum()))
            if best_score is None or score>best_score: best,best_score=mask,score
        if best is None or best.sum()<min_views: continue
        point=solve(np.flatnonzero(best),i)
        mask=errors(point,i)<=threshold
        if mask.sum()<min_views: continue
        point=solve(np.flatnonzero(mask),i)
        mask=errors(point,i)<=threshold
        if mask.sum()<min_views: continue
        rays=point-centers[mask];rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
        # Anti-parallel rays are also ill-conditioned for depth.
        angles=np.rad2deg(np.arccos(np.clip(np.abs(rays@rays.T),0,1)))
        if angles.max()<min_angle_deg: continue
        points[i]=point;accepted[i]=True;support[:,i]=mask
    return points,accepted,support


def rigid_alignment(source, target):
    """Proper rotation + translation; no free scale."""
    a=source-source.mean(0);b=target-target.mean(0)
    if np.linalg.matrix_rank(a,tol=1e-7)<2 or np.linalg.matrix_rank(b,tol=1e-7)<2:
        raise ValueError('Degenerate palm landmarks for rigid initialization')
    u,_,vt=np.linalg.svd(a.T@b)
    correction=np.eye(3);correction[-1,-1]=np.linalg.det(vt.T@u.T)
    rotation=vt.T@correction@u.T
    return rotation,target.mean(0)-source.mean(0)@rotation.T
