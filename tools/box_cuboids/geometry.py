"""Depth-aware ray tests for the static oriented box fits (world coordinates in metres)."""
import numpy as np

def occludes_landmarks(landmarks, camera_center, cuboid, endpoint_margin=0.001):
    """Return whether the box intersects the camera-to-landmark segment first.

    endpoint_margin is world metres, not a fractional ray parameter.
    The box remains static throughout its sequence by the selected approximation.
    """
    points=np.asarray(landmarks,dtype=float)
    camera=np.asarray(camera_center,dtype=float)
    center=np.asarray(cuboid['center']);rotation=np.asarray(cuboid['rotation'])
    half=np.asarray(cuboid['dimensions'])/2
    origin=(camera-center)@rotation
    directions=(points-camera)@rotation
    parallel=np.abs(directions)<1e-12
    outside=np.any(parallel & ((origin < -half) | (origin > half)),axis=-1)
    safe=np.where(parallel,1.,directions)
    a=(-half-origin)/safe;b=(half-origin)/safe
    near=np.where(parallel,-np.inf,np.minimum(a,b)).max(axis=-1)
    far=np.where(parallel,np.inf,np.maximum(a,b)).min(axis=-1)
    lengths=np.linalg.norm(points-camera,axis=-1)
    end=1-endpoint_margin/np.maximum(lengths,1e-12)
    return (~outside)&(np.maximum(near,0)<np.minimum(far,end))&(lengths>endpoint_margin)
