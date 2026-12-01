"""Evaluate a reviewed sequence's interval box at a source-image frame.

Frames use ARCTIC source image numbering, not GT row indices. The caller must
check `supported` before treating interpolated geometry as verified visibility.
"""
import numpy as np

def box_at_frame(base, annotation, frame):
    if not annotation['first'] <= frame <= annotation['last']:
        raise ValueError('Source frame outside annotated sequence')
    keys = annotation['keyframes']
    after = next((i for i,k in enumerate(keys) if k['frame'] >= frame), len(keys)-1)
    before = max(0, after-1)
    a,b = keys[before],keys[after]
    alpha = 0 if a['frame']==b['frame'] else np.clip((frame-a['frame'])/(b['frame']-a['frame']),0,1)
    p = (1-alpha)*np.array(a['parameters']) + alpha*np.array(b['parameters'])
    ca,sa = np.cos(p[2]),np.sin(p[2])
    z = np.array([[ca,-sa,0],[sa,ca,0],[0,0,1]])
    original = np.array(base['rotation'])
    rotation = original @ z
    center = np.array(base['center']) + original @ np.r_[p[:2],0]
    local = (np.array(base['corners'])-base['center']) @ original
    corners = local @ rotation.T + center
    supported = not any(f['kind']=='uncertain' and f['start']<=frame<=f['end'] for f in annotation['flags'])
    return dict(center=center.tolist(),rotation=rotation.tolist(),dimensions=base['dimensions'],corners=corners.tolist(),source_frame=frame,supported=supported)
