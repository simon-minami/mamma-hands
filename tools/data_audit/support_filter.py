"""Conservative support-volume filtering of camera-to-hand viewing pyramids."""
import itertools
import cv2
import numpy as np

# World metres, Z up. Envelopes deliberately include clearance around the
# observed table and unannotated support box; visual validation is required.
SUPPORT_ENVELOPES = {
    'table': ([-.40, -.50, 0.0], [.40, .30, .85]),
    'box': ([-.15, -.25, .70], [.20, .10, 1.02]),
}


def project(points, ext, intrinsics):
    camera = np.asarray(points) @ ext[:3, :3].T + ext[:3, 3]
    q = camera @ intrinsics.T
    return q[:, :2] / q[:, 2:], camera


def support_polygons(ext, intrinsics):
    polygons = {}
    for name, (lo, hi) in SUPPORT_ENVELOPES.items():
        corners = np.array(list(itertools.product(*zip(lo, hi))))
        xy, camera = project(corners, ext, intrinsics)
        if np.any(camera[:, 2] <= 0):
            raise ValueError('Support envelope crosses camera plane')
        polygons[name] = cv2.convexHull(xy.astype(np.float32)).reshape(-1, 2)
    return polygons


def exclusion(xy, polygons, margin=8.):
    """Test the entire hand bounding rectangle plus 8 native-image pixels.

    Strict rejection on any projected intersection is conservative, including
    when the support volume is behind the hand. All 778 vertices define bounds.
    """
    lo, hi = xy.min(0) - margin, xy.max(0) + margin
    rectangle = np.array([[lo[0], lo[1]], [hi[0], lo[1]],
                          [hi[0], hi[1]], [lo[0], hi[1]]], dtype=np.float32)
    for name, polygon in polygons.items():
        area, _ = cv2.intersectConvexConvex(rectangle, polygon)
        if area > 0:
            return name
    return None


def exclusion_frustum(xy, camera_vertices, ext, intrinsics, margin=8.):
    """Exact convex SAT between each support box and the hand's viewing pyramid.

    The pyramid encloses every camera-to-hand ray: full projected vertex bounds
    expanded by native pixels, extended to the farthest hand depth + 2 cm.
    Unlike 2D overlap this does not discard a support volume behind the hand.
    """
    lo, hi = xy.min(0)-margin, xy.max(0)+margin
    uv = np.array([[lo[0],lo[1],1],[hi[0],lo[1],1],
                   [hi[0],hi[1],1],[lo[0],hi[1],1]])
    c = -ext[:3,:3].T @ ext[:3,3]
    rays = np.linalg.solve(intrinsics,uv.T).T @ ext[:3,:3]
    far = rays * (camera_vertices[:,2].max()+.02) + c
    pyramid = np.concatenate([c[None],far])
    pairs = [(0,i) for i in range(1,5)]+[(1,2),(2,3),(3,4),(4,1)]
    edges = np.array([pyramid[b]-pyramid[a] for a,b in pairs])
    normals = [np.cross(pyramid[a]-c,pyramid[b]-c) for a,b in [(1,2),(2,3),(3,4),(4,1)]]
    normals.append(np.cross(far[1]-far[0],far[2]-far[0]))
    axes = np.concatenate([np.eye(3),np.array(normals),np.cross(edges[:,None,:],np.eye(3)[None,:,:]).reshape(-1,3)])
    axes=axes[np.linalg.norm(axes,axis=1)>1e-10]
    axes/=np.linalg.norm(axes,axis=1)[:,None]
    projected=pyramid@axes.T;low,high=projected.min(0),projected.max(0)
    for name,(a,b) in SUPPORT_ENVELOPES.items():
        center=(np.array(a)+b)/2;radius=(np.array(b)-a)/2
        middle=center@axes.T;spread=np.abs(axes)@radius
        separated=(high<middle-spread-1e-9)|(low>middle+spread+1e-9)
        if not separated.any():return name
    return None
