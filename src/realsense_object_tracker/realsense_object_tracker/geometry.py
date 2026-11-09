"""Vectorized geometry; centre means robust visible-surface centre, not volume centre."""
import numpy as np
import cv2


def masked_points(depth, mask, k, stride=2, near=0.15, far=3.0, min_points=40, distortion=None):
    v, u = np.nonzero(mask[::stride, ::stride])
    v, u = v * stride, u * stride
    z = depth[v, u]
    valid = np.isfinite(z) & (z >= near) & (z <= far)
    u, v, z = u[valid], v[valid], z[valid]
    if len(z) < min_points:
        return None
    median = np.median(z)
    # Robust depth gate removes background leaking through mask edges.
    gate = max(0.015, 3.5 * 1.4826 * np.median(np.abs(z - median)))
    keep = np.abs(z - median) <= gate
    u, v, z = u[keep], v[keep], z[keep]
    if distortion is not None and np.any(distortion):
        rays = cv2.undistortPoints(np.column_stack((u, v)).astype(np.float32).reshape(-1, 1, 2),
                                   np.asarray(k).reshape(3, 3), np.asarray(distortion)).reshape(-1, 2)
        points = np.column_stack((rays[:, 0]*z, rays[:, 1]*z, z))
    else:
        points = np.column_stack(((u-k[2])*z/k[0], (v-k[5])*z/k[4], z))
    if len(points) < min_points:
        return None
    centre = np.median(points, axis=0)
    radius = np.linalg.norm(points-centre, axis=1)
    gate = np.median(radius) + max(0.01, 3.5*1.4826*np.median(np.abs(radius-np.median(radius))))
    points = points[radius <= gate]
    return points.astype(np.float32) if len(points) >= min_points else None


def transform_points(points, translation, quaternion):
    x, y, z, w = quaternion
    rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                         [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                         [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    return (points @ rotation.T + translation).astype(np.float32)


class CentreTrack:
    def __init__(self, tau, timeout, gate):
        self.tau, self.timeout, self.gate = tau, timeout, gate
        self.centre = None
        self.stamp = None

    def update(self, centre, stamp):
        dt = None if self.stamp is None else stamp-self.stamp
        if dt is None or dt > self.timeout or dt <= 0:
            self.centre = centre.copy()
        elif np.linalg.norm(centre-self.centre) > self.gate:
            return None
        else:
            alpha = 1-np.exp(-dt/self.tau) if self.tau > 0 else 1.0
            self.centre += alpha*(centre-self.centre)
        self.stamp = stamp
        return self.centre.copy()
