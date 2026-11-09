"""Pure-numpy tabletop plane fitting and TF rotation helpers.

Coordinate conventions:
  camera_link:  +X forward, +Y left, +Z up (ROS REP 103)
  optical frame: +X right, +Y down, +Z forward
  world:       +Z is the fitted table normal; tabletop is world Z=0
"""

import math
import numpy as np


def registered_camera_position(fitted_height, camera_x=0.0, camera_y=0.0,
                               table_z=0.0, camera_height=0.0):
    """Place the fitted camera in surveyed world coordinates; zero uses fitted height."""
    if not np.isfinite([fitted_height, camera_x, camera_y, table_z, camera_height]).all():
        raise ValueError('Camera registration values must be finite')
    if fitted_height <= 0 or camera_height < 0:
        raise ValueError('Fitted height must be positive; camera_height must be nonnegative')
    return np.array([camera_x, camera_y,
                     table_z + (camera_height if camera_height > 0 else fitted_height)])


def fit_plane(points, threshold=0.018, iterations=220, min_fraction=0.30):
    """RANSAC fit a dominant plane to 3D points.

    Returns (unit normal, signed offset d, inlier mask) so that
    normal @ p = d for points on the plane.
    """
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 200:
        raise ValueError('Need at least 200 3D candidate table points')
    if not np.all(np.isfinite(xyz)):
        raise ValueError('fit_plane expects only finite points')

    rng = np.random.default_rng(42)
    best_mask = None
    best_count = 0
    n_pts = len(xyz)
    for _ in range(iterations):
        a, b, c = xyz[rng.choice(n_pts, 3, replace=False)]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1e-8:
            continue
        normal /= norm
        offset = normal @ a
        mask = np.abs(xyz @ normal - offset) < threshold
        count = int(np.count_nonzero(mask))
        if count > best_count:
            best_count, best_mask = count, mask
    min_count = max(200, int(n_pts * min_fraction))
    if best_mask is None or best_count < min_count:
        raise ValueError(
            f'No dominant plane (inliers {best_count}/{n_pts}; need {min_count}). '
            'Aim the camera at a clear tabletop or adjust ROI.'
        )

    for _ in range(2):
        inlier_xyz = xyz[best_mask]
        center = inlier_xyz.mean(axis=0)
        centered = inlier_xyz - center
        cov = centered.T @ centered / len(inlier_xyz)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        normal = eigenvectors[:, 0]
        offset = float(normal @ center)
        best_mask = np.abs(xyz @ normal - offset) < threshold
        if np.count_nonzero(best_mask) < min_count:
            raise ValueError('Refined plane no longer has enough inliers')

    return normal, offset, best_mask


def rotation_from_table_normal(normal_camera, yaw_deg=0.0):
    """Return rotation R_world_camera, preserving projected camera forward.

    World +X is the projection of camera +X onto the fitted tabletop.
    World +Y = world +Z cross world +X. World +Z is the table normal.
    An optional yaw rotates the level world axes without changing Z.
    """
    up = np.asarray(normal_camera, dtype=float)
    up /= np.linalg.norm(up)

    forward = np.array([1.0, 0.0, 0.0])
    x_on_table = forward - (forward @ up) * up
    if np.linalg.norm(x_on_table) < 1e-3:
        # Camera aims almost vertically downward: horizontal heading is arbitrary.
        sideways = np.array([0.0, 1.0, 0.0])
        x_on_table = sideways - (sideways @ up) * up
    x_on_table /= np.linalg.norm(x_on_table)
    y_on_table = np.cross(up, x_on_table)
    y_on_table /= np.linalg.norm(y_on_table)
    # Axes expressed in camera coordinates are columns of R_camera_world.
    r_world_camera = np.column_stack((x_on_table, y_on_table, up)).T
    theta = math.radians(yaw_deg)
    yaw_rotation = np.array([
        [math.cos(theta), -math.sin(theta), 0.0],
        [math.sin(theta), math.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    return yaw_rotation @ r_world_camera


def quaternion_to_matrix(x, y, z, w):
    q = np.asarray([x, y, z, w], dtype=float)
    q /= np.linalg.norm(q)
    x, y, z, w = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def matrix_to_quaternion(r):
    """Return normalized ROS quaternion (x,y,z,w) for 3x3 rotation."""
    r = np.asarray(r, dtype=float)
    trace = np.trace(r)
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=float)
    return q / np.linalg.norm(q)
