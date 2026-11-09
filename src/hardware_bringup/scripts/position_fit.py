"""Translation-only surface registration; unobservable directions keep the seed."""
import numpy as np
from scipy.spatial import cKDTree


class PositionFit:
    """Fit fixed-size, fixed-orientation model samples to a partial measured cloud.

    Model points/normals already include the object's scale and orientation,
    but exclude its translation. Partial surfaces cannot always determine XYZ:
    e.g. a cylindrical side alone cannot determine height. Weak normal directions
    retain the initial position rather than inventing a height measurement.
    """

    def __init__(self, model, normals=None, max_distance=0.04, max_error=0.012, min_points=40):
        self.model = np.asarray(model, dtype=float)
        if self.model.ndim != 2 or self.model.shape[1] != 3 or len(self.model) < min_points:
            raise ValueError("Provide enough XYZ model surface samples")
        if not np.isfinite(self.model).all():
            raise ValueError("Model samples must be finite")
        self.tree = cKDTree(self.model)
        if normals is None:
            _, indices = self.tree.query(self.model, k=min(12, len(self.model)))
            neighbors = self.model[indices]
            _, _, axes = np.linalg.svd(neighbors - neighbors.mean(axis=1, keepdims=True))
            normals = axes[:, -1]
        self.normals = np.asarray(normals, dtype=float)
        if self.normals.shape != self.model.shape or not np.isfinite(self.normals).all():
            raise ValueError("Normals must match the model samples")
        lengths = np.linalg.norm(self.normals, axis=1)
        if np.any(lengths < 1e-8):
            raise ValueError("Surface normals must be nonzero")
        self.normals = self.normals / lengths[:, None]
        self.max_distance, self.max_error, self.min_points = max_distance, max_error, min_points

    def fit(self, observed, initial, iterations=10):
        points, position = np.asarray(observed, dtype=float), np.asarray(initial, dtype=float).copy()
        if (points.ndim != 2 or points.shape[1] != 3 or position.shape != (3,)
                or not np.isfinite(position).all()):
            return None
        points = points[np.isfinite(points).all(axis=1)]
        if len(points) < self.min_points:
            return None
        points = points[::max(1, (len(points) + 1199) // 1200)]
        for _ in range(iterations + 1):
            distance, indices = self.tree.query(points - position)
            keep = distance < self.max_distance
            if keep.sum() < max(self.min_points, len(points) * 0.5):
                return None
            keep &= distance <= np.quantile(distance[keep], 0.85)
            normals = self.normals[indices[keep]]
            residual = np.einsum('ij,ij->i', points[keep] - position - self.model[indices[keep]], normals)
            values, axes = np.linalg.eigh(normals.T @ normals / len(normals))
            observable = values > max(0.01, values[-1] * 0.03)
            if not observable.any():
                return None
            step = axes[:, observable] @ (
                (axes[:, observable].T @ normals.T @ residual / len(normals)) / values[observable])
            if np.linalg.norm(step) < 1e-5 or _ == iterations:
                return position if np.sqrt(np.mean(residual ** 2)) <= self.max_error else None
            position += step
