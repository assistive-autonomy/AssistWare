"""Fixed marker-board camera registration and quality-gated pose geometry."""
import cv2
import numpy as np


def rigid_transform(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-5)):
        raise ValueError("Expected a finite, proper rigid 4x4 transform")
    return matrix.copy()


def inverse_transform(value):
    matrix = rigid_transform(value)
    result = np.eye(4)
    result[:3, :3] = matrix[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ matrix[:3, 3]
    return result


def register_board(world_camera, camera_board):
    """Anchor the stationary board in the already approved world frame."""
    return rigid_transform(world_camera) @ rigid_transform(camera_board)


def camera_from_board(world_board, camera_board, link_optical=None):
    """Recover world<-optical, or world<-camera_link when link<-optical is given."""
    result = rigid_transform(world_board) @ inverse_transform(camera_board)
    return result if link_optical is None else result @ inverse_transform(link_optical)


def _angles(rotations, reference):
    cosine = (np.einsum('nij,ij->n', rotations, reference) - 1.) / 2.
    return np.degrees(np.arccos(np.clip(cosine, -1., 1.)))


def mean_transform(samples, translation_tolerance=0.005, rotation_tolerance_deg=1., min_samples=15):
    """Reject outliers and moving-camera captures; average a stationary SE(3) cluster."""
    matrices = np.asarray([rigid_transform(value) for value in samples])
    if (len(matrices) < min_samples or min_samples < 3
            or translation_tolerance <= 0 or rotation_tolerance_deg <= 0):
        raise ValueError("Need enough stationary transforms and positive tolerances")
    positions, rotations = matrices[:, :3, 3], matrices[:, :3, :3]
    centre = np.median(positions, axis=0)
    # Rotation medoid avoids a few flipped planar solutions biasing the mean.
    medoid = min(range(len(rotations)), key=lambda i: np.median(_angles(rotations, rotations[i])))
    keep = ((np.linalg.norm(positions-centre, axis=1) <= translation_tolerance)
            & (_angles(rotations, rotations[medoid]) <= rotation_tolerance_deg))
    if keep.sum() < max(min_samples, int(np.ceil(len(matrices)*0.8))):
        raise ValueError("Camera/board pose is unstable or too many samples disagree")
    result = np.eye(4)
    u, _, vt = np.linalg.svd(rotations[keep].mean(axis=0))
    result[:3, :3] = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    result[:3, 3] = np.mean(positions[keep], axis=0)
    return dict(transform=result, inlier_count=int(keep.sum()),
                translation_spread=float(np.max(np.linalg.norm(positions[keep]-result[:3, 3], axis=1))),
                rotation_spread_deg=float(np.max(_angles(rotations[keep], result[:3, :3]))))


class _PlanarPose:
    """Quality-gated planar PnP shared by the marker-grid correspondence fit."""

    def estimate(self, corners, ids, camera_matrix, distortion):
        if corners is None or ids is None or len(ids) < self.min_corners:
            return None
        image = np.asarray(corners, dtype=float).reshape(-1, 2)
        ids = np.asarray(ids).reshape(-1)
        k, d = np.asarray(camera_matrix, dtype=float), np.asarray(distortion, dtype=float)
        if (image.shape != (len(ids), 2) or not np.isfinite(image).all()
                or len(np.unique(ids)) != len(ids) or np.any(ids < 0)
                or np.any(ids >= len(self.object_corners)) or not np.equal(ids, ids.astype(int)).all()
                or k.shape != (3, 3) or not np.isfinite(k).all() or not np.isfinite(d).all()
                or k[0, 0] <= 0 or k[1, 1] <= 0):
            return None
        objects = self.object_corners[ids.astype(int)]
        spread = np.linalg.svd(objects[:, :2]-objects[:, :2].mean(axis=0), compute_uv=False)
        coverage = np.ptp(objects[:, :2], axis=0)/self.extent
        if spread[1] < spread[0]*0.05 or min(coverage) < 0.25:
            return None
        # OpenCV 4.6's minimal RANSAC hypotheses can fail on an excellent planar
        # board. Prefer the all-corner planar solution when every residual is
        # already small; retain RANSAC for actual corner outliers.
        ok, rotation, translation = cv2.solvePnP(objects, image, k, d, flags=cv2.SOLVEPNP_ITERATIVE)
        selected = None
        if ok:
            projected = cv2.projectPoints(objects, rotation, translation, k, d)[0].reshape(-1, 2)
            errors = np.linalg.norm(projected-image, axis=1)
            depths = (objects @ cv2.Rodrigues(rotation)[0].T + translation.ravel())[:, 2]
            if (np.isfinite(errors).all() and np.all(depths > 0)
                    and np.sqrt(np.mean(errors**2)) <= self.max_rms_px and errors.max() <= 2.):
                selected = np.arange(len(ids))
        if selected is None:
            ok, rotation, translation, inliers = cv2.solvePnPRansac(
                objects, image, k, d, iterationsCount=100, reprojectionError=2., confidence=.999,
                flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok or inliers is None or len(inliers) < max(self.min_corners, int(np.ceil(.8*len(ids)))):
                return None
            selected = inliers.ravel()
        spread = np.linalg.svd(objects[selected, :2]-objects[selected, :2].mean(axis=0), compute_uv=False)
        coverage = np.ptp(objects[selected, :2], axis=0)/self.extent
        if spread[1] < spread[0]*0.05 or min(coverage) < 0.25:
            return None
        rotation, translation = cv2.solvePnPRefineLM(objects[selected], image[selected], k, d,
                                                   rotation, translation)
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = cv2.Rodrigues(rotation)[0], translation.ravel()
        if np.any((objects @ matrix[:3, :3].T + matrix[:3, 3])[:, 2] <= 0):
            return None
        projected = cv2.projectPoints(objects[selected], rotation, translation, k, d)[0].reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((projected-image[selected])**2, axis=1))))
        if not np.isfinite(rms) or rms > self.max_rms_px:
            return None
        return dict(transform=matrix, rms_px=rms, corners=image[selected], ids=ids[selected],
                    inlier_count=len(selected), coverage=coverage)


class MarkerGridGeometry(_PlanarPose):
    """Known ArUco marker corners identify partially visible board geometry.

    ``marker_points`` maps marker IDs to four board-space XYZ corners ordered
    top-left, top-right, bottom-right, bottom-left in that marker's printed
    orientation. The board coordinate plane must be XY; units are metres.
    """

    def __init__(self, marker_points, dictionary='DICT_4X4_50', min_markers=4, max_rms_px=0.8,
                 marker_border_bits=1):
        if isinstance(dictionary, str):
            if not dictionary.startswith('DICT_') or not hasattr(cv2.aruco, dictionary):
                raise ValueError("Unknown ArUco dictionary")
            dictionary = getattr(cv2.aruco, dictionary)
        self.dictionary = cv2.aruco.getPredefinedDictionary(int(dictionary))
        if (min_markers < 4 or int(min_markers) != min_markers or not np.isfinite(max_rms_px)
                or max_rms_px <= 0 or marker_border_bits < 1 or int(marker_border_bits) != marker_border_bits):
            raise ValueError("Require at least four markers and a positive reprojection limit")
        self.marker_border_bits = int(marker_border_bits)
        ids = [int(key) for key in marker_points]
        points = np.asarray(list(marker_points.values()), dtype=float)
        if (len(ids) < min_markers or len(set(ids)) != len(ids)
                or min(ids) < 0 or max(ids) >= len(self.dictionary.bytesList)
                or points.shape != (len(ids), 4, 3) or not np.isfinite(points).all()
                or np.ptp(points[:, :, 2]) > 1e-8):
            raise ValueError("Invalid marker IDs or planar board corner coordinates")
        self.object_corners = points.reshape(-1, 3)
        self.extent = np.ptp(self.object_corners[:, :2], axis=0)
        if np.min(self.extent) <= 0:
            raise ValueError("Board must span both coordinate axes")
        self.lookup = {key: np.arange(4*i, 4*i+4) for i, key in enumerate(ids)}
        self.marker_for_corner = np.repeat(ids, 4)
        self.min_markers = int(min_markers)
        self.min_corners, self.max_rms_px = 4*self.min_markers, float(max_rms_px)

    @classmethod
    def grid(cls, markers_x, markers_y, marker_length, marker_separation, dictionary='DICT_4X4_50',
             marker_ids=None, min_markers=4, max_rms_px=0.8, marker_border_bits=1):
        """Create an unrotated regular marker grid with row-major IDs by default."""
        if (markers_x < 1 or markers_y < 1 or int(markers_x) != markers_x or int(markers_y) != markers_y
                or not np.isfinite([marker_length, marker_separation]).all()
                or marker_length <= 0 or marker_separation <= 0):
            raise ValueError("Invalid grid dimensions, marker side or separation")
        count = int(markers_x*markers_y)
        ids = list(range(count)) if marker_ids is None else list(marker_ids)
        if len(ids) != count or len(set(ids)) != count:
            raise ValueError("Grid IDs must be unique and match its marker count")
        corners = np.array([[0., 0., 0.], [marker_length, 0., 0.],
                            [marker_length, marker_length, 0.], [0., marker_length, 0.]])
        points = {key: corners + [(i % markers_x)*(marker_length+marker_separation),
                                 (i // markers_x)*(marker_length+marker_separation), 0.]
                  for i, key in enumerate(ids)}
        return cls(points, dictionary, min_markers, max_rms_px, marker_border_bits)

    def detect(self, image, camera_matrix, distortion):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        parameters = (cv2.aruco.DetectorParameters() if hasattr(cv2.aruco, 'ArucoDetector')
                      else cv2.aruco.DetectorParameters_create())
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        parameters.markerBorderBits = self.marker_border_bits
        if hasattr(cv2.aruco, 'ArucoDetector'):
            corners, ids, _ = cv2.aruco.ArucoDetector(self.dictionary, parameters).detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=parameters)
        return self.estimate(corners, ids, camera_matrix, distortion)

    def estimate(self, marker_corners, marker_ids, camera_matrix, distortion):
        if marker_ids is None or marker_corners is None:
            return None
        ids = np.asarray(marker_ids).reshape(-1)
        if (len(ids) != len(marker_corners) or len(set(ids)) != len(ids)
                or not np.equal(ids, ids.astype(int)).all()):
            return None
        matched = [(key, corner) for key, corner in zip(ids, marker_corners) if key in self.lookup]
        if len(matched) < self.min_markers:
            return None
        image = np.asarray([corner for _, corner in matched], dtype=float).reshape(-1, 2)
        corner_ids = np.concatenate([self.lookup[key] for key, _ in matched])
        result = super().estimate(image, corner_ids, camera_matrix, distortion)
        if result is not None:
            used, counts = np.unique(self.marker_for_corner[result['ids']], return_counts=True)
            result['marker_ids'] = used[counts >= 3]
            if len(result['marker_ids']) < self.min_markers:
                return None
            result['ambiguous'] = False
        return result
