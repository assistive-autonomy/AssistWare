"""Small SE(3) tracker: separate observation origins, robust windows and rest locks."""
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation


def angle(a, b):
    """Quaternion sign does not affect geodesic distance."""
    return (Rotation.from_quat(a).inv()*Rotation.from_quat(b)).magnitude()


def rotation_mean(quaternions):
    return Rotation.from_quat(quaternions).mean().as_quat()


def upright(quaternion):
    """F2G infuser +Y is its long axis; keep the observable horizontal heading."""
    rotation = Rotation.from_quat(quaternion).as_matrix()
    x = rotation[:, 0].copy()
    x[2] = 0.
    if np.linalg.norm(x) < 1e-6:
        x = np.cross([0., 0., 1.], rotation[:, 2])
    x /= np.linalg.norm(x)
    y = np.array([0., 0., 1.])
    return Rotation.from_matrix(np.column_stack((x, y, np.cross(x, y)))).as_quat()


def centre(poses):
    """Robust translation and sign-safe orientation; exclude rotation outliers."""
    poses = np.asarray(poses)
    quaternions = poses[:, 3:]
    distances = np.array([[angle(a, b) for b in quaternions] for a in quaternions])
    medoid = quaternions[np.argmin(np.median(distances, axis=1))]
    errors = np.array([angle(medoid, q) for q in quaternions])
    gate = max(np.deg2rad(5.), float(np.median(errors)+3*np.median(np.abs(errors-np.median(errors)))))
    return np.r_[np.median(poses[:, :3], axis=0), rotation_mean(quaternions[errors <= gate])]


class PoseStabiliser:
    """A per-object filter; timestamps are capture seconds in the caller's clock.

    Observations map source names to ``(capture_seconds, xyz_xyzw)``. RGB-D
    surface centroids have a different origin from F2G boxes: their *changes*
    confirm motion, but their absolute coordinates never bias the box centre.
    """
    def __init__(self, name, window=8, table_z=-.00177284545304, max_age=1.,
                 position_radius=.006, move_distance=.012):
        if name not in ('tea_cup', 'tea_infuser') or type(window) is not int or not 3 <= window <= 120:
            raise ValueError('Use a known object and a window of 3 to 120 captures')
        if not np.isfinite([table_z, max_age, position_radius, move_distance]).all() or not (
                max_age > 0 and 0 < position_radius < move_distance):
            raise ValueError('Use finite height, positive age and ordered motion thresholds')
        self.name, self.window, self.table_z, self.max_age = name, window, table_z, max_age
        self.position_radius, self.move_distance = position_radius, move_distance
        self.samples = deque(maxlen=window)
        self.source_history = {}
        self.source_seen = {}
        self.reference = {}
        self.output = self.locked = None
        self.stamp = 0.
        self.stationary = self.on_table = False
        self.family = None
        self.motion_votes = 0
        self.rotation_motion = deque(maxlen=3)
        self.contact_height = {}

    @property
    def pose(self):
        return None if self.output is None else self.output.copy()

    def reset(self):
        """Discard frame-dependent history after registration or clock changes."""
        self._reset()
        self.source_history.clear()
        self.source_seen.clear()
        self.contact_height.clear()
        self.family = None
        self.on_table = False
        self.stamp = 0.

    def _fresh(self, stamp, now):
        return -.05 <= now-stamp <= self.max_age

    def _rgbd_history(self, now):
        return {source: fresh for source, history in self.source_history.items()
                if source.startswith('rgbd_')
                and (fresh := [item for item in history if self._fresh(item[0], now)])}

    def _rgbd_changes(self, now):
        return [history[-1][1][:3]-self.reference[source]
                for source, history in self._rgbd_history(now).items() if source in self.reference]

    def _contact(self, now):
        if self.name != 'tea_infuser' or self.family == 'isaac':
            return False
        histories = self._rgbd_history(now)
        if not histories:
            return False
        if self.on_table:
            for source, history in histories.items():
                threshold = min(self.table_z+.055, self.contact_height.get(source, np.inf)+.012)
                if len(history) >= 2 and all(pose[2] > threshold for _, pose in history[-2:]):
                    return False
            return True
        for source, history in histories.items():
            if len(history) < 3:
                continue
            points = np.array([pose[:3] for _, pose in history[-3:]])
            threshold = min(self.table_z+.035, self.contact_height.get(source, np.inf)+.006)
            if (np.all((points[:, 2] >= self.table_z-.015) & (points[:, 2] <= threshold))
                    and np.max(np.linalg.norm(points-np.median(points, axis=0), axis=1)) <= .012):
                self.contact_height.setdefault(source, float(np.median(points[:, 2])))
                return True
        return False

    def _reset(self):
        self.samples.clear()
        self.reference.clear()
        self.rotation_motion.clear()
        self.output = self.locked = None
        self.stationary = False
        self.motion_votes = 0

    def _candidate(self, observations):
        keys = [key for key in observations if key.startswith('isaac_')]
        family = 'isaac' if keys else 'f2g'
        keys = keys or [key for key in ('camera', 'clair') if key in observations]
        keys = [key for key in keys if np.isfinite(observations[key][1]).all()]
        if not keys:
            return None
        if self.family != family:
            self._reset()
            self.family = family
        # The two Isaac aliases contain the same truth; never count it twice.
        primary = observations[keys[0]][1]
        accepted = [keys[0]]
        if family != 'isaac':
            accepted += [key for key in keys[1:]
                         if np.linalg.norm(observations[key][1][:3]-primary[:3]) <= .04
                         and angle(observations[key][1][3:], primary[3:]) <= np.deg2rad(30.)]
        return max(observations[key][0] for key in accepted), centre([observations[key][1] for key in accepted])

    def update(self, observations, now):
        usable = {}
        for source, (stamp, pose) in observations.items():
            pose = np.asarray(pose, dtype=float).copy()
            if pose.shape != (7,) or not np.isfinite(pose[:3]).all() or not self._fresh(stamp, now):
                continue
            if not source.startswith('rgbd_'):
                norm = np.linalg.norm(pose[3:])
                if not np.isfinite(norm) or norm < 1e-6:
                    continue
                pose[3:] /= norm
            usable[source] = stamp, pose
            if stamp > self.source_seen.get(source, -np.inf):
                self.source_seen[source] = stamp
                self.source_history.setdefault(source, deque(maxlen=self.window)).append((stamp, pose))
        candidate = self._candidate(usable)
        if candidate is None:
            changes = self._rgbd_changes(now)
            if (self.locked is not None and self._fresh(self.stamp, now) and changes
                    and all(np.linalg.norm(change) <= self.move_distance for change in changes)):
                # A brief invalid mask/HTTP packet is not measured object motion.
                # Keep the last *captured* lock; never refresh its age by coasting.
                self.motion_votes = 0
                self.rotation_motion.clear()
                return self.locked.copy()
            self._reset()
            self.source_history.clear()
            self.source_seen.clear()
            self.on_table = False
            return None
        stamp, pose = candidate
        if self.output is not None and not self._fresh(self.stamp, now):
            self._reset()
        previous_contact = self.on_table
        self.on_table = self._contact(now)
        if self.on_table:
            pose[3:] = upright(pose[3:])
            if not previous_contact and self.output is not None:
                self.output[3:] = upright(self.output[3:])
                if self.locked is not None:
                    self.locked[3:] = self.output[3:]
        elif previous_contact:
            self._reset()
        if stamp <= self.stamp and self.output is not None:
            return self.output.copy()
        self.stamp = stamp
        self.samples.append((stamp, pose.copy()))
        if self.locked is not None:
            delta = pose[:3]-self.locked[:3]
            moved = np.linalg.norm(delta) > self.move_distance
            rgbd = self._rgbd_changes(now)
            if rgbd:
                moved = moved and any(np.linalg.norm(change) > self.move_distance*.7
                                      and np.dot(change, delta) > 0 for change in rgbd)
            self.rotation_motion.append(pose[3:].copy())
            rotation_moved = False
            if len(self.rotation_motion) == 3:
                rotation_centre = rotation_mean(self.rotation_motion)
                rotation_moved = (angle(self.locked[3:], rotation_centre) > np.deg2rad(20. if self.on_table else 8.)
                                  and max(angle(rotation_centre, q) for q in self.rotation_motion) < np.deg2rad(4.))
            if (self.name == 'tea_infuser' and self.on_table and rgbd
                    and all(np.linalg.norm(change) <= self.move_distance*.7 for change in rgbd)):
                rotation_moved = False  # Table-contact yaw is weakly observable.
            self.motion_votes = 3 if rotation_moved else self.motion_votes+1 if moved else 0
            if self.motion_votes < 3:
                return self.locked.copy()
            self.locked = None
            self.stationary = False
            self.samples = deque(list(self.samples)[-3:], maxlen=self.window)
            self.motion_votes = 0
        target = centre([sample[1] for sample in list(self.samples)[-3:]])
        if self.on_table:
            target[3:] = upright(target[3:])
        if self.output is None:
            self.output = target.copy()
        else:
            self.output[:3] += .55*(target[:3]-self.output[:3])
            step = (Rotation.from_quat(self.output[3:]).inv()*Rotation.from_quat(target[3:])).as_rotvec()
            self.output[3:] = (Rotation.from_quat(self.output[3:])*
                               Rotation.from_rotvec(step*(.18 if self.name == 'tea_infuser' else .45))).as_quat()
            if self.on_table:
                self.output[3:] = upright(self.output[3:])
        if len(self.samples) == self.window:
            representative = centre([sample[1] for sample in self.samples])
            position_errors = [np.linalg.norm(sample[1][:3]-representative[:3]) for sample in self.samples]
            rotation_errors = [angle(sample[1][3:], representative[3:]) for sample in self.samples]
            rgbd_still = all(len(history) < 3 or np.quantile([
                np.linalg.norm(item[1][:3]-np.median([v[1][:3] for v in history], axis=0))
                for item in history], .8) < self.position_radius
                for source, history in self.source_history.items() if source.startswith('rgbd_') and source in usable)
            if (np.quantile(position_errors, .8) < self.position_radius and rgbd_still
                    and (self.on_table or np.quantile(rotation_errors, .8) < np.deg2rad(5.))):
                if self.on_table:
                    representative[3:] = upright(representative[3:])
                self.output = self.locked = representative.copy()
                self.stationary = True
                self.reference = {source: value[1][:3].copy() for source, value in usable.items()}
                self.reference.update({source: history[-1][1][:3].copy()
                                       for source, history in self._rgbd_history(now).items()})
                self.rotation_motion.clear()
        return self.output.copy()
