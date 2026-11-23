#!/usr/bin/env python3
"""FR3 Isaac Sim bringup and ROS 2 arm/gripper command client.

One executable owns simulation startup, ros2_control, Cartesian impedance,
physical grasps, and scene-object publishers. Isaac APIs load after SimulationApp.
"""
import argparse
import asyncio
import copy
import json
import math
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np

JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]
FINGER_JOINTS = ["fr3_finger_joint1", "fr3_finger_joint2"]
NS = "/fr3"
POSITION_TOL = 0.001
STOP_TOL = 0.005
GRIPPER_TOL = 0.0005
GRIPPER_STOP_TOL = 0.005
OWNER = "arm_cartesian_controller"
PREFIX = NS + "/cartesian_impedance"
ARM_CONTROLLERS = {"effort": "arm_controller", "position": "arm_position_controller", "cartesian": OWNER}
GRASP_FORCE = {"tea_cup": 20., "tea_infuser": 5.}
COLORS = {"plate": (.45, .45, .45), "tea_infuser": (.65, .68, .72),
          "blue_ceramic_plate": (.05, .28, .80), "tea_cup": (.88, .86, .80)}
SETTINGS = {}
CONTROLLER_CONFIG = None
_attach_task = _attach_stage = _attachment = _cartesian = None


def normalize_quaternion(quaternion):
    q = np.asarray(quaternion, dtype=float)
    length = np.linalg.norm(q)
    if q.shape != (4,) or not np.isfinite(length) or length < 1e-12:
        raise ValueError("Quaternion must contain four finite values with nonzero norm")
    return q / length

def _multiply(a, b):
    return np.r_[a[3] * b[:3] + b[3] * a[:3] + np.cross(a[:3], b[:3]),
                 a[3] * b[3] - np.dot(a[:3], b[:3])]

def _relative(target, current):
    q = _multiply(target, np.r_[-current[:3], current[3]])
    # q and -q describe the same rotation. Resolve the 180-degree tie consistently.
    sign = q[3] if abs(q[3]) > 1e-14 else q[np.argmax(np.abs(q[:3]))]
    return -q if sign < 0 else q

def orientation_error(target_quaternion, current_quaternion):
    """Shortest-path quaternion-vector error, expressed in the world frame.

    This is the orientation convention of libfranka's Cartesian impedance
    example: the vector magnitude is sin(angle/2), not the rotation angle.
    """
    return _relative(normalize_quaternion(target_quaternion),
                     normalize_quaternion(current_quaternion))[:3]

class PoseReference:
    """Filter pose commands and bound equilibrium motion in simulation seconds."""

    def __init__(self, position, quaternion, filter_rate=20.0,
                 max_linear_speed=0.1, max_angular_speed=0.5, max_linear_acceleration=0.0):
        self.position = np.asarray(position, dtype=float).copy()
        self.quaternion = normalize_quaternion(quaternion)
        self.filter_rate = float(filter_rate)
        self.max_linear_speed = float(max_linear_speed)
        self.max_angular_speed = float(max_angular_speed)
        self.max_linear_acceleration = float(max_linear_acceleration)
        self.linear_velocity = np.zeros(3)
        self._target_velocity = np.zeros(3)
        self._previous_target = self.position.copy()
        if (self.position.shape != (3,) or not np.all(np.isfinite(self.position))
                or not all(math.isfinite(v) and v > 0 for v in
                           (self.filter_rate, self.max_linear_speed, self.max_angular_speed))):
            raise ValueError("Pose and filter settings must be finite; rates must be positive")
        if not math.isfinite(self.max_linear_acceleration) or self.max_linear_acceleration < 0:
            raise ValueError("max_linear_acceleration must be finite and nonnegative")

    def update(self, target_position, target_quaternion, dt):
        dt = float(dt)
        target = np.asarray(target_position, dtype=float)
        target_q = normalize_quaternion(target_quaternion)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("Target position must contain three finite values")
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and nonnegative")
        if dt == 0:
            return self.position.copy(), self.quaternion.copy()
        alpha = -math.expm1(-self.filter_rate * dt)
        delta = target - self.position
        distance = np.linalg.norm(delta)
        linear_step = self.max_linear_speed * dt
        if self.max_linear_acceleration:
            # Filter before clipping: viewport poses arrive in discrete frames,
            # so clipping their raw derivative would underestimate slow motion.
            self._target_velocity += -math.expm1(-dt/.04) * (
                (target-self._previous_target)/dt-self._target_velocity)
            speed = np.linalg.norm(self._target_velocity)
            self._target_velocity *= min(1., self.max_linear_speed/max(speed, 1e-12))
            # Brake relative to the moving target; a stationary-target stopping
            # distance alone creates unnecessary lag during a continuous drag.
            correction = min(self.filter_rate*distance,
                             math.sqrt(2*.8*self.max_linear_acceleration*distance))
            desired_velocity = self._target_velocity+delta*(correction/max(distance, 1e-12))
            speed = np.linalg.norm(desired_velocity)
            desired_velocity *= min(1., self.max_linear_speed/max(speed, 1e-12))
            change = desired_velocity-self.linear_velocity
            change *= min(1., self.max_linear_acceleration*dt/max(np.linalg.norm(change), 1e-12))
            self.position += (self.linear_velocity+.5*change)*dt
            self.linear_velocity += change
        else:
            previous_position = self.position.copy()
            if distance <= min(1e-10, linear_step):
                self.position = target.copy()
            elif distance:
                self.position += delta * min(alpha, linear_step / distance)
            # Keep a live state if acceleration limiting is enabled later.
            self.linear_velocity = (self.position-previous_position)/dt
            self._target_velocity.fill(0.)
        self._previous_target = target.copy()

        rotation = _relative(target_q, self.quaternion)
        vector_norm = np.linalg.norm(rotation[:3])
        angle = 2 * math.atan2(vector_norm, max(0.0, rotation[3]))
        angular_step = self.max_angular_speed * dt
        if angle <= min(1e-10, angular_step):
            self.quaternion = target_q if np.dot(target_q, self.quaternion) >= 0 else -target_q
        elif vector_norm:
            half_step = 0.5 * min(alpha * angle, angular_step)
            increment = np.r_[rotation[:3] * (math.sin(half_step) / vector_norm),
                              math.cos(half_step)]
            self.quaternion = normalize_quaternion(_multiply(increment, self.quaternion))
        return self.position.copy(), self.quaternion.copy()

class CartesianImpedance:
    """Cartesian spring/damper plus a damped projected joint-posture spring."""

    def __init__(self, stiffness=(600., 600., 600., 60., 60., 60.),
                 damping_ratio=1.0, nullspace_stiffness=5.0, regularization=1e-6):
        self.stiffness = np.asarray(stiffness, dtype=float)
        damping_ratio = np.broadcast_to(np.asarray(damping_ratio, dtype=float), (6,))
        self.nullspace_stiffness = float(nullspace_stiffness)
        self.regularization = float(regularization)
        if (self.stiffness.shape != (6,) or not np.all(np.isfinite(self.stiffness))
                or np.any(self.stiffness <= 0) or not np.all(np.isfinite(damping_ratio))
                or np.any(damping_ratio < 0) or not math.isfinite(self.nullspace_stiffness)
                or self.nullspace_stiffness < 0 or not math.isfinite(self.regularization)
                or self.regularization <= 0):
            raise ValueError("Invalid Cartesian stiffness, damping, or nullspace settings")
        self.damping = 2 * np.sqrt(self.stiffness) * damping_ratio
        # A coupled mechanical mode has one damping ratio. For axis-specific
        # ratios, conservatively use their maximum in the mass-aware law.
        self.damping_ratio = float(np.max(damping_ratio))
        self.nullspace_damping = 2 * math.sqrt(self.nullspace_stiffness)
        # Quaternion-vector error is half the rotation angle near equilibrium.
        self._effective_stiffness = self.stiffness * [1., 1., 1., .5, .5, .5]
        self._ridge = np.eye(6) * self.regularization

    def torque(self, q, dq, position, quaternion, jacobian,
               target_position, target_quaternion, q_null, bias=None, mass=None, dt=None,
               target_velocity=None):
        """Return joint efforts with physical modal damping when mass is given.

        Without mass, use Franka's example damping. With mass, account for the
        actual joint inertia and spring modes; ratio 1 gives critical damping.
        Optional dt integrates damping implicitly for light simulated wrists.
        Optional world-frame target twist damps relative to a moving reference.
        """
        q, dq = np.asarray(q), np.asarray(dq)
        jacobian = np.asarray(jacobian)
        if target_velocity is not None:
            target_velocity = np.asarray(target_velocity, dtype=float)
            if target_velocity.shape != (6,) or not np.isfinite(target_velocity).all():
                raise ValueError("Target velocity must contain six finite values")
        error = np.r_[np.asarray(target_position) - position,
                      orientation_error(target_quaternion, quaternion)]
        torque = jacobian.T @ (self.stiffness * error)
        if self.nullspace_stiffness:
            projector = np.eye(7) - jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + self._ridge, jacobian)
            torque += self.nullspace_stiffness * (projector @ (np.asarray(q_null) - q))
        if mass is None:
            velocity = jacobian @ dq
            if target_velocity is not None:
                velocity -= target_velocity
            torque -= jacobian.T @ (self.damping * velocity)
            if self.nullspace_stiffness:
                torque -= self.nullspace_damping * (projector @ dq)
        else:
            mass = np.asarray(mass)
            stiffness = (jacobian.T * self._effective_stiffness) @ jacobian
            if self.nullspace_stiffness:
                stiffness += self.nullspace_stiffness * projector
            # Whiten by inertia, damp each spring mode, then transform back.
            # No Cartesian-inertia inverse is needed at a singular Jacobian.
            root = np.linalg.cholesky(mass)
            modes = np.linalg.solve(root, stiffness)
            modes = np.linalg.solve(root, modes.T).T
            values, vectors = np.linalg.eigh((modes + modes.T) * .5)
            vectors = root @ vectors
            damping = (vectors * (2 * self.damping_ratio
                       * np.sqrt(np.maximum(values, 0.)))) @ vectors.T
            velocity = dq
            if target_velocity is not None:
                # Match the moving equilibrium without adding nullspace motion.
                desired_dq = jacobian.T @ np.linalg.solve(
                    jacobian @ jacobian.T + self._ridge, target_velocity)
                velocity = dq-desired_dq
            torque -= damping @ velocity
            if dt is not None:
                # tau = spring - D*dq_next, dq_next = dq + dt*inv(M)*tau.
                torque = mass @ np.linalg.solve(mass + dt * damping, torque)
        if bias is not None:
            torque += bias
        return torque

def get_obj_grasp_point(name, mesh_to_world, box_center, meters_per_unit=1.):
    """Return a geometric grasp target; this does not command the robot.

    mesh_to_world is the full USD row-vector affine matrix of meshes_0_,
    including imported/parent scale. box_center is already in world metres.
    TCP Z always points down. Cup fingers close across the wall opposite its
    handle; infuser fingers close perpendicular to its shaft. Other objects
    use identity.
    """
    if name == 'tea_cup':
        axis = np.array([.924402, 0., .381420])
        # Upper wall opposite the handle: one finger inside, one outside.
        # The hollow shell has a native rim height of 84.95 and wall radii
        # about 34.4--39.8 here. Imported scale is applied below exactly once.
        point = np.array([-9.00055, 78., 0.]) - 37.1*axis
    elif name == 'tea_infuser':
        point = [0., 86.97, 0.]  # Grip centre of the current native-Y asset.
        axis = np.array([0., 1., 0.])
    else:
        return np.r_[box_center, 0., 0., 0., 1.]
    transform = np.asarray(mesh_to_world, dtype=float)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all() or
            not math.isfinite(meters_per_unit) or meters_per_unit <= 0):
        raise ValueError('Expected a finite USD world transform and positive metre scale')
    position = (point @ transform[:3, :3] + transform[3, :3])*meters_per_unit
    direction = axis @ transform[:3, :3]
    if np.linalg.norm(direction[:2]) <= 1e-8*np.linalg.norm(direction):
        # A vertical shaft has no XY heading; use a transverse object axis.
        direction = transform[np.argmin(abs(axis)), :3]
    yaw = math.atan2(direction[1], direction[0])
    if name == 'tea_cup':
        yaw += math.pi/2  # Closing Y follows the wall normal, not its tangent.
    # Rz(yaw) Rx(pi): unit xyzw quaternion, with no variable roll or pitch.
    return np.r_[position, math.cos(yaw/2), math.sin(yaw/2), 0., 0.]

def _rotation(q):
    q = np.asarray(q, dtype=float)
    v, w = q[:3], q[3]
    return np.column_stack([e + 2*np.cross(v, w*e + np.cross(v, e))
                            for e in np.eye(3)])

def place_object_geometry(name, mesh_to_object, box_center_object, object_pose):
    """Place a known local model using a measured world pose (XYZ + XYZW).

    The model's imported scales/offsets are baked into mesh_to_object in metres.
    Only object_pose supplies world placement; no USD world pose is used here.
    """
    values = np.asarray(object_pose, dtype=float)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError('Object pose must contain seven finite values')
    world = np.eye(4)
    world[:3, :3] = _rotation(normalize_quaternion(values[3:])).T
    world[3, :3] = values[:3]
    center = np.asarray(box_center_object) @ world[:3, :3] + world[3, :3]
    return center, get_obj_grasp_point(name, np.asarray(mesh_to_object) @ world, center)

def _intersects_box(triangles, half, margin):
    """Vectorized triangle/box separating axes; triangles use the box frame."""
    if not len(triangles):
        return False
    margin = np.broadcast_to(margin, (len(triangles),))
    keep = np.all(triangles.min(axis=1) <= half + margin[:, None], axis=1) & np.all(
        triangles.max(axis=1) >= -half - margin[:, None], axis=1)
    triangles = triangles[keep]
    margin = margin[keep]
    if not len(triangles):
        return False
    edges = np.roll(triangles, -1, axis=1) - triangles
    normals = np.cross(edges[:, 0], edges[:, 1])
    axes = np.concatenate((normals[:, None, :], np.cross(
        edges[:, :, None, :], np.eye(3)[None, None, :, :]).reshape(-1, 9, 3)), axis=1)
    projection = np.einsum('ntj,naj->nat', triangles, axes)
    radius = np.abs(axes) @ half + margin[:, None]*np.linalg.norm(axes, axis=2)
    separated = np.any((projection.min(axis=2) > radius) |
                       (projection.max(axis=2) < -radius), axis=1)
    return bool(np.any(~separated))

class GraspClearance:
    def __init__(self, stage, robot_path='/World/fr3', margin=.001, other_margin=.008):
        from pxr import Usd, UsdGeom

        cache = UsdGeom.XformCache()
        inverse = cache.GetLocalToWorldTransform(
            stage.GetPrimAtPath(robot_path + '/fr3_hand_tcp')).GetInverse()
        units = UsdGeom.GetStageMetersPerUnit(stage)
        self.boxes = []
        for name, sign in (('fr3_leftfinger', 1), ('fr3_rightfinger', -1)):
            body = stage.GetPrimAtPath(robot_path + '/' + name)
            # Undo current finger closure: planning always uses the 80 mm opening.
            finger = cache.GetLocalToWorldTransform(body) * inverse
            offset = np.array([0., sign*.04 - units*finger.ExtractTranslation()[1], 0.])
            for prim in Usd.PrimRange(body):
                if not prim.IsA(UsdGeom.Cube) or '/collisions/' not in str(prim.GetPath()):
                    continue
                transform = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
                rows = transform[:3, :3]
                lengths = np.linalg.norm(rows, axis=1)
                center = transform[3, :3]*units + offset
                half = .5*UsdGeom.Cube(prim).GetSizeAttr().Get()*lengths*units
                self.boxes.append((center, half, rows/lengths[:, None]))
        self.margin = margin
        # Inscribed eight-sided proxies can omit several mm of a curved rim.
        # Keep the intended object's tighter opening usable by the open fingers.
        self.other_margin = other_margin
        self._message = None

    def _update(self, message):
        if message is self._message:
            return
        parts, owners = [], []
        for marker in message.markers:
            if marker.type != 11 or marker.action != 0:
                continue
            p, q, s = marker.pose.position, marker.pose.orientation, marker.scale
            vertices = np.asarray([(v.x, v.y, v.z) for v in marker.points])
            rotation = _rotation([q.x, q.y, q.z, q.w])
            vertices = (vertices*[s.x, s.y, s.z]) @ rotation.T + [p.x, p.y, p.z]
            parts.append(vertices.reshape(-1, 3, 3))
            owners.extend([marker.ns] * (len(vertices)//3))
        self.triangles = np.concatenate(parts) if parts else np.empty((0, 3, 3))
        self.lower = self.triangles.min(axis=1)
        self.upper = self.triangles.max(axis=1)
        self.owners = np.asarray(owners)
        self._message = message

    def choose(self, name, pose, message):
        """Keep cup fingers radial; allow alternate infuser yaws for clearance."""
        if name not in ('tea_cup', 'tea_infuser'):
            return pose
        self._update(message)
        pose = np.asarray(pose, dtype=float)
        margins = np.where(self.owners == name, self.margin, self.other_margin)
        angles = (0.,) if name == 'tea_cup' else (0., -math.pi/4, math.pi/4)
        for angle in angles:
            result = pose.copy()
            x, y, z, w = pose[3:]
            c, s = math.cos(angle/2), math.sin(angle/2)
            result[3:] = [c*x-s*y, s*x+c*y, c*z+s*w, c*w-s*z]
            rotation = _rotation(result[3:])
            for center, half, axes in self.boxes:
                origin = result[:3] + center @ rotation.T
                world_axes = axes @ rotation.T
                extent = np.abs(world_axes.T) @ half + max(self.margin, self.other_margin)
                nearby = np.all(self.lower <= origin + extent, axis=1) & np.all(
                    self.upper >= origin - extent, axis=1)
                triangles = (self.triangles[nearby] - origin) @ world_axes.T
                if _intersects_box(triangles, half, margins[nearby]):
                    break
            else:
                return result
        # Retain the requested geometric target when all three alternatives hit.
        return pose

def lathe(profile, sides=12):
    """Revolve a short (radius, height) profile around native Y, without zero-area faces."""
    angle = np.arange(sides)*2*np.pi/sides
    rings = [np.array([[0., height, 0.]]) if radius == 0 else
             np.column_stack((radius*np.cos(angle), np.full(sides, height), radius*np.sin(angle)))
             for radius, height in profile]
    triangles = []
    for a, b in zip(rings[:-1], rings[1:]):
        for k in range(sides):
            j = (k+1) % sides
            if len(a) == 1:
                triangles.append([a[0], b[k], b[j]])
            elif len(b) == 1:
                triangles.append([a[k], b[0], a[j]])
            else:
                triangles.extend(([a[k], b[k], b[j]], [a[k], b[j], a[j]]))
    return np.asarray(triangles).reshape(-1, 3)

def tube(path, radius, sides=6):
    """A capped polygon tube along a short centreline."""
    path = np.asarray(path, dtype=float)
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    reference = np.eye(3)[np.argmin(abs(tangent.mean(axis=0)))]
    u = np.cross(tangent, reference)
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(tangent, u)
    angle = np.arange(sides)*2*np.pi/sides
    rings = path[:, None, :] + radius*(np.cos(angle)[None, :, None]*u[:, None, :] +
                                       np.sin(angle)[None, :, None]*v[:, None, :])
    faces = []
    for a, b in zip(rings[:-1], rings[1:]):
        for k in range(sides):
            j = (k+1) % sides
            faces.extend(([a[k], a[j], b[j]], [a[k], b[j], b[k]]))
    for k in range(1, sides-1):
        faces.extend(([rings[0, 0], rings[0, k+1], rings[0, k]],
                      [rings[-1, 0], rings[-1, k], rings[-1, k+1]]))
    return np.asarray(faces).reshape(-1, 3)

def abstract_object(name):
    """Small semantic proxies fitted once to these assets' native coordinates."""
    if name == 'tea_cup':
        # Hollow tapered cylinder: bottom, outer wall, rim, inner wall, floor.
        body = lathe([(0, 0), (30, 0), (40, 84.95), (35, 84.95), (26, 10), (0, 10)], 8)
        path = np.array([(30, 23), (54, 35), (56, 57), (34.5, 68)])
        radial = np.array([.924402, 0., .381420])
        handle = tube(path[:, :1]*radial + path[:, 1:]*np.array([0., 1., 0.]), 5.5, 3)
        return np.concatenate((body, handle)) + [-9.00055, 0., 0.]
    if name == 'blue_ceramic_plate':
        profile = [(0, -12.19), (16, -12.98), (48.5, 13.5), (16, -6.47), (0, -7.94393)]
        mesh = lathe(profile, 8)[:, [0, 2, 1]] + [0., 48.97919, 0.]
        return mesh.reshape(-1, 3, 3)[:, [0, 2, 1]].reshape(-1, 3)
    if name == 'tea_infuser':
        # Current native-Y asset: holder, thin stem and oval grip (60 triangles).
        holder = lathe([(0, 0), (16.14074707, 1.5), (11.55, 16), (0, 25.25)], 8)
        holder[:, 2] *= 16.15982056/16.14074707
        stem = tube([[0, 24.5, 0], [0, 77.4, 0]], 1.10, 4)
        grip = lathe([(0, 75.99688477), (5.293, 83.3),
                      (5.293, 90.64), (0, 97.94311523)], 4)
        grip[:, 2] *= 5.303/5.293
        return np.concatenate((holder, stem, grip))
    return None

def triangulate(counts, indices, holes=()):
    """Fan triangulation of convex collider faces, retaining open cavities."""
    faces, start = [], 0
    holes = set(holes)
    for number, count in enumerate(counts):
        face = indices[start:start + count]
        if number not in holes:
            faces.extend((face[0], face[k], face[k+1]) for k in range(1, count-1))
        start += count
    if start != len(indices):
        raise ValueError("Collider face counts and indices disagree")
    return np.asarray(faces, dtype=np.int64).reshape(-1, 3)

class CollisionMeshes:
    def __init__(self, stage):
        self.stage = stage
        self.cache = {}
        self.listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, self._changed, stage)

    def _changed(self, notice, _stage):
        # Physics updates object-root poses every step; only geometry/child
        # transforms invalidate topology. Root scale is handled separately.
        geometry = {'points', 'faceVertexCounts', 'faceVertexIndices', 'holeIndices',
                    'orientation', 'physics:collisionEnabled', 'physics:approximation'}
        for path in notice.GetResyncedPaths():
            for root in tuple(self.cache):
                if path.HasPrefix(root) or root.HasPrefix(path):
                    self.cache.pop(root, None)
        for path in notice.GetChangedInfoOnlyPaths():
            name = path.name
            if name not in geometry and not name.startswith(('xformOp:', 'xformOpOrder', 'physxConvex')):
                continue
            prim_path = path.GetPrimPath()
            for root in tuple(self.cache):
                if prim_path.HasPrefix(root) and (prim_path != root or name in geometry):
                    self.cache.pop(root, None)

    def _source(self, prim):
        mesh = UsdGeom.Mesh(prim)
        if not mesh:
            raise ValueError(f"Expected a mesh collider at {prim.GetPath()}")
        points = mesh.GetPointsAttr().Get()
        approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
        if approximation in ('convexHull', 'convexDecomposition') and (
                len(points) > 4096 or approximation == 'convexDecomposition'):
            # Export PhysX's small cooked hull, not the million-point scan.
            from omni.physx import get_physx_cooking_interface
            from omni.physx.bindings._physx import PhysxCollisionRepresentationResult
            triangles = []

            def cooked(result, convexes):
                if result != PhysxCollisionRepresentationResult.RESULT_VALID:
                    raise ValueError(f"Could not read collision hull at {prim.GetPath()}")
                for convex in convexes:
                    vertices = np.asarray([(v.x, v.y, v.z) for v in convex.vertices])
                    counts = [p.num_vertices for p in convex.polygons]
                    indices = [i for p in convex.polygons for i in
                               convex.indices[p.index_base:p.index_base+p.num_vertices]]
                    triangles.append(vertices[triangulate(counts, indices)].reshape(-1, 3))

            get_physx_cooking_interface().request_convex_collision_representation(
                stage_id=UsdUtils.StageCache.Get().GetId(self.stage).ToLongInt(),
                collision_prim_id=PhysicsSchemaTools.sdfPathToInt(prim.GetPath()),
                run_asynchronously=False, on_result=cooked)
            if not triangles:
                raise ValueError(f"No collision hull at {prim.GetPath()}")
            return np.concatenate(triangles)
        vertices = np.asarray(points, dtype=np.float64)
        faces = triangulate(mesh.GetFaceVertexCountsAttr().Get(),
                            mesh.GetFaceVertexIndicesAttr().Get(), mesh.GetHoleIndicesAttr().Get())
        if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
            faces = faces[:, [0, 2, 1]]
        return vertices[faces].reshape(-1, 3)

    def _build(self, root, xforms):
        from visualization_msgs.msg import Marker
        prim = self.stage.GetPrimAtPath(root)
        inverse = xforms.GetLocalToWorldTransform(prim).GetInverse()
        parts = []
        proxy = abstract_object(root.name)
        if proxy is not None:
            # The fitted coordinates belong to the imported visual mesh; retain
            # child offsets/rotations as well as the object's root transform.
            child = self.stage.GetPrimAtPath(root.AppendChild('meshes_0_'))
            if not child:
                raise ValueError(f"Missing source mesh for abstract object {root}")
            transform = np.asarray(xforms.GetLocalToWorldTransform(child) * inverse)
            parts.append(proxy @ transform[:3, :3] + transform[3, :3])
        else:
            for child in Usd.PrimRange(prim):
                if not child.IsActive() or not child.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                if not UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Get():
                    continue
                points = self._source(child)
                transform = np.asarray(xforms.GetLocalToWorldTransform(child) * inverse)
                parts.append(points @ transform[:3, :3] + transform[3, :3])
            # Simple visual-only objects (such as the disk) still need a ROS mesh.
            if not parts and prim.IsA(UsdGeom.Mesh) and not prim.HasAPI(UsdPhysics.CollisionAPI):
                parts.append(self._source(prim))
        if not parts:
            raise ValueError(f"No enabled collision meshes under {root}")
        vertices = np.concatenate(parts)
        if not np.isfinite(vertices).all():
            raise ValueError(f"Invalid collision vertices under {root}")
        marker = Marker()
        marker.ns = root.name
        marker.type, marker.action = Marker.TRIANGLE_LIST, Marker.ADD
        marker.scale.x = marker.scale.y = marker.scale.z = 1.
        marker.color.r, marker.color.g, marker.color.b = COLORS.get(root.name, (.4, .65, .8))
        marker.color.a = 1.
        return {'vertices': vertices, 'scale': None, 'marker': marker}

    def message(self, paths, poses, xforms, units):
        from geometry_msgs.msg import Point
        from visualization_msgs.msg import MarkerArray
        message = MarkerArray()
        for index, path in enumerate(paths):
            entry = self.cache.get(path)
            if entry is None:
                entry = self.cache[path] = self._build(path, xforms)
            world = xforms.GetLocalToWorldTransform(self.stage.GetPrimAtPath(path))
            # Marker pose carries rotation/translation. Bake ALL imported and
            # parent scaling into the local vertices exactly once.
            affine = np.asarray(world * world.RemoveScaleShear().GetInverse())
            affine *= units
            old = entry['scale']
            marker = entry['marker']
            if old is None or not np.allclose(affine, old, rtol=1e-5, atol=1e-10):
                vertices = entry['vertices'] @ affine[:3, :3] + affine[3, :3]
                marker.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in vertices]
                entry['scale'] = affine
            marker.id = index
            marker.header = poses.header
            marker.pose = poses.poses[index]
            message.markers.append(marker)
        return message

    def close(self):
        self.listener.Revoke()
        self.cache.clear()

def configure_grasp(stage, robot_path):
    """Give finger pads rubber friction and report their physical contacts."""
    from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade

    material = UsdShade.Material.Define(stage, "/FR3GraspMaterial")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(1.)
    physics.CreateDynamicFrictionAttr(.8)
    physics.CreateRestitutionAttr(0.)
    for name in ("fr3_leftfinger", "fr3_rightfinger"):
        body = stage.GetPrimAtPath(robot_path + "/" + name)
        PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.)
        for prim in Usd.PrimRange(body):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    material, UsdShade.Tokens.strongerThanDescendants, "physics")

class Gripper:
    def __init__(self, controller, robot_path):
        import omni.physx
        from pxr import PhysicsSchemaTools
        from rclpy.task import Future
        from std_srvs.srv import Trigger
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

        self.controller = controller
        self.fingers = np.array([controller.view.shared_metatype.dof_names.index(
            "fr3_finger_joint" + str(i)) for i in (1, 2)])
        self.actor_ids = {PhysicsSchemaTools.sdfPathToInt(robot_path + "/" + name): i
                          for i, name in enumerate(("fr3_leftfinger", "fr3_rightfinger"))}
        self.object_ids = {PhysicsSchemaTools.sdfPathToInt("/World/" + name): name
                           for name in GRASP_FORCE}
        self.contacts = {}
        self.pending = self.held = None
        self.payload_mass = 0.
        self.payload_offset = np.zeros(3)
        self.dt = .001
        self.Future = Future
        self.Trajectory, self.Point = JointTrajectory, JointTrajectoryPoint
        self.publisher = controller.node.create_publisher(
            JointTrajectory, "/fr3/gripper_controller/joint_trajectory", 1)
        for name in GRASP_FORCE:
            controller.node.create_service(Trigger, "/fr3/grasp/" + name,
                self._grasp_callback(name), callback_group=controller.switch_group)
        controller.node.create_service(Trigger, "/fr3/release", self._release,
                                       callback_group=controller.switch_group)
        self.subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._contact)

    def _contact(self, headers, data):
        if self.pending is None and self.held is None:
            return
        now = self.controller._simulation_time()
        current = {}
        for header in headers:
            a, b = header.actor0, header.actor1
            if a in self.actor_ids and b in self.object_ids:
                finger, name = self.actor_ids[a], self.object_ids[b]
            elif b in self.actor_ids and a in self.object_ids:
                finger, name = self.actor_ids[b], self.object_ids[a]
            else:
                continue
            force = sum(abs(np.dot(data[i].impulse, data[i].normal)) for i in range(
                header.contact_data_offset, header.contact_data_offset + header.num_contact_data)) / self.dt
            if force > .05:
                key = (name, finger)
                current[key] = current.get(key, 0.) + force
        for key, force in current.items():
            self.contacts[key] = now, force

    def _grasp_callback(self, name):
        async def callback(_request, response):
            return await self._command(name, response)
        return callback

    async def _release(self, _request, response):
        return await self._command(None, response)

    def _held_forces(self):
        if self.held is None:
            return []
        now = self.controller._simulation_time()
        contacts = [self.contacts.get((self.held, i), (-1., 0.)) for i in (0, 1)]
        q = self.controller.view.get_dof_positions()[0, self.fingers]
        # External finger trajectories bypass /release; reconcile the real grip.
        if np.max(abs(q-.04)) < .0005 or all(now-stamp > .1 for stamp, _ in contacts):
            self.held = None
            self.payload_mass = 0.
            self.contacts.clear()
            return []
        return [float(force) if now-stamp < .025 else 0. for stamp, force in contacts]

    async def _command(self, name, response):
        if self.pending is not None:
            response.success, response.message = False, "Gripper command already in progress"
            return response
        if self.controller.closed:
            response.success, response.message = False, "Scene is closing"
            return response
        forces = self._held_forces() if name else []
        if forces:
            width = float(self.controller.view.get_dof_positions()[0, self.fingers].sum())
            response.success = name == self.held and min(forces) > .2 and width > .001
            response.message = json.dumps(dict(object=name, width=width,
                force_n=GRASP_FORCE[name], contact_force_n=forces,
                release_offset_tcp=self._payload(name))) if response.success else (
                "Release the held object before grasping another object" if name != self.held
                else "Held-object contact is not currently confirmed; retry grasp")
            return response
        self.payload_mass = 0.
        self.held = None
        self.contacts.clear()
        force = GRASP_FORCE[name] if name else SETTINGS["robot"]["finger_max_force"]
        limits = self.controller.view.get_dof_max_forces().copy()
        limits[0, self.fingers] = force
        self.controller.view.set_dof_max_forces(limits, self.controller.indices)
        message = self.Trajectory()
        message.joint_names = ["fr3_finger_joint1", "fr3_finger_joint2"]
        start = self.Point()
        start.positions = self.controller.view.get_dof_positions()[0, self.fingers].astype(float).tolist()
        start.velocities = [0., 0.]
        end = self.Point()
        end.positions = [0., 0.] if name else [.04, .04]
        end.velocities = [0., 0.]
        # Smooth opening/closure at <= 8 cm/s per finger, independent of the arm.
        duration = max(.25, 1.875 * max(abs(np.array(start.positions)-end.positions)) / .08)
        end.time_from_start.sec, end.time_from_start.nanosec = divmod(
            round(duration*1e9), 1_000_000_000)
        message.points = [start, end]
        if name is None and np.max(abs(np.asarray(start.positions)-.04)) < .0005:
            # Keep an open target active, but don't wait on solver jitter.
            self.publisher.publish(message)
            response.success = True
            response.message = json.dumps(dict(object=None, width=sum(start.positions),
                force_n=force, contact_force_n=[], release_offset_tcp=[0., 0., 0.]))
            return response
        future = self.Future()
        self.pending = dict(name=name, force=force, future=future, start=time.monotonic(), stable=None)
        self.publisher.publish(message)
        result = await future
        response.success, response.message = result
        return response

    def step(self, dt):
        self.dt = dt
        self._held_forces()
        if self.pending is None:
            return
        state = self.pending
        name = state['name']
        q = self.controller.view.get_dof_positions()[0, self.fingers].astype(float)
        width = float(q.sum())
        now = self.controller._simulation_time()
        forces = [self.contacts.get((name, i), (-1., 0.)) for i in (0, 1)]
        contact = all(now-stamp < .025 and force > .2 for stamp, force in forces)
        reached = contact and width > .001 if name else np.max(abs(q-.04)) < .0005
        if reached:
            if state['stable'] is None:
                state['stable'] = now
                state['aperture'] = [width, width]
            low, high = state['aperture']
            state['aperture'] = [min(low, width), max(high, width)]
            # Judge real opening motion, not noisy solver velocities: retain
            # bilateral contact and <=0.5 mm aperture variation for 100 ms.
            if state['aperture'][1]-state['aperture'][0] > .0005:
                state['stable'] = now
                state['aperture'] = [width, width]
            if now-state['stable'] >= .1:
                self.held = name
                offset = self._payload(name) if name else [0., 0., 0.]
                self._finish(True, dict(object=name, width=width, force_n=state['force'],
                    contact_force_n=[float(f[1]) for f in forces] if name else [],
                    release_offset_tcp=offset))
                return
        else:
            state['stable'] = None
        if time.monotonic()-state['start'] > 25:
            self._finish(False, (f"Grasp not confirmed for {name}: width={1000*width:.1f} mm, "
                f"finger contacts={[round(float(f[1]), 2) for f in forces]} N") if name else "Gripper did not open")

    def _payload(self, name):
        import omni.usd
        from pxr import Usd, UsdGeom, UsdPhysics
        stage = omni.usd.get_context().get_stage()
        root = stage.GetPrimAtPath('/World/' + name)
        masses = [UsdPhysics.MassAPI(p).GetMassAttr().Get() for p in Usd.PrimRange(root)
                  if p.HasAPI(UsdPhysics.MassAPI)]
        self.payload_mass = sum(m for m in masses if m and m > 0)
        center = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render']).ComputeWorldBound(root).ComputeAlignedRange().GetMidpoint()
        tcp_path = self.controller.view.shared_metatype.link_names[self.controller.tcp]
        tcp = stage.GetPrimAtPath(self.controller.robot_path + '/' + tcp_path)
        xforms = UsdGeom.XformCache()
        self.payload_offset = np.array(xforms.GetLocalToWorldTransform(tcp).GetInverse().Transform(center))
        if name != 'tea_infuser':
            return [0., 0., 0.]
        # Keep the holder centre separate from the COM used for gravity support.
        # Capture the measured grasp: visual import scales and finger offsets matter.
        mesh = stage.GetPrimAtPath('/World/tea_infuser/meshes_0_')
        world = np.asarray(xforms.GetLocalToWorldTransform(mesh))
        holder = (np.array([0., 12.625, 0.]) @ world[:3, :3] +
                  world[3, :3]) * UsdGeom.GetStageMetersPerUnit(stage)
        pose = self.controller.view.get_link_transforms()[0, self.controller.tcp].astype(float)
        delta, v, w = holder-pose[:3], -pose[3:6], pose[6]
        return (delta + 2*np.cross(v, w*delta + np.cross(v, delta))).tolist()

    def payload_torque(self, pose, jacobian):
        # Support the external rigid object's weight at its captured COM offset.
        q = pose[3:]
        offset = self.payload_offset + 2*np.cross(q[:3],
            q[3]*self.payload_offset + np.cross(q[:3], self.payload_offset))
        force = np.array([0., 0., 9.81 * self.payload_mass])
        return jacobian.T @ np.r_[force, np.cross(offset, force)]

    def _finish(self, success, result):
        pending, self.pending = self.pending, None
        pending['future'].set_result((success, json.dumps(result) if success else result))

    def close(self):
        self.subscription = None
        if self.pending:
            self._finish(False, 'Simulation stopped before gripper completion')
        self.held = None
        self.payload_mass = 0.

class CartesianImpedanceController:
    def __init__(self, robot_path, stage_id):
        import omni.physics.tensors as tensors
        import rclpy
        from controller_manager_msgs.msg import ControllerManagerActivity
        from controller_manager_msgs.srv import ListControllers, SwitchController
        from geometry_msgs.msg import PoseStamped
        from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager
        from rclpy.context import Context
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from rclpy.signals import SignalHandlerOptions
        from std_srvs.srv import SetBool, Trigger

        self.callback = None
        self.gripper = None
        self.robot_path = robot_path
        self.context = Context()
        self.node = self.executor = None
        self.enabled = self.owner_active = False
        self.reference = self.target = None
        self.controller_states = {}
        self.activity_epoch = -1
        self._simulation_time = SimulationManager.get_simulation_time
        self.switching = self.closed = False
        self.switch_future = None
        self.last_error = None
        self._publish_elapsed = 0.
        self._ros_elapsed = 0.
        self._PoseStamped = PoseStamped
        self.sim = tensors.create_simulation_view("numpy", stage_id=stage_id)
        self.view = self.sim.create_articulation_view(robot_path)
        meta = self.view.shared_metatype
        if self.view.count != 1 or not meta.fixed_base:
            raise ValueError("Cartesian impedance requires one fixed-base FR3")
        self.arm = np.array([meta.dof_names.index(f"fr3_joint{i}") for i in range(1, 8)])
        self.tcp = meta.link_names.index("fr3_hand_tcp")
        self.base = meta.link_names.index("fr3_link0")
        # PhysX's Jacobian is at each body's COM. The TCP body has zero COM.
        if np.linalg.norm(self.view.get_coms()[0, self.tcp, :3]) > 1e-7:
            raise ValueError("fr3_hand_tcp must have its COM at the TCP origin")
        self.effort_limits = self.view.get_dof_max_forces()[0, self.arm].astype(float)
        if not np.all(np.isfinite(self.effort_limits)) or np.any(self.effort_limits <= 0):
            raise ValueError("FR3 effort limits must be finite and positive")
        self.forces = np.zeros((1, self.view.max_dofs), dtype=np.float32)
        self.indices = np.array([0], dtype=np.uint32)
        self.previous_torque = np.zeros(7)
        limits = self.view.get_dof_limits()[0, self.arm].astype(float)
        self.model = {"lower": limits[:, 0].tolist(), "upper": limits[:, 1].tolist(),
                      "velocity": self.view.get_dof_max_velocities()[0, self.arm].astype(float).tolist()}
        try:
            rclpy.init(context=self.context, signal_handler_options=SignalHandlerOptions.NO)
            self.node = rclpy.create_node("cartesian_impedance", namespace="/fr3", context=self.context)
            defaults = {"velocity_feedforward": 0.0, "max_linear_acceleration": 0.0,
                        **SETTINGS["cartesian_impedance"]}
            self.settings = {name: self.node.declare_parameter(name, value).value
                             for name, value in defaults.items()}
            self.law = self._make_law(self.settings)
            self.node.add_on_set_parameters_callback(self._parameters)
            self.node.create_subscription(PoseStamped, PREFIX + "/target_pose", self._target, 1)
            self.node.create_subscription(ControllerManagerActivity, "/fr3/controller_manager/activity",
                self._activity, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.node.create_service(SetBool, PREFIX + "/enable", self._enable)
            self._SwitchController = SwitchController
            self._ListControllers = ListControllers
            self.switch_client = self.node.create_client(SwitchController, "/fr3/controller_manager/switch_controller")
            self.list_client = self.node.create_client(ListControllers, "/fr3/controller_manager/list_controllers")
            # An awaiting service must not block its client's response callbacks.
            self.switch_group = ReentrantCallbackGroup()
            for mode in ARM_CONTROLLERS:
                self.node.create_service(Trigger, "/fr3/select_controller/" + mode,
                    self._switch_callback(mode), callback_group=self.switch_group)
            self.publisher = self.node.create_publisher(PoseStamped, PREFIX + "/current_pose", 1)
            self.executor = SingleThreadedExecutor(context=self.context)
            self.executor.add_node(self.node)
            self.gripper = Gripper(self, robot_path)
            # ros2_control writes at POST-step. Apply Cartesian efforts last at
            # PRE-step, after pending drive-gain switches, before integration.
            self.callback = SimulationManager.register_callback(
                self._step, SimulationEvent.PHYSICS_PRE_STEP, order=10000)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _make_law(settings):
        for name in ("filter_rate", "max_linear_speed", "max_angular_speed"):
            value = settings[name]
            if not math.isfinite(value) or value <= 0:
                raise ValueError(name + " must be finite and positive")
        if not math.isfinite(settings["damping_ratio"]) or settings["damping_ratio"] <= 0:
            raise ValueError("damping_ratio must be finite and positive")
        feedforward = settings.get("velocity_feedforward", 0.)
        if not math.isfinite(feedforward) or not 0 <= feedforward <= 1:
            raise ValueError("velocity_feedforward must be between zero and one")
        acceleration = settings.get("max_linear_acceleration", 0.)
        if not math.isfinite(acceleration) or acceleration < 0:
            raise ValueError("max_linear_acceleration must be finite and nonnegative")
        return CartesianImpedance(settings["stiffness"], settings["damping_ratio"],
                                  settings["nullspace_stiffness"])

    def _parameters(self, parameters):
        from rcl_interfaces.msg import SetParametersResult

        settings = dict(self.settings)
        settings.update({p.name: p.value for p in parameters if p.name in settings})
        try:
            law = self._make_law(settings)
        except (ValueError, TypeError) as error:
            return SetParametersResult(successful=False, reason=str(error))
        self.settings, self.law = settings, law
        if self.reference is not None:
            for name in ("filter_rate", "max_linear_speed", "max_angular_speed", "max_linear_acceleration"):
                setattr(self.reference, name, settings[name])
        return SetParametersResult(successful=True)

    def _activity(self, message):
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        if self.closed or stamp <= self.activity_epoch:
            return
        self.activity_epoch = stamp
        self.controller_states = {c.name: c.state.label for c in message.controllers}
        was_active = self.owner_active
        self.owner_active = any(c.name == OWNER and c.state.id == 3 for c in message.controllers)
        if not self.owner_active:
            self.enabled = False
            self.reference = self.target = None
        elif not was_active:
            self._activate()

    def _switch_callback(self, mode):
        async def callback(_request, response):
            return await self._select_controller(mode, response)
        return callback

    async def _select_controller(self, mode, response):
        """One persistent controller-manager RPC; no process/discovery/settling."""
        if self.switching or self.closed:
            response.success = False
            response.message = "A controller switch is already in progress or the scene is closing"
            return response
        self.switching = True
        started = time.perf_counter()
        switch_seconds = 0.
        selected = ARM_CONTROLLERS[mode]
        try:
            if not self.controller_states:
                if not self.list_client.service_is_ready():
                    raise RuntimeError("Controller manager is not ready")
                self.switch_future = self.list_client.call_async(self._ListControllers.Request())
                result = await self.switch_future
                if self.closed:
                    return response
                self.controller_states = {c.name: c.state for c in result.controller}
            states = self.controller_states
            switched = states.get(selected) != "active"
            if switched:
                if states.get(selected) != "inactive" or not self.switch_client.service_is_ready():
                    raise RuntimeError(selected + " is not ready")
                request = self._SwitchController.Request(activate_controllers=[selected],
                    deactivate_controllers=[n for n in ARM_CONTROLLERS.values() if n != selected and states.get(n) == "active"],
                    strictness=self._SwitchController.Request.STRICT, activate_asap=True)
                request.timeout.sec = 2
                manager_start = time.perf_counter()
                # Retain Cartesian gravity hold until the manager commits.
                self.switch_future = self.switch_client.call_async(request)
                result = await self.switch_future
                switch_seconds = time.perf_counter() - manager_start
                if self.closed:
                    return response
                if not result.ok:
                    raise RuntimeError("Controller manager rejected the switch: " + result.message)
                # A delayed DDS snapshot from before this committed switch
                # must not re-enable the previous torque owner afterward.
                self.activity_epoch = max(self.activity_epoch, round(self._simulation_time() * 1e9))
                self.controller_states.update({n: "active" if n == selected else "inactive"
                                               for n in ARM_CONTROLLERS.values()})
            self.owner_active = selected == OWNER
            if self.owner_active:
                if not self.enabled:
                    self._activate()
            else:
                self.enabled = False
                self.reference = self.target = None
            pose = self.view.get_link_transforms()[0, self.tcp].astype(float)
            response.success = True
            response.message = json.dumps({**self.model, "mode": mode, "switched": switched,
                "switch_seconds": switch_seconds, "total_seconds": time.perf_counter() - started,
                "current_pose": np.r_[pose[:3], normalize_quaternion(pose[3:])].tolist()})
        except Exception as error:
            response.success = False
            response.message = str(error)
        finally:
            self.switching = False
            self.switch_future = None
        return response

    def _activate(self):
        pose = self.view.get_link_transforms()[0, self.tcp].astype(float)
        self.q_null = self.view.get_dof_positions()[0, self.arm].astype(float)
        self.reference = PoseReference(pose[:3], pose[3:],
            **{n: self.settings[n] for n in (
                "filter_rate", "max_linear_speed", "max_angular_speed", "max_linear_acceleration")})
        self.target = (pose[:3].copy(), normalize_quaternion(pose[3:]))
        # Start at gravity hold rather than ramping from zero against gravity.
        self.previous_torque = np.clip(self._bias(), -self.effort_limits, self.effort_limits)
        self.enabled = True

    def _enable(self, request, response):
        if not request.data:
            self.enabled = False
            self.reference = self.target = None
        elif not self.owner_active:
            response.success = False
            response.message = "Activate arm_cartesian_controller first"
            return response
        elif not self.enabled:
            self._activate()
        response.success = True
        response.message = "Cartesian impedance enabled" if self.enabled else "Cartesian impedance disabled"
        return response

    def _target(self, message):
        if not self.enabled:
            self.node.get_logger().warning("Select Cartesian mode before sending a target pose")
            return
        try:
            p, q = message.pose.position, message.pose.orientation
            position = np.array([p.x, p.y, p.z])
            quaternion = normalize_quaternion([q.x, q.y, q.z, q.w])
            if not np.all(np.isfinite(position)):
                raise ValueError("Target position must be finite")
            frame = message.header.frame_id
            if frame == "fr3_link0":
                base = self.view.get_link_transforms()[0, self.base].astype(float)
                bq = normalize_quaternion(base[3:])
                # Rotate a vector using a normalized xyzw quaternion.
                position = base[:3] + position + 2 * np.cross(
                    bq[:3], bq[3] * position + np.cross(bq[:3], position))
                quaternion = normalize_quaternion(_multiply(bq, quaternion))
            elif frame != "world":
                raise ValueError("Target frame_id must be world or fr3_link0")
            current = self.view.get_link_transforms()[0, self.tcp].astype(float)
            distance = np.linalg.norm(position - current[:3])
            angle = 2 * math.acos(min(1., abs(np.dot(quaternion, normalize_quaternion(current[3:])))))
            if distance > .15 or angle > math.pi / 3:
                raise ValueError("Target must be within 0.15 m and 60 degrees of the current TCP")
            self.target = position, quaternion
        except (ValueError, TypeError) as error:
            self.node.get_logger().warning("Rejected Cartesian target: " + str(error))

    def _bias(self):
        return (self.view.get_gravity_compensation_forces()[0, self.arm].astype(float)
                + self.view.get_coriolis_and_centrifugal_compensation_forces()[0, self.arm])

    def _step(self, dt, _context):
        from isaacsim.core.simulation_manager import SimulationManager

        if self.closed:
            return
        try:
            # Pose input and mode/parameter services only; torques stay in-process.
            # ROS pose/service work at 250 Hz; the torque servo remains 1 kHz.
            # DDS wait-set construction is expensive compared with the small
            # matrix calculation, and does not belong in every servo step.
            self._ros_elapsed += dt
            if self.switching or self._ros_elapsed >= .004:
                self._ros_elapsed %= .004
                for _ in range(3 if self.switching else 1):
                    self.executor.spin_once(timeout_sec=0)
            self.gripper.step(dt)
            pose = self.view.get_link_transforms()[0, self.tcp].astype(float)
            self._publish_elapsed += dt
            if self._publish_elapsed >= .01:
                self._publish_elapsed %= .01
                message = self._PoseStamped()
                message.header.frame_id = "world"
                stamp = round(SimulationManager.get_simulation_time() * 1e9)
                message.header.stamp.sec, message.header.stamp.nanosec = divmod(stamp, 1_000_000_000)
                p, q = message.pose.position, message.pose.orientation
                p.x, p.y, p.z = map(float, pose[:3])
                q.x, q.y, q.z, q.w = map(float, normalize_quaternion(pose[3:]))
                self.publisher.publish(message)
            if not self.enabled or not self.owner_active:
                return
            # A direct external switch to position must immediately win, even
            # before its ROS activity notification reaches this executor.
            if np.any(self.view.get_dof_stiffnesses()[0, self.arm] > 0):
                self.enabled = False
                self.reference = self.target = None
                return
            q = self.view.get_dof_positions()[0, self.arm].astype(float)
            dq = self.view.get_dof_velocities()[0, self.arm].astype(float)
            jacobian = self.view.get_jacobians()[0, self.tcp - 1][:, self.arm].astype(float)
            mass = self.view.get_generalized_mass_matrices()[0][np.ix_(self.arm, self.arm)].astype(float)
            previous_position = self.reference.position.copy()
            position, quaternion = self.reference.update(*self.target, dt)
            target_velocity = None
            if self.settings["velocity_feedforward"] and dt > 0:
                # Use the filtered, speed-bounded reference, never a raw jump.
                target_velocity = np.r_[(position-previous_position)/dt, np.zeros(3)]
                target_velocity *= self.settings["velocity_feedforward"]
            bias = self._bias()
            if self.gripper.payload_mass:
                bias += self.gripper.payload_torque(pose, jacobian)
            torque = self.law.torque(q, dq, pose[:3], pose[3:], jacobian,
                position, quaternion, self.q_null, bias, mass, dt, target_velocity)
            if not np.all(np.isfinite(torque)):
                raise ValueError("Non-finite Cartesian torque")
            # Franka-style 1000 Nm/s slew limit, scaled by actual physics dt.
            torque = np.clip(torque, -self.effort_limits, self.effort_limits)
            self.previous_torque += np.clip(torque - self.previous_torque, -1000 * dt, 1000 * dt)
            self.forces[0, self.arm] = self.previous_torque
            self.view.set_dof_actuation_forces(self.forces, self.indices)
        except Exception as error:
            self.enabled = False
            if str(error) != self.last_error:
                self.node.get_logger().error("Cartesian controller stopped: " + str(error))
                self.last_error = str(error)
            # Stop integrating if the torque loop fails rather than leaving a
            # stale effort on the robot. Play can still resume the scene.
            import omni.timeline
            omni.timeline.get_timeline_interface().pause()

    def close(self):
        from isaacsim.core.simulation_manager import SimulationManager

        self.enabled = False
        self.closed = True
        if self.gripper is not None:
            self.gripper.close()
        if self.switch_future is not None:
            self.switch_future.cancel()
        if self.callback is not None:
            SimulationManager.deregister_callback(self.callback)
            self.callback = None
        if self.executor is not None:
            self.executor.shutdown()
        if self.node is not None:
            self.node.destroy_node()
        self.context.try_shutdown()

class ScenePosePublisher:
    def __init__(self, stage):
        self.stage = stage
        self.on_init()

    def on_init(self):
        self._node = None
        self._context = None
        self._last_time = None
        self._error = None
        self._meshes = None
        self._executor = None
        self._pose_message = self._pose_received = None

    def _start_ros(self):
        # The existing FR3 autostart enables ROS before starting playback.
        # Use a private context so cleanup cannot shut down the controller.
        import rclpy
        from geometry_msgs.msg import Pose, PoseArray
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from rclpy.signals import SignalHandlerOptions
        from std_msgs.msg import Float64MultiArray, MultiArrayDimension, String
        from visualization_msgs.msg import MarkerArray

        self._Pose = Pose
        self._PoseArray = PoseArray
        self._String = String
        self._Float64MultiArray = Float64MultiArray
        self._MultiArrayDimension = MultiArrayDimension
        self._context = Context()
        try:
            rclpy.init(context=self._context, signal_handler_options=SignalHandlerOptions.NO)
            self._node = rclpy.create_node("scene_pose_publisher", namespace="/fr3", context=self._context)
            self._executor = SingleThreadedExecutor(context=self._context)
            self._executor.add_node(self._node)
            topic = SETTINGS['scene_objects']['pose_topic']
            self._node.create_subscription(PoseArray, topic, self._receive_object_poses, qos_profile_sensor_data)
            self._object_names_pub = self._node.create_publisher(String, "object_names", 1)
            self._object_pub = self._node.create_publisher(PoseArray, "object_poses", 1)
            self._object_box_pub = self._node.create_publisher(PoseArray, "object_box_poses", 1)
            self._grasp_pub = self._node.create_publisher(PoseArray, "object_grasp_poses", 1)
            self._object_dimensions_pub = self._node.create_publisher(Float64MultiArray, "object_dimensions", 1)
            self._mesh_pub = self._node.create_publisher(MarkerArray, "object_meshes", 1)
            self._meshes = CollisionMeshes(self.stage)
            self._grasp_clearance = GraspClearance(self.stage, SETTINGS["robot_prim_path"])
        except Exception:
            self.on_destroy()
            raise
        print("SCENE OBJECTS READY: /fr3/object_names, /fr3/object_poses, "
              "/fr3/object_box_poses, /fr3/object_grasp_poses, "
              "/fr3/object_dimensions and /fr3/object_meshes "
              "(world frame, metres).", flush=True)
        print(f"OBJECT GEOMETRY: waiting for world object poses on {topic}.", flush=True)

    def _receive_object_poses(self, message):
        count = len(SETTINGS['scene_objects']['paths'])
        if message.header.frame_id != 'world' or len(message.poses) != count:
            self._pose_message = self._pose_received = None
            self._node.get_logger().warning('Object geometry requires world poses in /fr3/object_names order.')
            return
        if self._pose_message is None or message.header.stamp != self._pose_message.header.stamp:
            self._pose_received = time.monotonic()
        self._pose_message = message

    def _selected_object_poses(self, header):
        result = self._PoseArray()
        result.header = copy.deepcopy(self._pose_message.header if self._pose_message else header)
        fresh = self._pose_message is not None and time.monotonic()-self._pose_received <= 2.
        for index in range(len(SETTINGS['scene_objects']['paths'])):
            values = np.full(7, np.nan)
            if fresh:
                source = self._pose_message.poses[index]
                p, q = source.position, source.orientation
                candidate = np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
                length = np.linalg.norm(candidate[3:])
                if np.isfinite(candidate).all() and math.isfinite(length) and length > 1e-12:
                    values = np.r_[candidate[:3], normalize_quaternion(candidate[3:])]
            pose = self._Pose()
            pose.position.x, pose.position.y, pose.position.z = map(float, values[:3])
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, values[3:])
            result.poses.append(pose)
        return result

    def _read_object(self, path, xforms, bounds, meters_per_unit):
        prim = self.stage.GetPrimAtPath(path)
        if not prim or not prim.IsActive() or not UsdGeom.Xformable(prim):
            raise ValueError(f"Missing object: {path}")
        # Include all descendant meshes, without applying the root transform twice.
        local = bounds.ComputeUntransformedBound(prim).ComputeAlignedRange()
        if local.IsEmpty():
            raise ValueError(f"No geometry to measure at {path}")
        transform = xforms.GetLocalToWorldTransform(prim)
        rotation = transform.RemoveScaleShear().ExtractRotationQuat().GetNormalized()
        xyz = rotation.GetImaginary()
        pose = self._Pose()
        pose.position.x, pose.position.y, pose.position.z = map(
            float, transform.ExtractTranslation() * meters_per_unit)
        pose.orientation.x, pose.orientation.y, pose.orientation.z = map(float, xyz)
        pose.orientation.w = float(rotation.GetReal())
        box_pose = self._Pose()
        box_pose.position.x, box_pose.position.y, box_pose.position.z = map(
            float, transform.Transform(local.GetMidpoint()) * meters_per_unit)
        box_pose.orientation = pose.orientation
        # A model's origin need not coincide with its geometry's centre.
        size = local.GetSize()
        dimensions = [float(size[i]) * transform.TransformDir(Gf.Vec3d.Axis(i)).GetLength()
                      * meters_per_unit for i in range(3)]
        if not all(math.isfinite(value) and value >= 0 for value in dimensions):
            raise ValueError(f"Invalid geometry dimensions at {path}")
        return pose, box_pose, dimensions

    def on_update(self, current_time, delta_time):
        from isaacsim.core.simulation_manager import SimulationManager

        now = SimulationManager.get_simulation_time()
        rate = SETTINGS["scene_objects"]["rate_hz"]
        try:
            if rate is None or not math.isfinite(rate) or rate <= 0:
                raise ValueError("scene_objects.rate_hz must be a positive number")
            if self._last_time is not None and 0 <= now - self._last_time < 1.0 / rate - 1e-9:
                return
            if self._node is None:
                self._start_ros()
            objects = [Sdf.Path(path) for path in SETTINGS["scene_objects"]["paths"]]
            time = Usd.TimeCode(now * self.stage.GetTimeCodesPerSecond())
            # Fresh caches reflect edits to geometry, children and parent transforms.
            xforms = UsdGeom.XformCache(time)
            bounds = UsdGeom.BBoxCache(time, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            units = UsdGeom.GetStageMetersPerUnit(self.stage)
            poses = self._PoseArray()
            poses.header.frame_id = "world"
            nanoseconds = round(now * 1_000_000_000)
            poses.header.stamp.sec, poses.header.stamp.nanosec = divmod(nanoseconds, 1_000_000_000)
            boxes = self._PoseArray()
            boxes.header = poses.header
            dimensions = self._Float64MultiArray()
            dimensions.layout.dim = [
                self._MultiArrayDimension(label="objects", size=len(objects), stride=3 * len(objects)),
                self._MultiArrayDimension(label="xyz", size=3, stride=3),
            ]
            for path in objects:
                pose, box_pose, size = self._read_object(path, xforms, bounds, units)
                poses.poses.append(pose)
                boxes.poses.append(box_pose)
                dimensions.data.extend(size)
            # Ground truth is independent of the selected planning pose. Publish
            # it first so localisation can relay it without a startup dependency.
            names = self._String(data=json.dumps([path.name for path in objects]))
            self._object_names_pub.publish(names)
            self._object_pub.publish(poses)
            self._executor.spin_once(timeout_sec=0)
            selected = self._selected_object_poses(poses.header)
            grasps = self._PoseArray()
            grasps.header = boxes.header = selected.header
            for index, path in enumerate(objects):
                root = self.stage.GetPrimAtPath(path)
                inverse = xforms.GetLocalToWorldTransform(root).RemoveScaleShear().GetInverse()
                source = self.stage.GetPrimAtPath(path.AppendChild('meshes_0_'))
                if path.name in ('tea_cup', 'tea_infuser') and not source:
                    raise ValueError(f"Missing source mesh for grasp target {path}")
                # Remove USD world placement, retaining all local model offsets
                # and scale. The subscribed pose provides the new placement.
                local = np.array(xforms.GetLocalToWorldTransform(source if source else root) * inverse)
                local[:, :3] *= units
                p = boxes.poses[index].position
                center = np.asarray(inverse.Transform(Gf.Vec3d(p.x/units, p.y/units, p.z/units))) * units
                p, q = selected.poses[index].position, selected.poses[index].orientation
                values = np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
                if np.isfinite(values).all():
                    center, target = place_object_geometry(path.name, local, center, values)
                else:
                    center, target = np.full(3, np.nan), np.full(7, np.nan)
                box = boxes.poses[index]
                box.position.x, box.position.y, box.position.z = map(float, center)
                box.orientation = copy.deepcopy(q)
                grasp = self._Pose()
                grasp.position.x, grasp.position.y, grasp.position.z = map(float, target[:3])
                grasp.orientation.x, grasp.orientation.y, grasp.orientation.z, grasp.orientation.w = map(float, target[3:])
                grasps.poses.append(grasp)
            # Cached low-poly proxies are small enough to accompany every pose.
            meshes = self._meshes.message(objects, selected, xforms, units)
            for marker, grasp in zip(meshes.markers, grasps.poses):
                marker.action = marker.ADD if math.isfinite(grasp.position.x) else marker.DELETE
                if marker.action == marker.DELETE:
                    marker.pose = self._Pose()
                    marker.pose.orientation.w = 1.
            for path, grasp in zip(objects, grasps.poses):
                p, q = grasp.position, grasp.orientation
                if not math.isfinite(p.x):
                    continue
                target = self._grasp_clearance.choose(path.name,
                    [p.x, p.y, p.z, q.x, q.y, q.z, q.w], meshes)
                q.x, q.y, q.z, q.w = map(float, target[3:])
            # All arrays share the relationship order and are validated before publishing.
            self._object_box_pub.publish(boxes)
            self._grasp_pub.publish(grasps)
            self._object_dimensions_pub.publish(dimensions)
            self._mesh_pub.publish(meshes)
            self._last_time = now
            self._error = None
        except Exception as exc:
            if str(exc) != self._error:
                carb.log_error(f"Scene pose publisher: {exc}")
                self._error = str(exc)

    def on_stop(self):
        self._last_time = None
        self._pose_message = self._pose_received = None

    def on_destroy(self):
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None
        if self._meshes is not None:
            self._meshes.close()
            self._meshes = None
        if self._node is not None:
            self._node.destroy_node()
            self._node = None
        if self._context is not None:
            self._context.try_shutdown()
            self._context = None

def _configure_robot(stage, robot_path):
    """Configure arm torque control and gripper position drives in a session layer."""
    import yaml
    from pxr import Gf, PhysxSchema, Usd, UsdPhysics

    physics = SETTINGS["robot"]
    robot = stage.GetPrimAtPath(robot_path)
    if not robot.IsValid():
        raise ValueError(f"No robot at {robot_path}; copy its full prim path from the Stage panel")
    prims = list(Usd.PrimRange(robot))
    for name in JOINTS:
        matches = [prim for prim in prims if prim.GetName() == name]
        if len(matches) != 1 or not matches[0].HasAPI(UsdPhysics.DriveAPI, "angular"):
            raise ValueError(f"Expected one driven {name} under {robot_path}")
    roots = [prim for prim in prims if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise ValueError(f"Expected one articulation root under {robot_path}, found {len(roots)}")
    bodies, gains = [], {}
    for prim in prims:
        if prim.GetName() in FINGER_JOINTS:
            if not prim.IsA(UsdPhysics.PrismaticJoint):
                raise ValueError(f"Expected a prismatic finger joint: {prim.GetPath()}")
            # Command both fingers symmetrically and report both measured states.
            prim.RemoveAPI(PhysxSchema.PhysxMimicJointAPI, "rotX")
            drive = UsdPhysics.DriveAPI.Apply(prim, "linear")
            drive.CreateStiffnessAttr(physics["drive_stiffness"])
            drive.CreateDampingAttr(physics["drive_damping"])
            drive.CreateMaxForceAttr(physics["finger_max_force"])
            drive.CreateTypeAttr("force")
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            if prim.GetName() in ("fr3_link8", "fr3_hand_tcp"):
                # Coordinate frames have no physical mass; avoid PhysX's 1 kg fallback.
                mass = UsdPhysics.MassAPI.Apply(prim)
                mass.CreateMassAttr(physics["frame_mass"])
                mass.CreateDiagonalInertiaAttr(Gf.Vec3f(physics["frame_inertia"]))
            body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            body.CreateDisableGravityAttr(True)  # Only during controller startup.
            bodies.append(body)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            phys = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            phys.CreateSolverPositionIterationCountAttr(physics["solver_position_iterations"])
            phys.CreateSolverVelocityIterationCountAttr(physics["solver_velocity_iterations"])
            phys.CreateEnabledSelfCollisionsAttr(True)
        if prim.GetName() in JOINTS:
            i = JOINTS.index(prim.GetName())
            drive = UsdPhysics.DriveAPI(prim, "angular")
            limit = float(drive.GetMaxForceAttr().Get())
            # The backend caches these for position mode and sets BOTH gains to
            # zero while effort mode is active. ROS effort PID gains stay below.
            drive.GetStiffnessAttr().Set(physics["drive_stiffness"])
            drive.GetDampingAttr().Set(physics["drive_damping"])
            drive.GetTypeAttr().Set("force")
            gains[JOINTS[i]] = dict(u_clamp_max=limit)
    if len(gains) != 7:
        raise RuntimeError("Expected all seven FR3 arm joints")
    # The wrist and palm form one rigid assembly through dummy fr3_link8.
    wrist = stage.GetPrimAtPath(robot_path + "/fr3_link7")
    UsdPhysics.FilteredPairsAPI.Apply(wrist).CreateFilteredPairsRel().AddTarget(
        robot_path + "/fr3_hand")
    with open(CONTROLLER_CONFIG) as stream:
        config = yaml.safe_load(stream)
    # Keep asset-derived effort saturation exactly as in the original controller.
    configured_gains = config[NS + "/arm_controller"]["ros__parameters"]["gains"]
    for joint, values in gains.items():
        limit = values["u_clamp_max"]
        configured_gains[joint].update(i_clamp_max=limit, i_clamp_min=-limit,
                                       u_clamp_max=limit, u_clamp_min=-limit)
    configure_grasp(stage, robot_path)
    fd, config_path = tempfile.mkstemp(prefix="fr3_", suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        yaml.safe_dump(config, f)
    return bodies, config_path

def _setup_control(stage, robot_path, config_path):
    """Keep the arm/hand fixed links when exporting Isaac 6.1's control URDF."""
    from isaacsim.asset.exporter.urdf.converter.usd_to_urdf import UsdToUrdfConverter
    from isaacsim.ros2.control import urdf_synth
    from isaacsim.ros2.control.bindings import _isaacsim_ros2_control as backend

    def postprocess(root):
        # Isaac 6.1's default pruning starts a second tree at the finger joints,
        # dropping the fixed arm-to-hand link. Start from the first arm joint;
        # following all descendants retains the complete nine-joint robot.
        urdf_synth._prune_to_control_tree(root, [JOINTS[0]])
        urdf_synth._fix_joint_limits(root)
        urdf_synth._fix_root_link_inertia(root)
        block = urdf_synth.synthesize_hardware_block(
            stage, urdf_synth.discover_articulations(stage, robot_path)[0],
            joint_scope=stage.GetPrimAtPath(robot_path))
        root.append(urdf_synth.hardware_block_to_xml(block))

    # Retain exported meshes while the published robot_description refers to them.
    export_dir = os.path.join(tempfile.gettempdir(), f"fr3_model_{os.getpid()}")
    os.makedirs(export_dir, exist_ok=True)
    urdf_path = os.path.join(export_dir, "robot.urdf")
    UsdToUrdfConverter(stage, robot_path, mesh_path_prefix="file://").convert(
        urdf_path, postprocess=postprocess)
    with open(urdf_path) as stream:
        urdf_xml = stream.read()
    result = backend.setup_cm(articulation_path=robot_path, urdf_xml=urdf_xml,
        controller_yaml_path=config_path, ns_name="fr3",
        publish_robot_description=True, use_sim_time=True)
    if result != 0:
        raise RuntimeError(f"FR3 controller manager setup failed ({result}); check the Isaac Console")

def _create_clock(graph_path):
    import omni.graph.core as og

    keys = og.Controller.Keys
    og.Controller.edit({"graph_path": graph_path, "evaluator_name": "execution",
        "pipeline_stage": og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_ONDEMAND}, {
        keys.CREATE_NODES: [("Tick", "isaacsim.core.nodes.OnPhysicsStep"),
            ("Time", "isaacsim.core.nodes.IsaacReadSimulationTime"),
            ("Publish", "isaacsim.ros2.bridge.ROS2PublishClock")],
        keys.CONNECT: [("Tick.outputs:step", "Publish.inputs:execIn"),
            ("Time.outputs:simulationTime", "Publish.inputs:timeStamp")]})

def _stop_controller(*, stage=None, robot_path="/World/fr3"):
    """Release this scene's controller when its saved behavior is removed/unloaded."""
    import omni.timeline
    import omni.usd

    global _attachment, _cartesian
    current_stage = omni.usd.get_context().get_stage()
    stage = current_stage if stage is None else stage
    if _attach_stage == stage and _attach_task is not None and not _attach_task.done():
        _attach_task.cancel()
    if _attachment is not None and _attachment[0] == stage:
        _, layer = _attachment
        if _cartesian is not None:
            _cartesian.close()
            _cartesian = None
        if current_stage == stage:
            from isaacsim.ros2.control import Ros2ControlManager
            omni.timeline.get_timeline_interface().stop()
            Ros2ControlManager.teardown(robot_path)
        if stage:
            paths = stage.GetSessionLayer().subLayerPaths
            if layer.identifier in paths:
                paths.remove(layer.identifier)
        _attachment = None

def _start_controller(robot_path="/World/fr3"):
    """Start this saved scene's controller asynchronously."""
    import asyncio
    import omni.usd

    global _attach_task, _attach_stage
    stage = omni.usd.get_context().get_stage()
    if _attach_task is not None and not _attach_task.done():
        if _attach_stage == stage and not _attach_task.cancelling():
            print("FR3 controller startup is already in progress.", flush=True)
            return _attach_task
        _attach_task.cancel()
    _attach_stage = stage
    _attach_task = asyncio.ensure_future(_attach_async(robot_path, stage))

    def report(task):
        if not task.cancelled() and task.exception() is not None:
            import traceback
            traceback.print_exception(task.exception())

    _attach_task.add_done_callback(report)
    return _attach_task

async def _attach_async(robot_path, stage):
    import omni.kit.app
    import omni.timeline
    import omni.usd
    from pxr import Sdf, Usd, UsdGeom

    global _attachment, _cartesian
    app = omni.kit.app.get_app()
    if not stage or not stage.GetPrimAtPath(robot_path).IsValid():
        raise ValueError(f"No robot at {robot_path}; copy its full prim path from the Stage panel")
    if not math.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.0):
        raise ValueError("This controller requires a stage with metersPerUnit=1 (meters)")

    print(f"FR3: resetting the timeline and attaching to {robot_path}...", flush=True)
    if _cartesian is not None:
        _cartesian.close()
        _cartesian = None
    timeline = omni.timeline.get_timeline_interface()
    timeline.stop()
    await app.next_update_async()
    if omni.usd.get_context().get_stage() != stage:
        raise RuntimeError("FR3 startup interrupted by a scene change")
    if _attachment is not None:
        old_stage, old_layer = _attachment
        if old_stage:
            paths = old_stage.GetSessionLayer().subLayerPaths
            if old_layer.identifier in paths:
                paths.remove(old_layer.identifier)
        _attachment = None

    manager = app.get_extension_manager()
    for ext in ("isaacsim.ros2.core", "isaacsim.ros2.bridge", "isaacsim.ros2.control"):
        if not manager.set_extension_enabled_immediate(ext, True):
            raise RuntimeError(f"Could not enable {ext}; check Isaac Sim's Console")
    await app.next_update_async()
    if omni.usd.get_context().get_stage() != stage:
        raise RuntimeError("FR3 startup interrupted by a scene change")
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions
    from controller_manager_msgs.srv import ConfigureController, LoadController, SwitchController
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.ros2.control import Ros2ControlManager
    from isaacsim.ros2.control.bindings import _isaacsim_ros2_control as backend

    # Runtime overrides do not modify the robot asset or the saved project.
    layer = Sdf.Layer.CreateAnonymous("fr3_control")
    stage.GetSessionLayer().subLayerPaths.insert(0, layer.identifier)
    config_path = node = executor = None
    context = Context()
    configured = False

    async def wait_for(condition, label, timeout=None):
        deadline = time.monotonic() + (SETTINGS["startup"]["timeout"] if timeout is None else timeout)
        while not condition():
            if omni.usd.get_context().get_stage() != stage or timeline.is_stopped():
                raise RuntimeError("FR3 startup interrupted; press Play in the intended scene")
            if executor is not None:
                executor.spin_once(timeout_sec=0)
            if condition():
                return
            if time.monotonic() > deadline:
                raise TimeoutError(f"FR3 startup timed out waiting for {label}; check the Console")
            await app.next_update_async()

    async def call(kind, service, request):
        client = node.create_client(kind, NS + "/controller_manager/" + service)
        try:
            await wait_for(client.service_is_ready, service)
            future = client.call_async(request)
            await wait_for(future.done, service)
            if not future.result().ok:
                raise RuntimeError(service + " failed")
        finally:
            node.destroy_client(client)

    try:
        with Usd.EditContext(stage, layer):
            bodies, config_path = _configure_robot(stage, robot_path)
            # Reuse a clock graph if the user's scene already provides one.
            has_clock = any(prim.GetAttribute("node:type").Get() ==
                            "isaacsim.ros2.bridge.ROS2PublishClock" for prim in stage.Traverse())
            if not has_clock:
                graph_path = "/FR3Clock"
                while stage.GetPrimAtPath(graph_path).IsValid():
                    graph_path += "_"
                _create_clock(graph_path)
            SimulationManager.setup_simulation(dt=SETTINGS["physics"]["time_step"],
                                               device=SETTINGS["physics"]["device"])
        rclpy.init(context=context, signal_handler_options=SignalHandlerOptions.NO)
        node = rclpy.create_node("fr3_startup", context=context)
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(node)
        timeline.play()
        for _ in range(5):
            await app.next_update_async()
        await wait_for(backend.is_ready, "ROS 2 control backend")
        timeline.pause()
        await app.next_update_async()
        if omni.usd.get_context().get_stage() != stage:
            raise RuntimeError("FR3 startup interrupted by a scene change")
        _setup_control(stage, robot_path, config_path)
        configured = True
        timeline.play()
        controllers = SETTINGS["startup"]["active_controllers"]
        # Load both arm controllers, but activate only effort at startup.
        for name in controllers + SETTINGS["startup"]["inactive_controllers"]:
            await call(LoadController, "load_controller", LoadController.Request(name=name))
            await call(ConfigureController, "configure_controller", ConfigureController.Request(name=name))
        await call(SwitchController, "switch_controller", SwitchController.Request(
            activate_controllers=controllers, strictness=SwitchController.Request.STRICT))
        with Usd.EditContext(stage, layer):
            for body in bodies:
                body.GetDisableGravityAttr().Set(False)
        _cartesian = CartesianImpedanceController(robot_path, omni.usd.get_context().get_stage_id())
        _attachment = (stage, layer)
        print(f"FR3 READY: {robot_path}, arm effort control (position and Cartesian impedance available), "
              f"gripper position control, {1000 * SETTINGS['physics']['time_step']:g} ms physics.", flush=True)
    except BaseException:
        if _cartesian is not None:
            _cartesian.close()
            _cartesian = None
        if omni.usd.get_context().get_stage() == stage:
            timeline.stop()
            if configured:
                Ros2ControlManager.teardown(robot_path)
        if stage:
            paths = stage.GetSessionLayer().subLayerPaths
            if layer.identifier in paths:
                paths.remove(layer.identifier)
        raise
    finally:
        if executor is not None:
            executor.shutdown()
        if node is not None:
            node.destroy_node()
        context.try_shutdown()
        if config_path is not None:
            os.unlink(config_path)

def gripper_target(value):
    if value in ("open", "close"):
        return value
    try:
        width = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Use open, close, or a gripper width in metres") from None
    if not math.isfinite(width) or not 0 <= width <= 0.08:
        raise argparse.ArgumentTypeError("Gripper width must be between 0 and 0.08 metres")
    return width

def _print_gripper(message):
    indices = [message.name.index(name) for name in FINGER_JOINTS]
    positions = [message.position[i] for i in indices]
    velocities = [message.velocity[i] for i in indices]
    if max(abs(v) for v in velocities) >= GRIPPER_STOP_TOL:
        state = "moving"
    elif max(abs(p) for p in positions) <= GRIPPER_TOL:
        state = "closed"
    elif max(abs(p - 0.04) for p in positions) <= GRIPPER_TOL:
        state = "open"
    else:
        state = "partial"
    print(f"Measured gripper: width={sum(positions):.6f} m; state={state}; "
          f"finger positions={[round(p, 7) for p in positions]} m")

def execute(args):
    q = args.q if args.command == "move" else None
    mode = "position" if q is not None and args.controller == "position" else "effort"
    minimum_seconds = 0.2 if mode == "position" else 3.
    seconds = args.seconds if args.seconds is not None else (1. if mode == "position" else 5.)
    grip = args.gripper if args.command == "move" else args.target
    read_only = args.command == "gripper" and grip == "state"
    if q is not None and not all(math.isfinite(v) for v in q):
        raise ValueError("Use seven finite joint angles")
    if not math.isfinite(seconds) or seconds < minimum_seconds:
        raise ValueError(f"Use --seconds >= {minimum_seconds:g} for {mode} control")

    import rclpy
    from rclpy.action import ActionClient
    from rclpy.qos import QoSProfile, DurabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from action_msgs.msg import GoalStatus
    from control_msgs.action import FollowJointTrajectory
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from std_srvs.srv import Trigger
    from trajectory_msgs.msg import JointTrajectoryPoint

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("fr3_command")
    interrupted = cancelling = False

    def interrupt(signum, frame):
        nonlocal interrupted
        # Raise only after spin_once returns: interrupting its native wait set
        # can otherwise prevent the cancellation response from being received.
        interrupted = True

    previous_handler = signal.signal(signal.SIGINT, interrupt)

    def spin_once():
        if interrupted and not cancelling:
            raise KeyboardInterrupt
        rclpy.spin_once(node, timeout_sec=0.05)
        if interrupted and not cancelling:
            raise KeyboardInterrupt

    latest, description = {}, []
    node.create_subscription(JointState, NS + "/joint_states",
        lambda msg: latest.update(msg=msg, received=time.monotonic()), 10)
    node.create_subscription(String, NS + "/robot_description", lambda msg: description.append(msg.data),
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def wait_for(condition, timeout):
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > deadline:
                raise TimeoutError("No response from FR3; check the saved scene is open and playing")
            spin_once()

    def state(names):
        msg = latest["msg"]
        missing = set(names) - set(msg.name)
        if missing:
            raise RuntimeError(f"Missing joint feedback for {sorted(missing)}; reopen the updated scene")
        indices = [msg.name.index(name) for name in names]
        if any(i >= len(msg.position) or i >= len(msg.velocity) for i in indices):
            raise RuntimeError("Incomplete joint position/velocity feedback")
        pos, vel = [msg.position[i] for i in indices], [msg.velocity[i] for i in indices]
        if not all(math.isfinite(v) for v in pos + vel):
            raise RuntimeError("Non-finite joint feedback")
        return pos, vel

    def switch_arm():
        client = node.create_client(Trigger, NS + "/select_controller/" + mode)
        try:
            wait_for(client.service_is_ready, 10)
            future = client.call_async(Trigger.Request())
            wait_for(future.done, 10)
            response = future.result()
            if not response.success:
                raise RuntimeError(response.message)
            result = json.loads(response.message)
            if result["switched"]:
                print(f"Arm controller: {mode} ({1000*result['switch_seconds']:.1f} ms manager RPC)", flush=True)
            return result["switched"]
        finally:
            node.destroy_client(client)

    def settle(groups, check_targets=False, hold=0.25):
        since, last_stamp = None, None
        worst = {name: [0., 0.] for name in groups}
        deadline = time.monotonic() + 30
        while True:
            spin_once()
            if time.monotonic() - latest["received"] > 2:
                raise TimeoutError("Joint feedback stopped; check simulator is playing")
            metrics, positions = {}, {}
            stopped = True
            for name, group in groups.items():
                pos, vel = state(group["joints"])
                positions[name] = pos
                error = max(abs(a-b) for a, b in zip(pos, group["target"])) if check_targets else 0.
                speed = max(abs(v) for v in vel)
                metrics[name] = [error, speed]
                stopped &= error < group["tolerance"] and speed < group["stop_tolerance"]
            if time.monotonic() > deadline:
                raise TimeoutError(f"Requested joints did not settle (error, speed): {metrics}")
            msg = latest["msg"]
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if stamp == last_stamp:
                continue
            if last_stamp is not None and not 0 < stamp - last_stamp <= 0.05:
                since = None
            last_stamp = stamp
            if stopped:
                if since is None:
                    since = stamp
                    worst = {name: [0., 0.] for name in groups}
                for name, (error, speed) in metrics.items():
                    worst[name] = [max(worst[name][0], error), max(worst[name][1], speed)]
                if stamp - since >= hold:
                    return positions, worst
            else:
                since = None

    goals = []
    try:
        wait_for(lambda: "msg" in latest and (read_only or description), 20)
        if read_only:
            state(FINGER_JOINTS)
            _print_gripper(latest["msg"])
            return
        limits = {j.attrib["name"]: j.find("limit") for j in ET.fromstring(description[0]).findall("joint")}
        groups = {}
        if q is not None:
            for name, value in zip(JOINTS, q):
                limit = limits[name]
                lo, hi = float(limit.attrib["lower"]), float(limit.attrib["upper"])
                if not lo + 0.01 <= value <= hi - 0.01:
                    raise ValueError(f"{name}: {value} outside permitted range [{lo + 0.01:.4f}, {hi - 0.01:.4f}]")
            groups["arm"] = dict(joints=JOINTS, target=q, tolerance=POSITION_TOL,
                                 stop_tolerance=STOP_TOL, velocity=0.35, acceleration=0.7, jerk=2.)
            if mode == "position":
                groups["arm"].update(velocity=min(1.5, *(float(limits[j].attrib["velocity"]) for j in JOINTS)),
                                     acceleration=3., jerk=12.)
        if grip is not None:
            if any(name not in limits or limits[name] is None for name in FINGER_JOINTS):
                raise RuntimeError("Gripper control is not loaded; reopen the updated scene")
            lower = max(float(limits[name].attrib["lower"]) for name in FINGER_JOINTS)
            upper = min(float(limits[name].attrib["upper"]) for name in FINGER_JOINTS)
            width = 2 * upper if grip == "open" else 2 * lower if grip == "close" else grip
            if not 2 * lower - 1e-8 <= width <= 2 * upper + 1e-8:
                raise ValueError(f"Gripper width must be between {2*lower:.6f} and {2*upper:.6f} m")
            position = min(upper, max(lower, width / 2))
            groups["gripper"] = dict(joints=FINGER_JOINTS, target=[position, position],
                tolerance=GRIPPER_TOL, stop_tolerance=GRIPPER_STOP_TOL,
                velocity=0.02, acceleration=0.1, jerk=0.5)
        start, _ = settle(groups)
        if q is not None and switch_arm():
            # Activation holds the measured pose. Re-read it after the new
            # controller settles, rather than sending the previous mode's state.
            start, _ = settle(groups)
        durations = {}
        for name, group in groups.items():
            delta = max(abs(a-b) for a, b in zip(start[name], group["target"]))
            durations[name] = max(seconds, 1.875*delta/group["velocity"],
                                  math.sqrt(5.774*delta/group["acceleration"]),
                                  (60*delta/group["jerk"])**(1/3))
            controller = ARM_CONTROLLERS[mode] if name == "arm" else "gripper_controller"
            client = ActionClient(node, FollowJointTrajectory, NS + f"/{controller}/follow_joint_trajectory")
            goals.append(dict(name=name, client=client, sent=None, handle=None, result=None))
            wait_for(client.server_is_ready, 10)
        duration = max(durations.values())
        if mode == "effort":
            # Preserve the original synchronized effort/gripper timing.
            durations = {name: duration for name in groups}
        # Validate every target/server before moving either part of the robot.
        for action in goals:
            name = action["name"]
            group = groups[name]
            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = group["joints"]
            for positions, point_time in ((start[name], 0.), (group["target"], durations[name])):
                count = len(positions)
                point = JointTrajectoryPoint(positions=positions, velocities=[0.]*count, accelerations=[0.]*count)
                point.time_from_start.sec, point.time_from_start.nanosec = divmod(round(point_time*1e9), 1_000_000_000)
                goal.trajectory.points.append(point)
            action["sent"] = action["client"].send_goal_async(goal)
        for action in goals:
            wait_for(action["sent"].done, 10)
            action["handle"] = action["sent"].result()
            if not action["handle"].accepted:
                raise RuntimeError(f"Controller rejected {action['name']} target")
            action["result"] = action["handle"].get_result_async()
        if mode == "position":
            timings = ", ".join(f"{name} {value:.2f} s" for name, value in durations.items())
            print(f"Moving with position control: {timings} (simulation time)...", flush=True)
        else:
            print(f"Moving {' and '.join(groups)} over {duration:.2f} simulation seconds...", flush=True)
        def completed():
            for action in goals:
                if action["result"].done():
                    response = action["result"].result()
                    if response.status != GoalStatus.STATUS_SUCCEEDED or response.result.error_code != 0:
                        raise RuntimeError(f"{action['name']} trajectory failed: {response.result.error_string} "
                                           f"(status={response.status}, code={response.result.error_code})")
            return all(action["result"].done() for action in goals)
        wait_for(completed, max(180, duration*10))
        positions, worst = settle(groups, check_targets=True, hold=0.5)
        for name, (error, speed) in worst.items():
            unit = "rad" if name == "arm" else "m"
            print(f"PASS {name}: 0.5 s hold; max error={error:.7f} {unit}; max speed={speed:.7f} {unit}/s")
        if q is not None:
            print("Measured q:", [round(v, 7) for v in positions["arm"]])
        if grip is not None:
            _print_gripper(latest["msg"])
    except (KeyboardInterrupt, Exception):
        cancelling = True
        for action in goals:
            try:
                if action["sent"] is None:
                    continue
                if action["handle"] is None:
                    wait_for(action["sent"].done, 3)
                    action["handle"] = action["sent"].result()
                if action["handle"].accepted and (action["result"] is None or not action["result"].done()):
                    cancel = action["handle"].cancel_goal_async()
                    wait_for(cancel.done, 3)
                    if not cancel.result().goals_canceling:
                        raise RuntimeError("Controller did not accept cancellation")
                    print(f"{action['name']} cancellation accepted; controller will decelerate and hold.", flush=True)
            except Exception as error:
                print(f"Could not confirm {action['name']} cancellation: {error}", flush=True)
        raise
    finally:
        for action in goals:
            action["client"].destroy()
        node.destroy_node()
        rclpy.try_shutdown()
        signal.signal(signal.SIGINT, previous_handler)


def _default_config():
    source = Path(__file__).resolve().parent.parent / "config" / "bringup.yaml"
    if source.is_file():
        return source
    return Path(__file__).absolute().parents[2] / "share" / "fr3_isaac" / "config" / "bringup.yaml"


def _load_settings(config_path, scene_override=None):
    """Resolve paths once, before starting Kit or modifying any USD stage."""
    import yaml

    global SETTINGS, CONTROLLER_CONFIG, GRASP_FORCE
    config_path = Path(config_path).expanduser().resolve(strict=True)
    with config_path.open() as stream:
        settings = yaml.safe_load(stream)
    if not isinstance(settings, dict):
        raise ValueError("Bringup YAML must contain a mapping")
    required = ("scene", "controller_config", "robot_prim_path", "physics", "startup",
                "robot", "cartesian_impedance", "grasp_forces", "scene_objects")
    missing = set(required) - settings.keys()
    if missing:
        raise ValueError(f"Missing bringup settings: {sorted(missing)}")

    def resolve(value):
        path = Path(os.path.expandvars(str(value))).expanduser()
        return (path if path.is_absolute() else config_path.parent / path).resolve(strict=True)

    # A command-line scene path is relative to the caller's working directory.
    scene = Path(scene_override).expanduser().resolve(strict=True) if scene_override else resolve(settings["scene"])
    controller_path = resolve(settings["controller_config"])
    with controller_path.open() as stream:
        controllers = yaml.safe_load(stream)
    expected = {"joint_state_broadcaster", *ARM_CONTROLLERS.values(), "gripper_controller"}
    startup = settings["startup"]
    loaded = startup["active_controllers"] + startup["inactive_controllers"]
    if len(loaded) != len(set(loaded)) or set(loaded) != expected:
        raise ValueError("Startup must load each of the five FR3 controllers exactly once")
    for section, names in (("physics", ("time_step",)),
                           ("startup", ("timeout", "asset_loading_timeout")),
                           ("robot", tuple(settings["robot"])),
                           ("scene_objects", ("rate_hz",)),
                           ("grasp_forces", tuple(settings["grasp_forces"]))):
        for name in names:
            value = settings[section][name]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{section}.{name} must be finite and positive")
    rate = controllers[NS + "/controller_manager"]["ros__parameters"]["update_rate"]
    if not math.isclose(rate * settings["physics"]["time_step"], 1.):
        raise ValueError("Controller update_rate must equal 1 / physics.time_step")
    if settings["physics"]["device"] != "cpu":
        raise ValueError("FR3 ros2_control requires CPU physics")
    if not settings["scene_objects"]["paths"]:
        raise ValueError("scene_objects.paths must contain at least one USD prim path")
    topic = settings['scene_objects'].setdefault('pose_topic', '/isaac_camera/object_poses')
    if not isinstance(topic, str) or not topic.startswith('/'):
        raise ValueError('scene_objects.pose_topic must be an absolute ROS topic')
    CartesianImpedanceController._make_law(settings["cartesian_impedance"])
    SETTINGS = settings
    CONTROLLER_CONFIG = str(controller_path)
    GRASP_FORCE = dict(settings["grasp_forces"])
    return str(scene)


def _run_simulation(args):
    """Run Isaac's main loop and own all controller/publisher lifecycle hooks."""
    global carb, Gf, PhysicsSchemaTools, Sdf, Tf, Usd, UsdGeom, UsdPhysics, UsdUtils
    global _cartesian
    scene_path = _load_settings(args.config, args.scene)
    if getattr(args, 'object_pose_topic', None):
        if not args.object_pose_topic.startswith('/'):
            raise ValueError('--object-pose-topic must be an absolute ROS topic')
        SETTINGS['scene_objects']['pose_topic'] = args.object_pose_topic
    from isaacsim import SimulationApp

    simulation_app = SimulationApp({
        "headless": args.headless,
        "extra_args": ["--/app/asyncRendering=false", "--/app/asyncRenderingLowLatency=false",
                       "--/exts/isaacsim.core.throttling/enable_async=false"],
    })
    publisher = timeline_subscription = None
    stage = None
    stop_requested = False
    exit_code = 0
    previous_handlers = {}

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    try:
        import carb
        import omni.kit.app
        import omni.timeline
        import omni.usd
        from isaacsim.core.experimental.utils import stage as stage_utils
        from pxr import Gf, PhysicsSchemaTools, Sdf, Tf, Usd, UsdGeom, UsdPhysics, UsdUtils

        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(signum, request_stop)
        # The packaged USD has its old behavior bindings removed. Keep Kit's
        # scripting extension enabled: GUI experience extensions depend on it.
        # Register camera graph interfaces before loading their saved USD nodes.
        manager = omni.kit.app.get_app().get_extension_manager()
        for ext in ("isaacsim.ros2.core", "isaacsim.ros2.bridge"):
            if not manager.set_extension_enabled_immediate(ext, True):
                raise RuntimeError(f"Could not enable {ext}; check Isaac Sim's Console")
        simulation_app.update()
        context = omni.usd.get_context()
        if not context.open_stage(scene_path):
            raise RuntimeError(f"Could not open Isaac scene: {scene_path}")
        deadline = time.monotonic() + SETTINGS["startup"]["asset_loading_timeout"]
        while stage_utils.is_stage_loading():
            if stop_requested:
                return
            if time.monotonic() > deadline:
                raise TimeoutError(f"Timed out loading scene assets: {scene_path}")
            simulation_app.update()
        stage = context.get_stage()
        for path in [SETTINGS["robot_prim_path"], *SETTINGS["scene_objects"]["paths"]]:
            if not stage.GetPrimAtPath(path).IsValid():
                raise ValueError(f"Scene is missing required prim: {path}")
        publisher = ScenePosePublisher(stage)
        timeline = omni.timeline.get_timeline_interface()
        needs_start = False

        def timeline_event(event):
            nonlocal needs_start
            global _cartesian
            if event.type == int(omni.timeline.TimelineEventType.STOP):
                if _attach_task is None or _attach_task.done():
                    if _cartesian is not None:
                        _cartesian.close()
                        _cartesian = None
                    publisher.on_stop()
                    needs_start = True
            elif event.type == int(omni.timeline.TimelineEventType.PLAY) and needs_start:
                needs_start = False
                _start_controller(SETTINGS["robot_prim_path"])

        timeline_subscription = timeline.get_timeline_event_stream().create_subscription_to_pop(timeline_event)
        _start_controller(SETTINGS["robot_prim_path"])
        ready_at = None
        while simulation_app.is_running() and not stop_requested:
            simulation_app.update()
            if context.get_stage() != stage:
                raise RuntimeError("Scene changed; relaunch bringup for the new scene")
            if _attach_task is not None and _attach_task.done() and not _attach_task.cancelled():
                error = _attach_task.exception()
                if error is not None:
                    raise error
                if ready_at is None:
                    ready_at = time.monotonic()
            if _cartesian is not None and timeline.is_playing():
                publisher.on_update(timeline.get_current_time(), 0.)
            if args.run_seconds is not None and ready_at is not None:
                if time.monotonic() - ready_at >= args.run_seconds:
                    break
    except BaseException as error:
        import traceback

        exit_code = 130 if isinstance(error, KeyboardInterrupt) else 1
        # Kit's fast shutdown exits the process before an exception can reach main().
        traceback.print_exc()
        raise
    finally:
        timeline_subscription = None
        if stage is not None:
            _stop_controller(stage=stage, robot_path=SETTINGS["robot_prim_path"])
            if _attach_task is not None and not _attach_task.done():
                # Let cancellation release its temporary node, YAML and session layer.
                simulation_app.update()
        if publisher is not None:
            publisher.on_destroy()
        simulation_app.close(exit_code=exit_code)
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    bringup = sub.add_parser("bringup", help="Open Isaac Sim and start the complete FR3 scene")
    bringup.add_argument("--config", default=str(_default_config()), help="Bringup YAML path")
    bringup.add_argument("--scene", help="Override the configured USD scene")
    bringup.add_argument("--object-pose-topic", help="World-frame object PoseArray for planning meshes and grasps")
    bringup.add_argument("--headless", action="store_true", help="Run without a GUI")
    bringup.add_argument("--run-seconds", type=float, help="Exit after this many wall seconds following startup (smoke test)")
    move = sub.add_parser("move", help="Move the seven arm joints; optionally command the gripper")
    move.add_argument("q", type=float, nargs=7, help="Seven arm angles, in radians")
    move.add_argument("--gripper", type=gripper_target, help="open, close, or total finger opening in metres (0–0.08)")
    move.add_argument("--controller", choices=("effort", "torque", "position"), default="effort",
                      help="Arm controller (default: effort; torque is an alias)")
    move.add_argument("--seconds", type=float,
                      help="Minimum trajectory time: default 5 s for effort, 1 s for position; minima 3 s / 0.2 s")
    grip = sub.add_parser("gripper", help="Read or move the gripper without commanding the arm")
    grip.add_argument("target", nargs="?", default="state", help="state, open, close, or opening in metres")
    grip.add_argument("--seconds", type=float, default=5., help="Minimum trajectory duration (at least 3 s)")
    args = parser.parse_args()
    if args.command == "gripper" and args.target != "state":
        try:
            args.target = gripper_target(args.target)
        except argparse.ArgumentTypeError as error:
            parser.error(str(error))
    if args.command == "bringup" and args.run_seconds is not None:
        if not math.isfinite(args.run_seconds) or args.run_seconds <= 0:
            parser.error("--run-seconds must be finite and positive")
    try:
        _run_simulation(args) if args.command == "bringup" else execute(args)
    except KeyboardInterrupt:
        print("Interrupted.")
        return 130
    except (RuntimeError, TimeoutError, ValueError, OSError, ImportError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
