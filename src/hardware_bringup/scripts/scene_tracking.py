"""Apply translation-only body fits on Isaac's render thread, without physics."""
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from pxr import Gf, Usd, UsdGeom
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, PointCloud2
from std_msgs.msg import String
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformException, TransformListener

from position_fit import PositionFit
from stable_pose_override import display_colors


ANCHORS = {"tea_cup": (-9.00055, 42.475, 0.), "tea_infuser": (0., 12.625, 0.)}
OBJECTS = tuple(ANCHORS)


def body_surface(stage, name):
    """Sample measured visual bodies, excluding the cup handle and infuser stem."""
    root = stage.GetPrimAtPath("/World/" + name)
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(str(root.GetPath()) + "/meshes_0_"))
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError("The reference body mesh must be triangulated")
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    body = (points[:, 1] <= 25.25) if name == "tea_infuser" else (
        ((points[:, 0] + 9.00055) / 39.18457) ** 2 + (points[:, 2] / 39.994812) ** 2 <= 1.035 ** 2)
    faces = faces[np.all(body[faces], axis=1)]
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
    pivot = np.asarray(root.GetAttribute("xformOp:translate").Get())
    triangles = (points[faces] @ matrix[:3, :3] + matrix[3, :3]) - pivot
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(normals, axis=1)
    valid = areas > 1e-12
    triangles, normals, areas = triangles[valid], normals[valid], areas[valid]
    rng = np.random.default_rng(42)
    selected = rng.choice(len(triangles), 12000, p=areas / areas.sum())
    u, v = rng.random((2, len(selected)))
    a = np.sqrt(u)
    samples = (1-a)[:, None]*triangles[selected, 0] + (a*(1-v))[:, None]*triangles[selected, 1] + (a*v)[:, None]*triangles[selected, 2]
    anchor = np.asarray(ANCHORS[name]) @ matrix[:3, :3] + matrix[3, :3] - pivot
    return root, PositionFit(samples, normals[selected] / areas[selected, None]), anchor


class SceneTracking:
    def __init__(self, stage, objects=OBJECTS, colors=None):
        self.stage = stage
        self.objects = tuple(objects)
        self.context = Context()
        rclpy.init(context=self.context, signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("hardware_scene", context=self.context, use_global_arguments=False)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.buffer = Buffer(node=self.node)
        self.listener = TransformListener(self.buffer, self.node)
        self.models = {name: body_surface(stage, name) for name in self.objects if name in ANCHORS}
        self.markers, self.marker_positions, self.marker_stamps = {}, {}, {}
        colors = display_colors(self.objects, colors)
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for name, color in zip(self.objects, colors):
                if name in self.models:
                    continue
                marker = UsdGeom.Sphere.Define(stage, '/World/TrackedObjects/'+name)
                marker.CreateRadiusAttr(.0125)
                marker.CreateDisplayColorAttr([tuple(float(value)/255 for value in color[::-1])])
                marker.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
                self.markers[name] = marker
                self.marker_positions[name] = marker.AddTranslateOp()
        island = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(
            stage.GetPrimAtPath("/World/kitchen_island")).ComputeAlignedBox()
        self.table_min, self.table_max = np.array(island.GetMin()), np.array(island.GetMax())
        self.poses, self.clouds, self.previous = {}, {}, {}
        self.last_camera = 0.
        self.camera_info = None
        self.calibration_status = None
        self.calibration_valid_after_ns = 0
        self.publishers = {}
        for name in self.objects:
            prefix = "/object_tracker/" + name
            self.node.create_subscription(PoseStamped, prefix + "/pose",
                lambda msg, key=name: self.receive(msg, key, self.poses), qos_profile_sensor_data)
            self.node.create_subscription(PointCloud2, prefix + "/points",
                lambda msg, key=name: self.receive(msg, key, self.clouds), qos_profile_sensor_data)
            self.publishers[name] = self.node.create_publisher(
                PoseStamped, "/hardware_bringup/" + name + "/model_pose", 1)
        self.node.create_subscription(CameraInfo, "/camera/camera/color/camera_info",
            lambda msg: setattr(self, "camera_info", msg), qos_profile_sensor_data)
        self.node.create_subscription(String, "/hardware_bringup/calibration_status",
            self.calibration, 1)
        self.node.get_logger().info("Waiting for calibrated RealSense object surfaces; XYZ only.")

    def calibration(self, message):
        if message.data != self.calibration_status:
            self.calibration_valid_after_ns = self.node.get_clock().now().nanoseconds
        self.calibration_status = message.data
        if message.data != 'ready':
            self.poses.clear()
            self.clouds.clear()
            self.previous.clear()
            self.last_camera = 0.

    def receive(self, message, name, target):
        if (self.calibration_status in (None, 'ready')
                and Time.from_msg(message.header.stamp).nanoseconds >= self.calibration_valid_after_ns):
            target[name] = message

    def update(self):
        for _ in range(max(8, 4*len(getattr(self, 'objects', OBJECTS)))):
            self.executor.spin_once(timeout_sec=0)
        if self.calibration_status not in (None, 'ready'):
            self.poses.clear()
            self.clouds.clear()
            self.previous.clear()
            if getattr(self, 'markers', None):
                with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                    for marker in self.markers.values():
                        marker.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                self.marker_stamps.clear()
            return
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for name, pose in list(self.poses.items()):
                stamp = Time.from_msg(pose.header.stamp)
                age = (self.node.get_clock().now() - stamp).nanoseconds / 1e9
                if pose.header.frame_id != "world" or not -0.05 <= age <= 0.6:
                    self.poses.pop(name, None)
                    continue
                cloud = self.clouds.get(name)
                if cloud is None or cloud.header != pose.header:
                    continue
                self.poses.pop(name, None)
                p = pose.pose.position
                centre = np.array([p.x, p.y, p.z])
                if not np.isfinite(centre).all() or cloud.width < 40:
                    continue
                if name not in self.models:
                    self.update_marker(name, pose, centre)
                    continue
                points = point_cloud2.read_points_numpy(cloud, field_names=("x", "y", "z"))
                root, fit, anchor = self.models[name]
                last = self.previous.get(name)
                initial = centre - anchor if last is None or time.monotonic()-last[2] > .6 else last[0]+centre-last[1]
                position = fit.fit(points, initial)
                if position is None:
                    continue
                # Objects above the island cannot penetrate its measured surface.
                if np.all(position[:2] >= self.table_min[:2]) and np.all(position[:2] <= self.table_max[:2]):
                    position[2] = max(position[2], self.table_max[2] - fit.model[:, 2].min())
                root.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*position))
                self.previous[name] = (position, centre, time.monotonic())
                result = PoseStamped(header=pose.header)
                result.pose.position.x, result.pose.position.y, result.pose.position.z = map(float, position)
                orientation = root.GetAttribute("xformOp:orient").Get()
                result.pose.orientation.x, result.pose.orientation.y, result.pose.orientation.z = map(float, orientation.GetImaginary())
                result.pose.orientation.w = float(orientation.GetReal())
                self.publishers[name].publish(result)
                if last is None:
                    self.node.get_logger().info(f"{name}: live XYZ updates active.")
            for name, marker in self.markers.items():
                if time.monotonic()-self.marker_stamps.get(name, 0.) > .6:
                    marker.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            self.update_camera()

    def update_marker(self, name, pose, centre):
        """Unknown geometry is represented only by its measured surface position."""
        marker = self.markers[name]
        first = name not in self.marker_stamps
        self.marker_positions[name].Set(Gf.Vec3d(*map(float, centre)))
        marker.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited)
        self.marker_stamps[name] = time.monotonic()
        result = PoseStamped(header=pose.header)
        result.pose.position.x, result.pose.position.y, result.pose.position.z = map(float, centre)
        result.pose.orientation.w = 1.
        self.publishers[name].publish(result)
        if first:
            self.node.get_logger().info(f"{name}: live XYZ marker active (no registered mesh).")

    def update_camera(self):
        if self.camera_info is None or time.monotonic()-self.last_camera < 1.:
            return
        try:
            transform = self.buffer.lookup_transform("world", self.camera_info.header.frame_id, Time())
        except TransformException:
            return
        t, q = transform.transform.translation, transform.transform.rotation
        rotation = Gf.Rotation(Gf.Quatd(q.w, Gf.Vec3d(q.x, q.y, q.z)))
        # ROS optical (+X right,+Y down,+Z forward) to USD camera (+X,+Y up,-Z).
        matrix = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 180)) * Gf.Matrix4d().SetRotate(rotation)
        matrix.SetTranslateOnly(Gf.Vec3d(t.x, t.y, t.z))
        camera = UsdGeom.Camera(self.stage.GetPrimAtPath("/World/Camera"))
        UsdGeom.Xformable(camera).MakeMatrixXform().Set(matrix)
        k, width, height = self.camera_info.k, self.camera_info.width, self.camera_info.height
        if k[0] > 0 and k[4] > 0 and width > 0 and height > 0:
            focal = camera.GetFocalLengthAttr().Get()
            camera.GetHorizontalApertureAttr().Set(width * focal / k[0])
            camera.GetVerticalApertureAttr().Set(height * focal / k[4])
            camera.GetHorizontalApertureOffsetAttr().Set((width/2-k[2]) * focal / k[0])
            camera.GetVerticalApertureOffsetAttr().Set((k[5]-height/2) * focal / k[4])
        self.last_camera = time.monotonic()

    def close(self):
        self.executor.shutdown()
        self.node.destroy_node()
        if self.context.ok():
            rclpy.shutdown(context=self.context)
