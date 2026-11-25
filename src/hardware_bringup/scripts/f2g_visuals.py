"""Measured F2G canonical boxes in USD world coordinates; no mesh-pivot assumptions."""
import itertools
import json
import time

import numpy as np


OBJECTS = ('tea_cup', 'tea_infuser')
SIGNS = np.array(list(itertools.product((-1., 1.), repeat=3)))
EDGES = np.array([(i, j) for i in range(8) for j in range(i+1, 8)
                  if np.count_nonzero(SIGNS[i] != SIGNS[j]) == 1])


def box_points(size):
    """Twelve line segments, centred at the canonical object origin, in metres."""
    size = np.asarray(size, dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError('F2G box extents must be three positive finite lengths')
    return (SIGNS*size/2)[EDGES].reshape(-1, 3)


def decode_prediction(data, now_s, timeout_s=2., objects=OBJECTS):
    if len(data) > max(65536, 4096*len(objects)):
        raise ValueError('Unexpectedly large F2G prediction')
    result = json.loads(data)
    stamp = result['stamp']
    if (result['frame_id'] != 'world' or type(stamp['sec']) is not int
            or type(stamp['nanosec']) is not int or not 0 <= stamp['sec'] < 2**31
            or not 0 <= stamp['nanosec'] < 10**9):
        raise ValueError('Expected a valid world-frame capture timestamp')
    capture_s = stamp['sec']+stamp['nanosec']/1e9
    if not -.05 <= now_s-capture_s <= timeout_s:
        raise ValueError('F2G capture is stale or in the future')
    predictions = result['objects']
    if not isinstance(predictions, dict) or set(predictions)-set(objects):
        raise ValueError('Unexpected F2G objects')
    accepted = {}
    for name, prediction in predictions.items():
        matrix = np.asarray(prediction['T_world_obj'], dtype=float)
        if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5, rtol=0)
                or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=.01, rtol=0)
                or not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=.01, rtol=0)):
            raise ValueError('F2G pose must be a finite proper rigid transform')
        accepted[name] = (matrix, box_points(prediction['size_m']))
    return capture_s, accepted


class F2GVisuals:
    def __init__(self, stage, node=None, timeout_s=2., objects=OBJECTS, colors=None):
        from pxr import Usd, UsdGeom
        from std_msgs.msg import String

        self.stage, self.timeout_s = stage, timeout_s
        self.names = tuple(objects)
        from stable_pose_override import StablePoseOverrides, display_colors
        colors = display_colors(self.names, colors)
        self.context = self.executor = None
        if node is None:
            import rclpy
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.signals import SignalHandlerOptions

            self.context = Context()
            rclpy.init(context=self.context, signal_handler_options=SignalHandlerOptions.NO)
            node = rclpy.create_node('hardware_f2g_boxes', context=self.context, use_global_arguments=False)
            self.executor = SingleThreadedExecutor(context=self.context)
            self.executor.add_node(node)
        self.node = node
        self.overrides = StablePoseOverrides(node, objects=self.names)
        self.pending, self.stamp, self.received = None, None, 0.
        self.objects = {}
        self.curves, self.transforms = {}, {}
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            UsdGeom.Xform.Define(stage, '/World/F2G')
            for name, color in zip(self.names, colors):
                curve = UsdGeom.BasisCurves.Define(stage, '/World/F2G/'+name)
                curve.CreateTypeAttr(UsdGeom.Tokens.linear)
                curve.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
                curve.CreateCurveVertexCountsAttr([2]*12)
                curve.CreatePointsAttr([(0., 0., 0.)]*24)
                curve.CreateWidthsAttr([.002])
                curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
                curve.CreateDisplayColorAttr([tuple(float(value)/255 for value in color[::-1])])
                curve.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
                self.curves[name] = curve
                self.transforms[name] = UsdGeom.Xformable(curve).MakeMatrixXform()
        self.subscription = node.create_subscription(String, '/hardware_bringup/f2g/predictions', self.receive, 1)

    def receive(self, message):
        try:
            stamp, objects = decode_prediction(message.data, self.node.get_clock().now().nanoseconds/1e9,
                                               self.timeout_s, self.names)
            if self.stamp is None or stamp >= self.stamp:
                self.pending = stamp, objects
        except (ValueError, KeyError, TypeError, OverflowError):
            pass

    def update(self):
        from pxr import Gf, Usd, UsdGeom

        if self.executor is not None:
            for _ in range(4):
                self.executor.spin_once(timeout_sec=0.)
        now = self.node.get_clock().now().nanoseconds/1e9
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            if self.pending is not None:
                self.stamp, self.objects = self.pending
                self.pending, self.received = None, time.monotonic()
            fresh = (self.stamp is not None and -.05 <= now-self.stamp <= self.timeout_s
                     and time.monotonic()-self.received <= self.timeout_s)
            for name, curve in self.curves.items():
                selected = None
                if fresh and name in self.objects:
                    matrix, points = self.objects[name]
                    selected = self.overrides.select(name, matrix, np.ptp(points, axis=0), now, self.stamp)
                else:
                    selected = self.overrides.select_missing(name, now)
                visible = selected is not None
                curve.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible)
                if visible:
                    matrix, size, _ = selected
                    curve.GetPointsAttr().Set([Gf.Vec3f(*point) for point in box_points(size)])
                    self.transforms[name].Set(Gf.Matrix4d(*matrix.T.ravel().tolist()))

    def hide(self):
        """Invalidate captures from the previous camera registration."""
        from pxr import Usd, UsdGeom

        self.pending, self.stamp, self.received = None, None, 0.
        self.objects.clear()
        self.overrides.clear()
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for curve in self.curves.values():
                curve.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)

    def close(self):
        self.overrides.close()
        if self.executor is not None:
            self.executor.shutdown()
            self.node.destroy_node()
            self.context.try_shutdown()
        else:
            self.node.destroy_subscription(self.subscription)
