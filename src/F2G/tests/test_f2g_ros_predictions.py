"""The prediction wire format contains estimates and capture metadata only."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


spec = importlib.util.spec_from_file_location(
    "f2g_ros_predictions", Path(__file__).resolve().parents[1] / "f2g_ros_predictions.py")
transport = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transport)


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.camera_pose = np.eye(4)
        self.camera_pose[:3, 3] = [1.0, 2.0, 3.0]
        self.object_pose = np.eye(4)
        self.object_pose[:3, 3] = [.1, .2, .3]
        self.frame = dict(sim_time_s=12.25, T_world_optical=self.camera_pose,
                          rgb=np.zeros((2, 3, 3), np.uint8), depth=np.ones((2, 3)),
                          frame_id=11, target_path="/World/tea_cup")
        self.single = dict(target_path="/World/tea_cup", T_cam_obj=self.object_pose,
                           T_world_obj=np.eye(4), inference_ms=20.)

    def test_single_result_keeps_raw_camera_pose_and_exact_capture_transform(self):
        payload = transport.prediction_payload("Camera", self.frame, self.single)
        self.assertEqual(set(payload), {"camera", "stamp", "T_world_optical", "objects"})
        self.assertEqual(payload["camera"], "camera")
        self.assertEqual(payload["stamp"], {"sec": 12, "nanosec": 250_000_000})
        np.testing.assert_array_equal(payload["T_world_optical"], self.camera_pose)
        self.assertEqual(set(payload["objects"]), {"tea_cup"})
        np.testing.assert_array_equal(payload["objects"]["tea_cup"]["T_cam_obj"], self.object_pose)
        json.dumps(payload, allow_nan=False)

    def test_batch_filters_plate_and_retains_empty_groups(self):
        batch = {"objects": {"/World/tea_cup": self.single,
                             "/World/tea_infuser": {"T_cam_obj": self.object_pose},
                             "/World/blue_ceramic_plate": {"T_cam_obj": self.object_pose}}}
        payload = transport.prediction_payload("Clair", self.frame, batch)
        self.assertEqual(payload["camera"], "clair")
        self.assertEqual(set(payload["objects"]), {"tea_cup", "tea_infuser"})
        payload = transport.prediction_payload("Clair", self.frame, {"objects": {}})
        self.assertEqual(payload["objects"], {})
        plate = {**self.single, "target_path": "/World/blue_ceramic_plate"}
        self.assertEqual(transport.prediction_payload("Camera", self.frame, plate)["objects"], {})

    def test_invalid_capture_time_or_transform_is_rejected(self):
        for sim_time in (float("nan"), float("inf"), -1):
            with self.assertRaises(ValueError):
                transport.prediction_payload("Camera", {**self.frame, "sim_time_s": sim_time}, self.single)
        for matrix in (np.zeros((3, 3)), np.full((4, 4), np.nan)):
            with self.assertRaises(ValueError):
                transport.prediction_payload("Camera", {**self.frame, "T_world_optical": matrix}, self.single)
            with self.assertRaises(ValueError):
                transport.prediction_payload("Camera", self.frame, {**self.single, "T_cam_obj": matrix})

    def test_private_context_reliable_publisher_lifecycle_and_camera_switch(self):
        context, node, publisher, pointcloud_publisher = Mock(), Mock(), Mock(), Mock()
        node.create_publisher.side_effect = [publisher, pointcloud_publisher]
        ros = SimpleNamespace(init=Mock(), create_node=Mock(return_value=node))
        modules = {
            "rclpy": ros,
            "rclpy.context": SimpleNamespace(Context=Mock(return_value=context)),
            "rclpy.qos": SimpleNamespace(QoSProfile=lambda **kw: kw,
                                         ReliabilityPolicy=SimpleNamespace(RELIABLE=1)),
            "rclpy.signals": SimpleNamespace(SignalHandlerOptions=SimpleNamespace(NO=0)),
            "std_msgs": SimpleNamespace(),
            "std_msgs.msg": SimpleNamespace(String=lambda **kw: SimpleNamespace(**kw)),
        }
        with patch.dict("sys.modules", modules):
            bridge = transport.RosPredictionPublisher("Camera")
        ros.init.assert_called_once_with(context=context, signal_handler_options=0)
        ros.create_node.assert_called_once_with("f2g_camera_predictions", context=context,
                                               use_global_arguments=False)
        self.assertEqual([call.args[1:] for call in node.create_publisher.call_args_list],
                         [("/f2g/predictions", {"depth": 1, "reliability": 1}),
                          ("/rgbd_ptc/observations", {"depth": 1, "reliability": 1})])
        bridge.publish(self.frame, self.single)
        self.assertEqual(json.loads(publisher.publish.call_args.args[0].data)["camera"], "camera")
        bridge.camera_name = "Clair"
        bridge.publish(self.frame, self.single)
        self.assertEqual(json.loads(publisher.publish.call_args.args[0].data)["camera"], "clair")
        bridge.publish_pointcloud({**self.frame, "K": np.eye(3), "depth": np.ones((6, 10))},
                                  {"/World/tea_cup": np.ones((6, 10), np.uint8)})
        observation = json.loads(pointcloud_publisher.publish.call_args.args[0].data)
        self.assertEqual(observation["camera"], "clair")
        self.assertEqual(observation["objects"]["tea_cup"],
                         {"sum_xyz_cam": [270., 150., 60.], "point_count": 60})
        bridge.close()
        bridge.close()
        node.destroy_node.assert_called_once_with()
        context.try_shutdown.assert_called_once_with()
        with self.assertRaises(RuntimeError):
            bridge.publish(self.frame, self.single)
        with self.assertRaises(RuntimeError):
            bridge.publish_pointcloud(self.frame, {})


class PointcloudTests(unittest.TestCase):
    def setUp(self):
        self.depth = np.linspace(.5, 2., 64).reshape(8, 8)
        self.intrinsics = np.array([[2., .5, 3.], [0., 4., 2.], [0., 0., 1.]])
        self.frame = dict(sim_time_s=12.25, T_world_optical=np.eye(4),
                          K=self.intrinsics, depth=self.depth)
        self.mask = np.ones((8, 8), np.uint8)

    def test_backprojection_sum_matches_explicit_uvz_geometry_with_skew(self):
        payload = transport.pointcloud_payload("Clair", self.frame, {"/World/tea_cup": self.mask})
        expected = np.zeros(3)
        for row in range(8):
            for column in range(8):
                z = self.depth[row, column]
                y = (row-2.)*z/4.
                x = ((column-3.)*z-.5*y)/2.
                expected += [x, y, z]
        observation = payload["objects"]["tea_cup"]
        self.assertEqual(observation["point_count"], 64)
        np.testing.assert_allclose(observation["sum_xyz_cam"], expected)
        self.assertEqual(payload["camera"], "clair")
        self.assertEqual(payload["stamp"], {"sec": 12, "nanosec": 250_000_000})
        self.assertEqual(payload["T_world_optical"], np.eye(4).tolist())
        self.assertEqual(set(payload), {"camera", "stamp", "T_world_optical", "objects"})
        json.dumps(payload, allow_nan=False)

    def test_invalid_depth_and_pixels_outside_mask_do_not_contribute(self):
        self.depth.flat[:5] = [0., -1., np.nan, np.inf, 1000.01]
        self.depth.flat[5] = 1000.  # The upper boundary is valid.
        self.mask.flat[6:9] = 0
        payload = transport.pointcloud_payload("Camera", self.frame, {"/World/tea_infuser": self.mask})
        points = []
        for row in range(8):
            for column in range(8):
                z = self.depth[row, column]
                if self.mask[row, column] and np.isfinite(z) and 0 < z <= 1000:
                    y = (row-2.)*z/4.
                    points.append([((column-3.)*z-.5*y)/2., y, z])
        observation = payload["objects"]["tea_infuser"]
        self.assertEqual(observation["point_count"], 56)
        np.testing.assert_allclose(observation["sum_xyz_cam"], np.sum(points, axis=0))

    def test_50_pixel_minimum_empty_groups_and_unsupported_objects(self):
        cup, infuser = np.zeros_like(self.mask), np.zeros_like(self.mask)
        cup.flat[:49], infuser.flat[:50] = 255, 1
        payload = transport.pointcloud_payload("Camera", self.frame, {
            "/World/tea_cup": cup, "/World/tea_infuser": infuser,
            "/World/plate": np.zeros((1, 1)),  # Unsupported masks are ignored.
        })
        self.assertEqual(set(payload["objects"]), {"tea_infuser"})
        self.assertEqual(payload["objects"]["tea_infuser"]["point_count"], 50)
        payload = transport.pointcloud_payload("Camera", self.frame, {"/World/tea_cup": cup})
        self.assertEqual(payload["objects"], {})
        self.assertEqual(transport.pointcloud_payload("Camera", self.frame, {})["objects"], {})

    def test_bad_intrinsics_depth_and_mask_shape_are_rejected(self):
        invalid = [np.eye(4), np.diag([0., 1., 1.]), np.diag([1., -1., 1.]),
                   np.full((3, 3), np.nan), [[1., 1., 0.], [1., 1., 0.], [0., 0., 1.]],
                   [[1., 0., 0.], [0., 1., 0.], [0., .1, 1.]]]
        for intrinsics in invalid:
            with self.subTest(intrinsics=intrinsics), self.assertRaises(ValueError):
                transport.pointcloud_payload("Camera", {**self.frame, "K": intrinsics}, {})
        for depth in (np.ones((8, 8, 1)), np.full((8, 8), "text")):
            with self.subTest(depth=depth.shape), self.assertRaises(ValueError):
                transport.pointcloud_payload("Camera", {**self.frame, "depth": depth}, {})
        with self.assertRaises(ValueError):
            transport.pointcloud_payload("Camera", self.frame,
                                         {"/World/tea_cup": np.ones((4, 4), np.uint8)})


if __name__ == "__main__":
    unittest.main()
