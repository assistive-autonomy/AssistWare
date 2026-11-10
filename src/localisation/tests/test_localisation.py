"""Pose conversion and cache lifecycle with ROS messages, without creating a node."""

import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from builtin_interfaces.msg import Time
from geometry_msgs.msg import Pose, PoseArray
import numpy as np
from std_msgs.msg import String


SPEC = importlib.util.spec_from_file_location(
    "localisation_under_test", Path(__file__).resolve().parents[1] / "scripts/localisation_node.py")
localisation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(localisation)


def vector(pose):
    return np.array([pose.position.x, pose.position.y, pose.position.z,
                     pose.orientation.x, pose.orientation.y, pose.orientation.z,
                     pose.orientation.w])


def payload(camera="camera", objects=None):
    world = np.array([[0., -1., 0., 10.], [1., 0., 0., 20.],
                      [0., 0., 1., 30.], [0., 0., 0., 1.]])
    cup = np.array([[1., 0., 0., 1.], [0., 0., -1., 2.],
                    [0., 1., 0., 3.], [0., 0., 0., 1.]])
    return dict(camera=camera, stamp=dict(sec=9, nanosec=123456789),
                T_world_optical=world.tolist(),
                objects={"tea_cup": {"T_cam_obj": cup.tolist()}} if objects is None else objects)


def rgbd_payload(camera="clair", objects=None):
    value = payload(camera, {"tea_cup": {"sum_xyz_cam": [50., 100., 150.], "point_count": 50}}
                    if objects is None else objects)
    value["stamp"] = dict(sec=10, nanosec=987654321)
    return value


class LocalisationTests(unittest.TestCase):
    def setUp(self):
        self.node = localisation.Localisation.__new__(localisation.Localisation)
        self.node.mode = 'sim'
        self.node.stabilisers = {}
        self.node.fusion_inputs, self.node.fusion_received = {}, {}
        self.node.names = ["tea_cup", "tea_infuser", "plate"]
        self.node.estimates = {}
        self.node.pose_publishers = {source: Mock() for source in localisation.OUTPUT_TOPICS | localisation.TRUTH_TOPICS}
        self.node.truth = None
        self.node.truth_received = None
        self.node.truth_message = None
        self.node.echo = False
        self.logger = Mock()
        self.node.get_logger = Mock(return_value=self.logger)

    def predict(self, value=None, now=10.):
        with patch.object(localisation.time, "monotonic", return_value=now):
            self.node._predictions(String(data=json.dumps(payload() if value is None else value)))

    def observe(self, value=None, now=10.):
        with patch.object(localisation.time, "monotonic", return_value=now):
            self.node._rgbd_observations(String(data=json.dumps(
                rgbd_payload() if value is None else value)))

    def output(self, camera="camera"):
        return self.node.pose_publishers[camera].publish.call_args.args[0]

    def test_output_topics_keep_requested_spelling_and_separate_sources(self):
        self.assertEqual(localisation.OUTPUT_TOPICS, {
            "camera": "/f2g_camera/object_poses", "clair": "/f2g_clair/object_poses",
            "rgbd_camera": "/rgbd_ptc_camera/object_poses", "rgbd_clair": "/rgbd_ptc_calir/object_poses"})
        self.assertEqual(localisation.SOURCES, tuple(localisation.OUTPUT_TOPICS))

    def test_world_transform_applies_rotation_translation_and_quaternion(self):
        for camera in ("camera", "clair"):
            with self.subTest(camera=camera):
                value = payload(camera)
                value["objects"]["tea_infuser"] = {"T_cam_obj": np.eye(4).tolist()}
                value["objects"]["plate"] = {"T_cam_obj": "ignored unsupported object"}
                self.predict(value)
                result = self.output(camera)
                self.assertEqual(result.header.frame_id, "world")
                self.assertEqual(result.header.stamp, Time(sec=9, nanosec=123456789))
                np.testing.assert_allclose(vector(result.poses[0])[:3], [8., 21., 33.])
                quaternion = vector(result.poses[0])[3:]
                # Quaternion signs are equivalent; the composed rotation must agree.
                np.testing.assert_allclose(quaternion * np.sign(quaternion[-1]), [.5] * 4)
                np.testing.assert_allclose(vector(result.poses[1]),
                                           [10., 20., 30., 0., 0., 2**-.5, 2**-.5])
                self.assertTrue(np.isnan(vector(result.poses[2])).all())

    def test_pose_array_keeps_name_order_and_marks_unsupported_or_missing_nan(self):
        cup, infuser = [1., 2., 3., 0., 0., 0., 1.], [4., 5., 6., 1., 0., 0., 0.]
        result = localisation.pose_array(
            ["tea_infuser", "plate", "tea_cup", "missing"],
            {"tea_cup": cup, "tea_infuser": infuser, "plate": np.zeros(7)}, Time(sec=4))
        self.assertEqual(result.header.frame_id, "world")
        self.assertEqual(result.header.stamp.sec, 4)
        np.testing.assert_array_equal(vector(result.poses[0]), infuser)
        np.testing.assert_array_equal(vector(result.poses[2]), cup)
        for index in (1, 3):
            self.assertTrue(np.isnan(vector(result.poses[index])).all())

    def test_missing_estimate_does_not_fall_back_to_zero_ground_truth_or_previous_pose(self):
        truth = PoseArray(poses=[Pose() for _ in self.node.names])
        truth.header.frame_id = "world"
        with patch.object(localisation.time, "monotonic", return_value=10.):
            self.node._truth(truth)
        self.assertIsNotNone(self.node.truth)
        self.predict()
        self.assertTrue(np.isnan(vector(self.output().poses[1])).all())
        self.predict(payload(objects={}), now=10.1)
        self.assertTrue(all(np.isnan(vector(pose)).all() for pose in self.output().poses))

    def test_name_reorder_reuses_estimates_by_name_for_both_cameras_and_clears_truth(self):
        for camera in ("camera", "clair"):
            self.predict(payload(camera))
        self.node.truth = PoseArray(poses=[Pose() for _ in self.node.names])
        self.node.truth_received = 10.
        names = ["plate", "tea_infuser", "tea_cup"]
        with patch.object(localisation.time, "monotonic", return_value=11.):
            self.node._names(String(data=json.dumps(names)))
        self.assertEqual(self.node.names, names)
        self.assertIsNone(self.node.truth)
        self.assertIsNone(self.node.truth_received)
        for camera in ("camera", "clair"):
            result = self.output(camera)
            self.assertTrue(np.isnan(vector(result.poses[0])).all())
            self.assertTrue(np.isnan(vector(result.poses[1])).all())
            np.testing.assert_allclose(vector(result.poses[2])[:3], [8., 21., 33.])
            self.assertEqual(self.node.pose_publishers[camera].publish.call_count, 2)
        self.node._names(String(data=json.dumps(names)))
        for camera in ("camera", "clair"):
            self.assertEqual(self.node.pose_publishers[camera].publish.call_count, 2)
        for source in ("rgbd_camera", "rgbd_clair"):
            self.node.pose_publishers[source].publish.assert_called_once()
            self.assertTrue(all(np.isnan(vector(pose)).all() for pose in self.output(source).poses))

    def test_rgbd_centroids_use_mean_then_world_transform_and_reorder_without_orientation(self):
        value = rgbd_payload()
        value["objects"].update(tea_infuser=dict(sum_xyz_cam=[200., 0., 400.], point_count=100),
                                plate="unsupported object ignored")
        self.observe(value)
        with patch.object(localisation.time, "monotonic", return_value=11.):
            self.node._names(String(data=json.dumps(["plate", "tea_infuser", "tea_cup", "missing"])))
        result = self.output("rgbd_clair")
        self.assertEqual(result.header.frame_id, "world")
        self.assertEqual(result.header.stamp, Time(sec=10, nanosec=987654321))
        np.testing.assert_allclose(vector(result.poses[1])[:3], [10., 22., 34.])
        np.testing.assert_allclose(vector(result.poses[2])[:3], [8., 21., 33.])
        self.assertTrue(all(np.isnan(vector(pose)[3:]).all() for pose in result.poses))
        for index in (0, 3):
            self.assertTrue(np.isnan(vector(result.poses[index])).all())

    def test_rgbd_routes_both_cameras_with_independent_centroids_and_capture_stamps(self):
        self.observe()
        value = rgbd_payload("camera", {"tea_cup": {"sum_xyz_cam": [100., 0., 200.], "point_count": 50}})
        value["stamp"] = dict(sec=11, nanosec=100)
        self.observe(value, now=11.)
        for source, xyz, stamp in (("rgbd_camera", [10., 22., 34.], Time(sec=11, nanosec=100)),
                                   ("rgbd_clair", [8., 21., 33.], Time(sec=10, nanosec=987654321))):
            self.node.pose_publishers[source].publish.assert_called_once()
            result = self.output(source)
            np.testing.assert_allclose(vector(result.poses[0])[:3], xyz)
            self.assertTrue(np.isnan(vector(result.poses[0])[3:]).all())
            self.assertEqual(result.header.stamp, stamp)
        self.assertEqual(set(self.node.estimates), {"rgbd_camera", "rgbd_clair"})
        for camera in ("camera", "clair"):
            self.node.pose_publishers[camera].publish.assert_not_called()

    def test_rgbd_rejects_bad_counts_sums_transforms_and_timestamps(self):
        cases = []
        for count in (49, 50., True):
            value = rgbd_payload()
            value["objects"]["tea_cup"]["point_count"] = count
            cases.append(value)
        for total in ([1., 2.], [1., float("nan"), 3.], [float("inf"), 2., 3.]):
            value = rgbd_payload()
            value["objects"]["tea_cup"]["sum_xyz_cam"] = total
            cases.append(value)
        value = rgbd_payload()
        value["T_world_optical"] = np.diag([-1., 1., 1., 1.]).tolist()
        cases.append(value)
        for stamp in (dict(sec=True, nanosec=0), dict(sec=10, nanosec=10**9)):
            value = rgbd_payload()
            value["stamp"] = stamp
            cases.append(value)
        cases.append(rgbd_payload("calir"))
        for value in cases:
            with self.subTest(payload=value):
                self.observe(value)
        self.assertEqual(self.logger.warning.call_count, len(cases))
        self.assertFalse(self.node.estimates)
        self.assertTrue(all(not publisher.publish.called
                            for publisher in self.node.pose_publishers.values()))

    def test_empty_rgbd_observation_clears_centroid_without_ground_truth_or_f2g_fallback(self):
        truth = PoseArray(poses=[Pose() for _ in self.node.names])
        truth.header.frame_id = "world"
        with patch.object(localisation.time, "monotonic", return_value=10.):
            self.node._truth(truth)
        self.predict()
        self.observe()
        self.observe(rgbd_payload("camera"))
        self.assertTrue(np.isnan(vector(self.output("rgbd_clair").poses[1])).all())
        self.observe(rgbd_payload(objects={}), now=10.1)
        self.assertTrue(all(np.isnan(vector(pose)).all() for pose in self.output("rgbd_clair").poses))
        self.assertEqual(self.node.pose_publishers["rgbd_clair"].publish.call_count, 2)
        for source in ("camera", "rgbd_camera"):
            self.node.pose_publishers[source].publish.assert_called_once()
            np.testing.assert_allclose(vector(self.output(source).poses[0])[:3], [8., 21., 33.])

    def test_rigid_transform_rejects_nonfinite_nonrigid_and_malformed_matrices(self):
        np.testing.assert_array_equal(localisation.rigid_transform(np.eye(4).tolist()), np.eye(4))
        invalid = [np.eye(3), np.diag([2., 1., 1., 1.]), np.diag([-1., 1., 1., 1.])]
        for row, column, value in ((0, 0, float("nan")), (0, 3, float("inf")), (3, 0, 1.)):
            matrix = np.eye(4)
            matrix[row, column] = value
            invalid.append(matrix)
        for matrix in invalid:
            with self.subTest(matrix=matrix.tolist()), self.assertRaises(ValueError):
                localisation.rigid_transform(matrix.tolist())

    def test_invalid_rotation_payload_warns_without_publishing(self):
        for field in ("T_world_optical", "T_cam_obj"):
            with self.subTest(field=field):
                invalid = payload()
                target = invalid if field == "T_world_optical" else invalid["objects"]["tea_cup"]
                target[field] = np.diag([-1., 1., 1., 1.]).tolist()
                self.predict(invalid)
        self.assertEqual(self.logger.warning.call_count, 2)
        self.assertTrue(all(not publisher.publish.called
                            for publisher in self.node.pose_publishers.values()))
        self.assertFalse(self.node.estimates)

    def test_f2g_and_rgbd_expire_independently_once_with_their_own_capture_stamp(self):
        value = rgbd_payload("camera")
        value["stamp"] = dict(sec=8, nanosec=100)
        self.observe(value, now=10.)
        self.observe(now=11.)
        self.predict(now=11.5)
        with patch.object(localisation.time, "monotonic", return_value=12.):
            self.node._tick()
        self.node.pose_publishers["rgbd_camera"].publish.assert_called_once()
        with patch.object(localisation.time, "monotonic", return_value=12.001):
            self.node._tick()
        result = self.output("rgbd_camera")
        self.assertEqual(result.header.stamp, Time(sec=8, nanosec=100))
        self.assertTrue(all(np.isnan(vector(pose)).all() for pose in result.poses))
        for source in ("camera", "rgbd_clair"):
            self.node.pose_publishers[source].publish.assert_called_once()
            np.testing.assert_allclose(vector(self.output(source).poses[0])[:3], [8., 21., 33.])
        with patch.object(localisation.time, "monotonic", return_value=13.):
            self.node._tick()
        self.node.pose_publishers["rgbd_clair"].publish.assert_called_once()
        with patch.object(localisation.time, "monotonic", return_value=13.001):
            self.node._tick()
        result = self.output("rgbd_clair")
        self.assertEqual(result.header.stamp, Time(sec=10, nanosec=987654321))
        self.assertTrue(all(np.isnan(vector(pose)).all() for pose in result.poses))
        with patch.object(localisation.time, "monotonic", return_value=13.5):
            self.node._tick()
        self.node.pose_publishers["camera"].publish.assert_called_once()
        with patch.object(localisation.time, "monotonic", return_value=13.501):
            self.node._tick()
        result = self.output()
        self.assertEqual(result.header.stamp, Time(sec=9, nanosec=123456789))
        self.assertTrue(all(np.isnan(vector(pose)).all() for pose in result.poses))
        with patch.object(localisation.time, "monotonic", return_value=30.):
            self.node._tick()
        for source in ("camera", "rgbd_camera", "rgbd_clair"):
            self.assertEqual(self.node.pose_publishers[source].publish.call_count, 2)
        self.node.pose_publishers["clair"].publish.assert_not_called()


if __name__ == "__main__":
    unittest.main()
