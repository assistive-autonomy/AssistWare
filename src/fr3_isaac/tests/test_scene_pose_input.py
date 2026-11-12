"""Check incoming scene poses with real ROS messages, without starting Isaac."""

import copy
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from geometry_msgs.msg import Pose, PoseArray
from std_msgs.msg import Header


SOURCE = Path(__file__).resolve().parents[1] / "scripts/fr3_node.py"
SPEC = importlib.util.spec_from_file_location("fr3_scene_pose_input", SOURCE)
FR3 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FR3)


def pose_values(pose):
    return (pose.position.x, pose.position.y, pose.position.z,
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w)


class ScenePoseInputTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.addCleanup(patch.stopall)
        patch.object(FR3, "time", SimpleNamespace(monotonic=lambda: self.now)).start()
        patch.dict(FR3.SETTINGS, {"scene_objects": {"paths": [
            "/World/plate", "/World/tea_infuser", "/World/blue_ceramic_plate", "/World/tea_cup",
        ]}}, clear=True).start()
        self.publisher = FR3.ScenePosePublisher(stage=None)
        self.publisher._Pose = Pose
        self.publisher._PoseArray = PoseArray
        self.publisher._node = Mock()
        self.header = Header(frame_id="world")
        self.header.stamp.sec = 999

    def message(self, stamp=5):
        message = PoseArray(header=Header(frame_id="world"))
        message.header.stamp.sec = stamp
        message.header.stamp.nanosec = 123
        for index in range(4):
            pose = Pose()
            pose.position.x = 0.1 * index
            pose.position.y = 0.2
            pose.position.z = 0.3
            pose.orientation.w = 1.0
            message.poses.append(pose)
        return message

    def selected(self):
        return self.publisher._selected_object_poses(self.header)

    def assert_unknown(self, message):
        self.assertEqual(len(message.poses), 4)
        self.assertTrue(all(math.isnan(value) for pose in message.poses
                            for value in pose_values(pose)))

    def test_missing_input_preserves_order_and_uses_supplied_header(self):
        selected = self.selected()
        self.assertEqual(selected.header, self.header)
        self.assert_unknown(selected)

    def test_receipt_age_is_independent_of_ros_stamp(self):
        for stamp in (0, 2_000_000_000):
            with self.subTest(stamp=stamp):
                self.publisher.on_stop()
                message = self.message(stamp=stamp)
                self.publisher._receive_object_poses(message)
                self.now += 2.0
                selected = self.selected()
                self.assertEqual(selected.header, message.header)
                self.assertEqual(selected.poses, message.poses)
                self.now += 0.001
                selected = self.selected()
                self.assertEqual(selected.header, message.header)
                self.assert_unknown(selected)

    def test_repeated_stamp_does_not_keep_old_pose_alive(self):
        message = self.message()
        self.publisher._receive_object_poses(message)
        self.now = 101.9
        self.publisher._receive_object_poses(copy.deepcopy(message))
        self.now = 102.01
        self.assert_unknown(self.selected())
        message.header.stamp.nanosec += 1
        self.publisher._receive_object_poses(message)
        self.assertEqual(self.selected().poses, message.poses)

    def test_normalizes_received_quaternion_without_mutating_input(self):
        message = self.message()
        message.poses[1].orientation.z = 2.0
        message.poses[1].orientation.w = 2.0
        original = copy.deepcopy(message)
        self.publisher._receive_object_poses(message)
        selected = self.selected()
        self.assertEqual(message, original)
        self.assertEqual(selected.header, message.header)
        self.assertAlmostEqual(selected.poses[1].orientation.z, math.sqrt(0.5))
        self.assertAlmostEqual(selected.poses[1].orientation.w, math.sqrt(0.5))
        self.assertEqual(pose_values(selected.poses[0]), pose_values(message.poses[0]))

    def test_invalid_rows_become_all_nan_without_losing_valid_rows(self):
        message = self.message()
        message.poses[1].position.x = math.nan
        message.poses[2].orientation.w = 0.0
        message.poses[3].orientation.z = math.inf
        self.publisher._receive_object_poses(message)
        selected = self.selected()
        self.assertEqual(len(selected.poses), 4)
        self.assertEqual(pose_values(selected.poses[0]), pose_values(message.poses[0]))
        for pose in selected.poses[1:]:
            self.assertTrue(all(math.isnan(value) for value in pose_values(pose)))

    def test_wrong_frame_or_length_clears_previous_input_and_warns(self):
        invalid = []
        for frame in ("", "camera"):
            message = self.message()
            message.header.frame_id = frame
            invalid.append(message)
        message = self.message()
        message.poses.pop()
        invalid.append(message)
        message = self.message()
        message.poses.append(Pose())
        invalid.append(message)
        for message in invalid:
            with self.subTest(frame=message.header.frame_id, length=len(message.poses)):
                self.publisher._receive_object_poses(self.message())
                logger = self.publisher._node.get_logger.return_value
                logger.warning.reset_mock()
                self.publisher._receive_object_poses(message)
                selected = self.selected()
                self.assertEqual(selected.header, self.header)
                self.assert_unknown(selected)
                logger.warning.assert_called()

    def test_stop_discards_input_and_accepts_same_stamp_on_restart(self):
        message = self.message()
        self.publisher._receive_object_poses(message)
        self.publisher.on_stop()
        selected = self.selected()
        self.assertEqual(selected.header, self.header)
        self.assert_unknown(selected)
        self.now += 10.0
        self.publisher._receive_object_poses(message)
        self.assertEqual(self.selected().poses, message.poses)


if __name__ == "__main__":
    unittest.main()
