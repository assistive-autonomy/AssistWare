"""Object geometry follows input poses without changing its local template."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np


SPEC = importlib.util.spec_from_file_location(
    "fr3_geometry_under_test", Path(__file__).resolve().parents[1] / "scripts/fr3_node.py")
fr3 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fr3)


class ObjectPoseGeometryTests(unittest.TestCase):
    def setUp(self):
        # A scaled native mesh with a fixed offset in its object's rigid frame.
        self.mesh = np.diag([.0011, .0009, .0013, 1.])
        self.mesh[3, :3] = [.012, -.007, .003]
        self.box = np.array([.006, -.004, .035])
        self.pose = np.array([.4, -.2, .1, 0., 0., 0., 1.])

    def test_original_pose_matches_legacy_scaled_usd_world_transform(self):
        # Native child rotation/offset, nonuniform root scale, and metre conversion.
        child = np.array([[0., 0., -1., 0.], [0., 1., 0., 0.],
                          [1., 0., 0., 0.], [3., -2., 7., 1.]])
        scale = np.diag([.095, .108, .083, 1.])
        yaw = .63
        c, s = np.cos(yaw), np.sin(yaw)
        root = np.array([[c, s, 0., 0.], [-s, c, 0., 0.],
                         [0., 0., 1., 0.], [45., -21., 17., 1.]])
        units = .01
        legacy_world = child @ scale @ root
        local_mesh = child @ scale
        local_mesh[:, :3] *= units
        local_box = np.array([4., 12., -6.]) @ scale[:3, :3] * units
        pose = np.r_[root[3, :3]*units, 0., 0., np.sin(yaw/2), np.cos(yaw/2)]
        expected_box = local_box @ root[:3, :3] + pose[:3]

        for name in ("tea_cup", "tea_infuser", "plate"):
            with self.subTest(name=name):
                box, grasp = fr3.place_object_geometry(name, local_mesh, local_box, pose)
                legacy = fr3.get_obj_grasp_point(name, legacy_world, expected_box, units)
                np.testing.assert_allclose(box, expected_box, atol=1e-12)
                np.testing.assert_allclose(grasp, legacy, atol=1e-12)

    def test_translation_moves_grasp_and_box_without_mutating_inputs(self):
        original_mesh, original_box, original_pose = (
            self.mesh.copy(), self.box.copy(), self.pose.copy())
        box, grasp = fr3.place_object_geometry("tea_cup", self.mesh, self.box, self.pose)
        delta = np.array([.23, -.41, .17])
        moved_pose = self.pose.copy()
        moved_pose[:3] += delta
        moved_box, moved_grasp = fr3.place_object_geometry(
            "tea_cup", self.mesh, self.box, moved_pose)
        np.testing.assert_allclose(moved_box-box, delta, atol=1e-12)
        np.testing.assert_allclose(moved_grasp[:3]-grasp[:3], delta, atol=1e-12)
        np.testing.assert_allclose(moved_grasp[3:], grasp[3:], atol=1e-12)
        np.testing.assert_array_equal(self.mesh, original_mesh)
        np.testing.assert_array_equal(self.box, original_box)
        np.testing.assert_array_equal(self.pose, original_pose)
        np.testing.assert_array_equal(moved_pose[:3], original_pose[:3]+delta)

    def test_yaw_and_tilt_move_local_point_but_keep_gripper_downward(self):
        # Rz(90 degrees) Rx(30 degrees), deliberately tilting the object.
        angle = np.pi/6
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[0., -c, s], [1., 0., 0.], [0., s, c]])
        h = np.sqrt(.5)
        pose = self.pose.copy()
        pose[3:] = [h*np.sin(angle/2), h*np.sin(angle/2),
                    h*np.cos(angle/2), h*np.cos(angle/2)]
        box, grasp = fr3.place_object_geometry("tea_cup", self.mesh, self.box, pose)
        radial = np.array([.924402, 0., .381420])
        local_point = (np.array([-9.00055, 78., 0.])-37.1*radial) @ self.mesh[:3, :3] + self.mesh[3, :3]
        heading = rotation @ (np.array([.924402, 0., .381420]) @ self.mesh[:3, :3])
        yaw = np.arctan2(heading[1], heading[0])+np.pi/2
        np.testing.assert_allclose(box, rotation @ self.box + pose[:3], atol=1e-12)
        np.testing.assert_allclose(grasp[:3], rotation @ local_point + pose[:3], atol=1e-12)
        np.testing.assert_allclose(grasp[3:], [np.cos(yaw/2), np.sin(yaw/2), 0., 0.], atol=1e-12)
        np.testing.assert_allclose(fr3._rotation(grasp[3:])[:, 2], [0., 0., -1.], atol=1e-12)

    def test_cup_pinches_upper_wall_opposite_handle_with_radial_closing_axis(self):
        target = fr3.get_obj_grasp_point('tea_cup', np.eye(4), [0., 0., 0.])
        handle = np.array([.924402, 0., .381420])
        np.testing.assert_allclose(target[:3], np.array([-9.00055, 78., 0.])-37.1*handle)
        self.assertAlmostEqual(target[1], 78.)
        # Native +Y is up; turn that local cup upright in world metres.
        mesh = np.array([[.001, 0., 0., 0.], [0., 0., .001, 0.],
                         [0., -.001, 0., 0.], [0., 0., 0., 1.]])
        target = fr3.get_obj_grasp_point('tea_cup', mesh, [0., 0., 0.])
        rotation = fr3._rotation(target[3:])
        world_handle = handle @ mesh[:3, :3]
        world_handle /= np.linalg.norm(world_handle)
        np.testing.assert_allclose(rotation[:, 1], world_handle, atol=1e-12)
        np.testing.assert_allclose(rotation[:, 2], [0., 0., -1.], atol=1e-12)
        centre = np.array([-9.00055, 0., 0.]) @ mesh[:3, :3]
        # Open fingers at +/-40 mm: inside finger near centre, outside far beyond rim.
        inside = target[:3]+.04*rotation[:, 1]-centre
        outside = target[:3]-.04*rotation[:, 1]-centre
        self.assertLess(np.linalg.norm(inside[:2]), .01)
        self.assertGreater(np.linalg.norm(outside[:2]), .07)

    def test_invalid_pose_never_produces_geometry(self):
        invalid = [np.zeros(7), self.pose[:6], np.r_[self.pose, 0.]]
        for index in range(7):
            for value in (np.nan, np.inf):
                pose = self.pose.copy()
                pose[index] = value
                invalid.append(pose)
        for pose in invalid:
            with self.subTest(pose=pose.tolist()), self.assertRaises(ValueError):
                fr3.place_object_geometry("tea_cup", self.mesh, self.box, pose)


if __name__ == "__main__":
    unittest.main()
