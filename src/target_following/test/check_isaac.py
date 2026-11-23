#!/usr/bin/env python3
"""Optional live check: run after target_following's Isaac launch says READY.

This moves the simulated target through several positions. Importing this file
does not create ROS entities or command the robot. Stop/Play the scene first so
the target starts at its normal home position, then run this from a sourced ROS
terminal. It returns the target to a lower working position when successful.
"""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import rclpy
from controller_manager_msgs.srv import ListControllers
from geometry_msgs.msg import PoseStamped
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2
from tf2_msgs.msg import TFMessage


TOPICS = (
    ("tcp", "/fr3/cartesian_impedance/current_pose", PoseStamped),
    ("target", "/target_following/target_pose", PoseStamped),
    ("command", "/fr3/cartesian_impedance/target_pose", PoseStamped),
    ("joints", "/fr3/joint_states", JointState),
    ("fixed_rgb", "/fr3_camera/color/image_raw", Image),
    ("fixed_info", "/fr3_camera/color/camera_info", CameraInfo),
    ("clair_rgb", "/fr3_clair/camera/color/image_raw", Image),
    ("clair_rgb_info", "/fr3_clair/camera/color/camera_info", CameraInfo),
    ("clair_depth", "/fr3_clair/camera/depth/image_raw", Image),
    ("clair_depth_info", "/fr3_clair/camera/depth/camera_info", CameraInfo),
    ("clair_points", "/fr3_clair/camera/depth/points_raw", PointCloud2),
    ("tf", "/tf", TFMessage),
)
CAMERA_TOPICS = tuple(name for name, _, _ in TOPICS if name.startswith(("fixed_", "clair_")))


def xyz(message):
    p = message.pose.position
    return np.array([p.x, p.y, p.z])


def quaternion(message):
    q = message.pose.orientation
    value = np.array([q.x, q.y, q.z, q.w])
    length = np.linalg.norm(value)
    if not np.isfinite(length) or length < 1e-12:
        raise AssertionError("Received an invalid orientation")
    return value/length


def stamp(message):
    return message.header.stamp.sec+message.header.stamp.nanosec/1e9


class IsaacCheck:
    def __init__(self, node, timeout):
        self.node, self.timeout = node, timeout
        self.latest, self.counts = {}, {}
        self.max_command_distance = 0.
        self.results = []
        for name, topic, kind in TOPICS:
            node.create_subscription(kind, topic,
                lambda message, key=name: self.receive(key, message), qos_profile_sensor_data)
        self.publisher = node.create_publisher(PoseStamped, "/target_following/set_target", 1)
        self.client = node.create_client(ListControllers, "/fr3/controller_manager/list_controllers")

    def receive(self, name, message):
        self.latest[name] = message
        self.counts[name] = self.counts.get(name, 0)+1

    def spin(self):
        rclpy.spin_once(self.node, timeout_sec=.05)
        if all(name in self.latest for name in ("tcp", "command")):
            # Ignore unmatched old feedback when a camera temporarily delays DDS.
            if abs(stamp(self.latest["tcp"])-stamp(self.latest["command"])) < .05:
                distance = float(np.linalg.norm(xyz(self.latest["command"])-xyz(self.latest["tcp"])))
                if not math.isfinite(distance):
                    raise AssertionError("Received non-finite Cartesian positions")
                self.max_command_distance = max(self.max_command_distance, distance)

    def wait(self, condition, description):
        deadline = time.monotonic()+self.timeout
        while time.monotonic() < deadline:
            self.spin()
            if condition():
                return
        raise AssertionError(f"Timed out waiting for {description}; message counts: {self.counts}")

    def move(self, label, goal):
        message = PoseStamped()
        message.header.frame_id = "world"
        message.pose.orientation.w = 1.
        message.pose.position.x, message.pose.position.y, message.pose.position.z = map(float, goal)
        for _ in range(4):
            self.publisher.publish(message)
            self.spin()
        settled = None
        started = stamp(self.latest["tcp"])
        deadline = time.monotonic()+self.timeout
        error = angle = float("inf")
        while time.monotonic() < deadline:
            self.spin()
            tcp = self.latest["tcp"]
            now = stamp(tcp)
            if now < started:
                raise AssertionError("Simulation was reset during the check")
            reached = np.linalg.norm(xyz(self.latest["target"])-goal) < 1e-6
            error = float(np.linalg.norm(xyz(tcp)+self.offset-goal))
            angle = 2*math.acos(min(1., abs(float(np.dot(quaternion(tcp), self.orientation)))))
            if reached and error < .004 and angle < .03:
                settled = now if settled is None else settled
                if now-settled > .5:
                    result = {"step": label, "target": goal.tolist(), "position_error_m": error,
                              "orientation_error_rad": angle, "elapsed_sim_s": now-started}
                    self.results.append(result)
                    print("PASS "+json.dumps(result), flush=True)
                    return
            else:
                settled = None
        raise AssertionError(f"{label} failed: position error {error:.6g} m, "
                             f"orientation error {angle:.6g} rad")

    def run(self):
        self.wait(lambda: all(name in self.latest for name, _, _ in TOPICS)
                  and self.publisher.get_subscription_count() > 0, "target follower and camera streams")
        initial = xyz(self.latest["target"])
        self.orientation = quaternion(self.latest["target"])
        tool = np.array([0., 0., .02])
        q = self.orientation
        self.offset = tool+2*np.cross(q[:3], q[3]*tool+np.cross(q[:3], tool))
        # The lowest waypoint is 32 cm below home. Refuse to reuse a target that
        # somebody has already dragged down rather than lowering it again.
        if not np.isfinite(initial).all() or initial[2]-.32 < .12:
            raise AssertionError("Target is too low for this check. Stop/Play Isaac, wait for READY, then retry.")
        if np.linalg.norm(xyz(self.latest["tcp"])+self.offset-initial) > .01:
            raise AssertionError("Target has not settled beside the fingers; wait for READY before checking.")
        self.wait(self.client.service_is_ready, "controller manager")
        future = self.client.call_async(ListControllers.Request())
        self.wait(future.done, "controller states")
        states = {controller.name: controller.state for controller in future.result().controller}
        for name, required in (("arm_cartesian_controller", "active"),
                               ("arm_controller", "inactive"), ("arm_position_controller", "inactive")):
            if states.get(name) != required:
                raise AssertionError(f"Expected {name}={required}, received {states.get(name)}")
        before = dict(self.counts)
        working = initial+np.array([0., 0., -.12])
        self.move("working_height", working)
        for label, delta in (("x", [.04, 0., 0.]), ("y", [.04, .04, 0.]),
                             ("z", [.04, .04, -.04]), ("return", [0., 0., 0.]),
                             ("large_jump_down", [0., 0., -.20]), ("final_return", [0., 0., 0.])):
            self.move(label, working+delta)
        self.wait(lambda: all(self.counts.get(name, 0) > before.get(name, 0)
                              for name in (*CAMERA_TOPICS, "tf")), "camera/TF continuity after movement")
        if self.max_command_distance >= .15:
            raise AssertionError(f"Cartesian command exceeded input bound: {self.max_command_distance} m")
        if not self.latest["joints"].position or not np.isfinite(self.latest["joints"].position).all():
            raise AssertionError("Joint feedback is empty or non-finite")
        dimensions = {}
        for name in ("fixed_rgb", "clair_rgb", "clair_depth", "clair_points"):
            image = self.latest[name]
            if image.width <= 0 or image.height <= 0:
                raise AssertionError(f"Empty camera data: {name}")
            dimensions[name] = [image.width, image.height]
        return {"passed": True, "steps": self.results, "controller_states": states,
                "max_command_to_current_distance_m": self.max_command_distance,
                "message_counts": self.counts, "camera_dimensions": dimensions}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Optional JSON report path; default prints only")
    parser.add_argument("--timeout", type=float, default=120., help="Wall seconds allowed per step (default: 120)")
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    rclpy.init()
    node = rclpy.create_node("target_following_integration_check")
    check = IsaacCheck(node, args.timeout)
    try:
        report = check.run()
    except (AssertionError, RuntimeError) as error:
        report = {"passed": False, "error": str(error), "steps": check.results,
                  "message_counts": check.counts}
    finally:
        node.destroy_node()
        rclpy.shutdown()
    rendered = json.dumps(report, indent=2)+"\n"
    print(rendered, end="")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
