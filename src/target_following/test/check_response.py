#!/usr/bin/env python3
"""Move the simulated target slowly and quickly; measure time-aligned TCP tracking."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.qos import qos_profile_sensor_data

from check_isaac import xyz, quaternion, stamp


class ResponseCheck:
    def __init__(self, node):
        self.node = node
        self.latest, self.samples = {}, {"tcp": [], "target": []}
        for key, topic in (("tcp", "/fr3/cartesian_impedance/current_pose"),
                           ("target", "/target_following/target_pose")):
            node.create_subscription(PoseStamped, topic,
                lambda message, name=key: self.receive(name, message), qos_profile_sensor_data)
        self.publisher = node.create_publisher(PoseStamped, "/target_following/set_target", 1)

    def receive(self, key, message):
        point = xyz(message)
        if not np.isfinite(point).all():
            raise AssertionError("Non-finite feedback")
        self.latest[key] = message
        self.samples[key].append([stamp(message), *point])

    def wait(self, condition, timeout=120):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=.02)
            if condition():
                return
        raise AssertionError("Timed out waiting for target following")

    def send(self, position):
        message = PoseStamped()
        message.header.frame_id = "world"
        message.pose.position.x, message.pose.position.y, message.pose.position.z = map(float, position)
        message.pose.orientation.w = 1.
        self.publisher.publish(message)

    def settle(self, goal):
        started = stamp(self.latest["tcp"])
        held = None
        def done():
            nonlocal held
            self.send(goal)
            now = stamp(self.latest["tcp"])
            error = np.linalg.norm(xyz(self.latest["tcp"])+self.offset-goal)
            if error < .002 and np.linalg.norm(xyz(self.latest["target"])-goal) < 1e-6:
                held = now if held is None else held
                return now-held >= .5
            held = None
            return False
        self.wait(done)
        return stamp(self.latest["tcp"])-started

    def trajectory(self, label, centre, peak_speed, axis=0):
        self.settle(centre)
        self.samples = {"tcp": [], "target": []}
        distance = .16
        duration = np.pi*distance/peak_speed
        started = stamp(self.latest["tcp"])
        last = started-1
        wall = time.monotonic()
        def done():
            nonlocal last
            now = stamp(self.latest["tcp"])
            if now < started:
                raise AssertionError("Simulation reset during response check")
            elapsed = min(duration, now-started)
            if now-last >= .005:
                position = centre.copy()
                position[axis] += .5*distance*(1-np.cos(2*np.pi*elapsed/duration))
                self.send(position)
                last = now
            return now-started >= duration
        self.wait(done, timeout=180)
        wall_duration = time.monotonic()-wall
        settled = self.settle(centre)
        tcp, target = (np.array(self.samples[key]) for key in ("tcp", "target"))
        # Interpolate actual USD target feedback onto the same simulation times.
        first = max(tcp[0, 0], target[0, 0])
        end = min(started+duration, tcp[-1, 0], target[-1, 0])
        times = np.arange(first, end, .01)
        hand = np.column_stack([np.interp(times, tcp[:, 0], tcp[:, i]) for i in range(1, 4)])+self.offset
        handle = np.column_stack([np.interp(times, target[:, 0], target[:, i]) for i in range(1, 4)])
        error = np.linalg.norm(hand-handle, axis=1)
        # 100 ms chord speeds suppress finite-difference noise in PhysX feedback.
        hand_speed = np.linalg.norm(hand[10:]-hand[:-10], axis=1)/.1
        target_speed = np.linalg.norm(handle[10:]-handle[:-10], axis=1)/.1
        result = {"trajectory": label, "axis": axis, "requested_peak_speed_m_s": peak_speed,
                  "target_p95_speed_m_s": float(np.percentile(target_speed, 95)),
                  "tcp_p95_speed_m_s": float(np.percentile(hand_speed, 95)),
                  "rms_error_m": float(np.sqrt(np.mean(error**2))),
                  "p95_error_m": float(np.percentile(error, 95)), "max_error_m": float(max(error)),
                  "settle_including_half_second_hold_sim_s": settled, "duration_sim_s": duration,
                  "duration_wall_s": wall_duration, "samples": len(times)}
        print(json.dumps(result), flush=True)
        return result

    def step(self, centre):
        self.settle(centre)
        self.samples = {"tcp": [], "target": []}
        goal = centre+np.array([.12, 0., 0.])
        elapsed = self.settle(goal)
        tcp = np.array(self.samples["tcp"])
        overshoot = max(0., float(np.max(tcp[:, 1]+self.offset[0]-goal[0])))
        self.settle(centre)
        return {"step_m": .12, "settle_including_half_second_hold_sim_s": elapsed,
                "overshoot_m": overshoot}

    def rapid_reversals(self, centre):
        """A hand must brake gently even when the marker reverses instantly."""
        self.settle(centre)
        self.samples = {"tcp": [], "target": []}
        started = stamp(self.latest["tcp"])
        last_phase = None
        def done():
            nonlocal last_phase
            elapsed = stamp(self.latest["tcp"])-started
            phase = min(7, int(elapsed/.35))
            if phase != last_phase:
                self.send(centre+np.array([0., 0., .14 if phase % 2 == 0 else 0.]))
                last_phase = phase
            return elapsed >= 2.8
        self.wait(done)
        self.settle(centre)
        tcp = np.array(self.samples["tcp"])
        t = np.arange(tcp[0, 0], tcp[-1, 0], .01)
        p = np.column_stack([np.interp(t, tcp[:, 0], tcp[:, j]) for j in range(1, 4)])
        # 50 ms secants reject insignificant PhysX/DDS noise.
        velocity = (p[5:]-p[:-5])/.05
        acceleration = (velocity[5:]-velocity[:-5])/.05
        result = {"direction_changes": 7, "marker_jump_m": .14,
                  "tcp_peak_speed_m_s": float(np.linalg.norm(velocity, axis=1).max()),
                  "tcp_peak_acceleration_m_s2": float(np.linalg.norm(acceleration, axis=1).max()),
                  "settled_error_m": float(np.linalg.norm(xyz(self.latest["tcp"])+self.offset-centre))}
        print(json.dumps(result), flush=True)
        return result

    def run(self):
        self.wait(lambda: len(self.latest)==2 and self.publisher.get_subscription_count()>0)
        q = quaternion(self.latest["target"])
        tool = np.array([0., 0., .02])
        self.offset = tool+2*np.cross(q[:3], q[3]*tool+np.cross(q[:3], tool))
        centre = xyz(self.latest["target"])
        if not (.22 < centre[0] < .45 and abs(centre[1]) < .15 and .25 < centre[2] < .55):
            raise AssertionError("Move the target near the home workspace before this check")
        centre[2] = min(centre[2], .35)
        self.settle(centre)
        results = [self.trajectory("slow", centre, .03), self.trajectory("moderate", centre, .15),
                   self.trajectory("rapid_z", centre, .80, axis=2),
                   self.trajectory("moderate_y", centre, .15, axis=1)]
        step = self.step(centre)
        reversals = self.rapid_reversals(centre)
        ratio = results[1]["tcp_p95_speed_m_s"]/results[0]["tcp_p95_speed_m_s"]
        return {"passed": ratio > 4. and results[0]["max_error_m"] < .005
                and results[1]["max_error_m"] < .015
                and results[3]["max_error_m"] < .015 and step["overshoot_m"] < .015
                and results[2]["tcp_p95_speed_m_s"] < .6*results[2]["target_p95_speed_m_s"]
                and reversals["tcp_peak_speed_m_s"] < .42
                and reversals["tcp_peak_acceleration_m_s2"] < 1.6,
                "tcp_fast_to_slow_speed_ratio": ratio,
                "centre": centre.tolist(), "results": results, "step": step, "rapid_reversals": reversals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node("target_following_response_check")
    try:
        report = ResponseCheck(node).run()
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
