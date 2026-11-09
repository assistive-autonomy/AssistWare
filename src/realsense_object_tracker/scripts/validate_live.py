#!/usr/bin/env python3
"""Measure both live trackers from an independent ROS subscriber; no robot control."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float64MultiArray, String


def empty():
    return dict(poses=[], clouds=[], metrics=[], euler_unknown=0, states=[], latency_ms=[])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=30.0)
    parser.add_argument('--output', type=Path, default=Path('validation/both_live_2026-10-26.json'))
    args = parser.parse_args()
    rclpy.init()
    node = Node('both_trackers_validation')
    targets = ('tea_cup', 'tea_infuser')
    data = {target: empty() for target in targets}
    subscriptions = []

    def receive(msg, target, kind):
        values = data[target]
        if kind == 'pose':
            if msg.header.frame_id != 'world':
                raise ValueError('Pose output is not in world')
            point = [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z]
            if not np.isfinite(point).all():
                raise ValueError('Non-finite pose')
            values['poses'].append(point)
            stamp_ns = msg.header.stamp.sec*1_000_000_000+msg.header.stamp.nanosec
            values['latency_ms'].append((node.get_clock().now().nanoseconds-stamp_ns)/1e6)
        elif kind == 'points' and msg.width:
            xyz = np.frombuffer(msg.data, dtype='<f4').reshape(-1, 3)
            if msg.header.frame_id != 'world' or not np.isfinite(xyz).all():
                raise ValueError('Invalid world cloud')
            values['clouds'].append(msg.width)
        elif kind == 'metrics':
            values['metrics'].append(json.loads(msg.data))
        elif kind == 'status':
            values['states'].append(msg.data)
        elif kind == 'xyz_pitch_roll_yaw':
            if not all(math.isnan(x) for x in msg.data[3:]):
                raise ValueError('Orientation must remain unknown')
            values['euler_unknown'] += 1

    for target in targets:
        for typ, kind in [(PoseStamped, 'pose'), (PointCloud2, 'points'),
                          (String, 'metrics'), (String, 'status'),
                          (Float64MultiArray, 'xyz_pitch_roll_yaw')]:
            subscriptions.append(node.create_subscription(
                typ, '/object_tracker/'+target+'/'+kind,
                lambda msg, t=target, k=kind: receive(msg, t, k), qos_profile_sensor_data))
    try:
        deadline = time.monotonic()+15
        while not all(data[t]['poses'] for t in targets) and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
        if not all(data[t]['poses'] for t in targets):
            raise RuntimeError('Both targets must be visible and publish world poses before validation')
        data = {target: empty() for target in targets}
        start = time.monotonic()
        while time.monotonic()-start < args.duration:
            rclpy.spin_once(node, timeout_sec=0.05)
        elapsed = time.monotonic()-start
        report = dict(duration_s=elapsed, targets={})
        for target, values in data.items():
            points = np.asarray(values['poses'])
            result = dict(pose_count=len(points), output_hz=len(points)/elapsed,
                          valid_clouds=len(values['clouds']), metrics=values['metrics'],
                          euler_unknown_samples=values['euler_unknown'], states=sorted(set(values['states'])))
            if len(points):
                result.update(centre_mean_m=points.mean(0).tolist(), centre_std_m=points.std(0).tolist(),
                              subscriber_latency_p50_ms=float(np.median(values['latency_ms'])),
                              subscriber_latency_p95_ms=float(np.percentile(values['latency_ms'], 95)))
            if values['clouds']:
                result['median_cloud_points'] = float(np.median(values['clouds']))
            report['targets'][target] = result
        report['pass'] = all(t['output_hz'] >= 10 and t['valid_clouds'] > 0 and t['euler_unknown_samples'] > 0
                             for t in report['targets'].values())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        compact = {t: {k: v for k, v in values.items() if k != 'metrics'}
                   for t, values in report['targets'].items()}
        print(json.dumps(dict(duration_s=elapsed, targets=compact, passed=report['pass']), indent=2))
        return 0 if report['pass'] else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
