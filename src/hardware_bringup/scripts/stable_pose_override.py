"""Optional localisation poses for displays; raw estimation is never modified."""
from collections import deque
import colorsys
import time

import numpy as np


OBJECTS = ('tea_cup', 'tea_infuser')


def display_colors(objects, colors=None):
    """Isaac receives BGR colours from the shared launch configuration."""
    if colors is None:
        known = {'tea_cup': (40, 180, 255), 'tea_infuser': (255, 220, 40)}
        colors = [known.get(name, tuple(round(value*255) for value in
                  colorsys.hsv_to_rgb(index*.61803398875 % 1., .75, 1.))[::-1])
                  for index, name in enumerate(objects)]
    values = np.asarray(colors, dtype=float)
    if values.shape != (len(objects), 3) or not np.isfinite(values).all() or np.any((values < 0) | (values > 255)):
        raise ValueError('Provide one BGR colour with values in [0, 255] per object')
    return values


class StablePoseOverrides:
    def __init__(self, node, timeout_s=.6, max_age_s=2.5, objects=OBJECTS):
        from geometry_msgs.msg import PoseStamped

        self.timeout_s, self.max_age_s = timeout_s, max_age_s
        self.objects = tuple(objects)
        self.poses, self.stamps, self.fixed_sizes = {}, {}, {}
        self.sizes = {name: deque(maxlen=9) for name in self.objects}
        self.size_stamps = {}
        self.raw_boxes = {}
        self.node = node
        self.subscriptions = [node.create_subscription(
            PoseStamped, '/'+name+'_pose', lambda msg, key=name: self.receive(msg, key), 1)
            for name in self.objects]

    def receive(self, message, name):
        if name not in self.sizes:
            return
        stamp = message.header.stamp
        capture_s = stamp.sec+stamp.nanosec/1e9
        if (stamp.sec < 0 or not 0 <= stamp.nanosec < 10**9
                or capture_s < self.stamps.get(name, -1.)):
            return
        p, q = message.pose.position, message.pose.orientation
        values = np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
        now = self.node.get_clock().now().nanoseconds/1e9
        if not -.05 <= now-capture_s <= self.max_age_s:
            return
        self.stamps[name] = capture_s
        if (message.header.frame_id != 'world' or not np.isfinite(values).all()
                or not np.isclose(np.dot(values[3:], values[3:]), 1., atol=.001)):
            self.poses.pop(name, None)
            self.fixed_sizes.pop(name, None)
            return
        x, y, z, w = values[3:]/np.linalg.norm(values[3:])
        matrix = np.eye(4)
        matrix[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                         [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                         [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
        matrix[:3, 3] = values[:3]
        self.poses[name] = (matrix, capture_s, time.monotonic())

    def select(self, name, raw_matrix, raw_size, now_s, capture_s=None):
        """Use fresh localisation and fixed dimensions, otherwise the raw box."""
        raw_size = np.asarray(raw_size, dtype=float)
        if capture_s is None or self.size_stamps.get(name) != capture_s:
            self.sizes[name].append(raw_size.copy())
            self.size_stamps[name] = capture_s
            self.raw_boxes[name] = (np.asarray(raw_matrix).copy(), raw_size.copy(),
                                    now_s if capture_s is None else capture_s, time.monotonic())
        entry = self.poses.get(name)
        if (entry is None or not -.05 <= now_s-entry[1] <= self.max_age_s
                or time.monotonic()-entry[2] > self.timeout_s):
            self.fixed_sizes.pop(name, None)
            return raw_matrix, raw_size, False
        if name not in self.fixed_sizes:
            self.fixed_sizes[name] = np.median(np.asarray(self.sizes[name]), axis=0)
        return entry[0].copy(), self.fixed_sizes[name].copy(), True

    def select_missing(self, name, now_s):
        """Coast over a missed raw detection only with fresh localisation."""
        box = self.raw_boxes.get(name)
        if box is None or not -.05 <= now_s-box[2] <= 2. or time.monotonic()-box[3] > 2.:
            return None
        matrix, size, active = self.select(name, box[0], box[1], now_s, box[2])
        return (matrix, size, active) if active else None

    def clear(self):
        self.poses.clear()
        self.stamps.clear()
        self.fixed_sizes.clear()
        self.size_stamps.clear()
        self.raw_boxes.clear()
        for sizes in self.sizes.values():
            sizes.clear()

    def close(self):
        for subscription in self.subscriptions:
            self.node.destroy_subscription(subscription)
