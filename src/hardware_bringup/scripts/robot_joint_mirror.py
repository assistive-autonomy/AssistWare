"""Display measured FR3 joints by USD forward kinematics, without stepping physics."""
import math
import time


ARM_JOINTS = tuple(f'fr3_joint{i}' for i in range(1, 8))
FINGER_JOINTS = ('fr3_finger_joint1', 'fr3_finger_joint2')


def joint_positions(message, joint_prefix, limits):
    """Require one complete arm sample; map by exact names, never array order."""
    if len(message.name) != len(message.position) or len(set(message.name)) != len(message.name):
        raise ValueError('JointState names and positions must be equally sized and unique')
    incoming = dict(zip(message.name, message.position))
    if any(joint_prefix+name not in incoming for name in ARM_JOINTS):
        raise ValueError('JointState must contain all seven FR3 arm joints')
    result = {}
    for name in ARM_JOINTS+FINGER_JOINTS:
        key = joint_prefix+name
        if key not in incoming or name not in limits:
            continue
        value = float(incoming[key])
        low, high = limits[name]
        if not math.isfinite(value) or not low-.001 <= value <= high+.001:
            raise ValueError(f'Invalid measured position for {key}')
        result[name] = value
    return result


class JointChain:
    """The composed USD joint frames define the FK, including fixed hand links."""
    def __init__(self, stage, robot_path='/World/fr3'):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        self.stage, self.joints, self.limits, self.positions = stage, [], {}, {}
        robot = stage.GetPrimAtPath(robot_path)
        if not robot:
            raise ValueError(f'Missing robot {robot_path}')
        pending = []
        for prim in Usd.PrimRange(robot):
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            parents, children = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if not parents:  # The root fixed joint anchors the already registered base.
                continue
            if len(parents) != 1 or len(children) != 1:
                raise ValueError(f'Expected a single parent and child at {prim.GetPath()}')
            if not parents[0].HasPrefix(robot.GetPath()) or not children[0].HasPrefix(robot.GetPath()):
                raise ValueError('Robot joints must connect bodies inside the robot')
            if not any(prim.IsA(kind) for kind in (UsdPhysics.RevoluteJoint, UsdPhysics.PrismaticJoint,
                                                  UsdPhysics.FixedJoint)):
                raise ValueError(f'Unsupported display joint {prim.GetPath()}')
            frames = []
            for position, rotation in ((joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
                                       (joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())):
                quaternion = Gf.Quatd(float(rotation.GetReal()), Gf.Vec3d(*rotation.GetImaginary())).GetNormalized()
                matrix = Gf.Matrix4d().SetRotate(quaternion)
                matrix.SetTranslateOnly(Gf.Vec3d(*position))
                frames.append(matrix)
            name = prim.GetName()
            angular = prim.IsA(UsdPhysics.RevoluteJoint)
            linear = prim.IsA(UsdPhysics.PrismaticJoint)
            axis = prim.GetAttribute('physics:axis').Get() if angular or linear else 'X'
            if axis not in ('X', 'Y', 'Z'):
                raise ValueError(f'Invalid joint axis at {prim.GetPath()}')
            state = prim.GetAttribute('state:angular:physics:position' if angular else 'state:linear:physics:position')
            value = state.Get() if state else None
            value = float(value) if value is not None else 0.
            if angular:
                value = math.radians(value)
            self.positions[name] = value
            if angular or linear:
                low, high = (float(prim.GetAttribute('physics:'+bound+'Limit').Get()) for bound in ('lower', 'upper'))
                self.limits[name] = (math.radians(low), math.radians(high)) if angular else (low, high)
            pending.append(dict(name=name, parent=parents[0], child=children[0], frames=frames,
                                axis=Gf.Vec3d.Axis(('X', 'Y', 'Z').index(axis)), angular=angular,
                                linear=linear, prim=prim, state=state))
        if not set(ARM_JOINTS).issubset(self.limits):
            raise ValueError('The USD must contain all seven FR3 revolute joints')
        while pending:
            children = {joint['child'] for joint in pending}
            ready = [joint for joint in pending if joint['parent'] not in children]
            if not ready:
                raise ValueError('Robot joints contain a cycle')
            for joint in ready:
                if not stage.GetPrimAtPath(joint['parent']) or not stage.GetPrimAtPath(joint['child']):
                    raise ValueError('Robot joint refers to a missing body')
                self.joints.append(joint)
                pending.remove(joint)
        self.transforms = {}
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for joint in self.joints:
                body = stage.GetPrimAtPath(joint['child'])
                xform = UsdGeom.Xformable(body)
                original = xform.GetLocalTransformation()
                self.transforms[joint['child']] = xform.MakeMatrixXform()
                self.transforms[joint['child']].Set(original)

    def apply(self, positions):
        from pxr import Gf, Usd, UsdGeom

        self.positions.update(positions)
        cache = UsdGeom.XformCache()
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for joint in self.joints:
                motion = Gf.Matrix4d(1.)
                value = self.positions[joint['name']]
                if joint['angular']:
                    motion.SetRotate(Gf.Rotation(joint['axis'], math.degrees(value)))
                elif joint['linear']:
                    motion.SetTranslate(joint['axis']*value)
                parent = self.stage.GetPrimAtPath(joint['parent'])
                child = self.stage.GetPrimAtPath(joint['child'])
                frame0, frame1 = joint['frames']
                # Gf uses row vectors: inverse(J1) * motion(q) * J0 * world(parent).
                world = frame1.GetInverse()*motion*frame0*cache.GetLocalToWorldTransform(parent)
                local = world*cache.GetLocalToWorldTransform(child.GetParent()).GetInverse()
                self.transforms[joint['child']].Set(local)
                if joint['state'] and (joint['angular'] or joint['linear']):
                    joint['state'].Set(math.degrees(value) if joint['angular'] else value)
                cache.Clear()


class RobotJointMirror:
    def __init__(self, stage, node=None, topic='/hardware_bringup/robot_joint_states',
                 joint_prefix='clare_', max_age_s=1.):
        from sensor_msgs.msg import JointState
        from rclpy.qos import qos_profile_sensor_data

        self.chain = JointChain(stage)
        self.joint_prefix, self.max_age_s = joint_prefix, max_age_s
        self.context = self.executor = None
        if node is None:
            import rclpy
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.signals import SignalHandlerOptions

            self.context = Context()
            rclpy.init(context=self.context, signal_handler_options=SignalHandlerOptions.NO)
            node = rclpy.create_node('hardware_robot_mirror', context=self.context, use_global_arguments=False)
            self.executor = SingleThreadedExecutor(context=self.context)
            self.executor.add_node(node)
        self.node, self.pending, self.positions = node, None, {}
        self.stamp, self.received = -1., None
        self.stale = False
        self.subscription = node.create_subscription(JointState, topic, self.receive, qos_profile_sensor_data)
        self.node.get_logger().info(f'Waiting for measured FR3 joints on {topic}; visual mirroring only.')

    def receive(self, message):
        try:
            stamp = message.header.stamp
            if stamp.sec < 0 or not 0 <= stamp.nanosec < 10**9:
                raise ValueError('Invalid measured-joint timestamp')
            captured = stamp.sec+stamp.nanosec/1e9
            now = self.node.get_clock().now().nanoseconds/1e9
            if not -.05 <= now-captured <= self.max_age_s or captured < self.stamp:
                return
            positions = joint_positions(message, self.joint_prefix, self.chain.limits)
            self.pending = positions
            self.stamp, self.received = captured, time.monotonic()
            self.stale = False
        except (ValueError, TypeError, OverflowError) as error:
            self.node.get_logger().warning(f'Rejected measured joints: {error}', throttle_duration_sec=5.)

    def update(self):
        if self.executor is not None:
            for _ in range(4):
                self.executor.spin_once(timeout_sec=0.)
        now = self.node.get_clock().now().nanoseconds/1e9
        fresh = (self.received is not None and -.05 <= now-self.stamp <= self.max_age_s
                 and time.monotonic()-self.received <= self.max_age_s)
        if not fresh:
            self.pending = None
            if self.received is not None and not self.stale:
                self.node.get_logger().warning('Measured FR3 joints are stale; holding the last visual pose.')
                self.stale = True
            return
        if self.pending is not None:
            positions, self.pending = self.pending, None
            first = not self.positions
            self.chain.apply(positions)
            self.positions = self.chain.positions.copy()
            if first:
                values = ', '.join(f'{self.positions[name]:+.6f}' for name in ARM_JOINTS)
                self.node.get_logger().info(f'FR3 JOINT MIRROR ACTIVE: [{values}] rad; physics remains stopped.')

    def close(self):
        if self.executor is not None:
            self.executor.shutdown()
            self.node.destroy_node()
            self.context.try_shutdown()
        else:
            self.node.destroy_subscription(self.subscription)
