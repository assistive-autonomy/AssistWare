"""Measured joint arrays drive only paused USD link poses, never robot commands."""
import importlib.util
import math
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import xml.etree.ElementTree as ET

import numpy as np
import pytest


PACKAGE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('robot_joint_mirror', PACKAGE/'scripts/robot_joint_mirror.py')
MIRROR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MIRROR)
Q = [0.25, -.4, .3, -1.9, -.2, 1.6, .5]


def message(values=Q, names=None, stamp=100.):
    names = names if names is not None else ['clare_'+name for name in MIRROR.ARM_JOINTS]
    sec, ns = divmod(round(stamp*1e9), 10**9)
    return SimpleNamespace(name=names, position=list(values), header=SimpleNamespace(
        stamp=SimpleNamespace(sec=sec, nanosec=ns)))


def test_joint_positions_map_by_explicit_prefix_and_names_not_array_order():
    limits = {name: (-4., 4.) for name in MIRROR.ARM_JOINTS}
    names = ['clare_'+name for name in MIRROR.ARM_JOINTS]
    result = MIRROR.joint_positions(message(Q[::-1], names[::-1]), 'clare_', limits)
    assert result == dict(zip(MIRROR.ARM_JOINTS, Q))
    with pytest.raises(ValueError):
        MIRROR.joint_positions(message(Q, names), '', limits)


@pytest.mark.parametrize('names,values', [
    (['clare_'+n for n in MIRROR.ARM_JOINTS][:-1], Q[:-1]),
    (['clare_'+n for n in MIRROR.ARM_JOINTS], Q[:-1]),
    (['clare_fr3_joint1']*7, Q),
    (['clare_'+n for n in MIRROR.ARM_JOINTS], [np.nan]+Q[1:]),
    (['clare_'+n for n in MIRROR.ARM_JOINTS], [np.inf]+Q[1:]),
    (['clare_'+n for n in MIRROR.ARM_JOINTS], [50.]+Q[1:]),
])
def test_partial_duplicate_nonfinite_and_out_of_range_samples_are_atomic_rejections(names, values):
    limits = {name: (-4., 4.) for name in MIRROR.ARM_JOINTS}
    with pytest.raises(ValueError):
        MIRROR.joint_positions(message(values, names), 'clare_', limits)


def test_optional_fingers_are_named_and_validated_without_requiring_gripper_feedback():
    limits = {name: (-4., 4.) for name in MIRROR.ARM_JOINTS}
    limits.update({name: (0., .04) for name in MIRROR.FINGER_JOINTS})
    arm = MIRROR.joint_positions(message(), 'clare_', limits)
    assert set(arm) == set(MIRROR.ARM_JOINTS)
    names = ['clare_'+name for name in MIRROR.ARM_JOINTS+MIRROR.FINGER_JOINTS]
    both = MIRROR.joint_positions(message(Q+[.025, .025], names), 'clare_', limits)
    assert all(both[name] == .025 for name in MIRROR.FINGER_JOINTS)
    with pytest.raises(ValueError):
        MIRROR.joint_positions(message(Q+[.1, .025], names), 'clare_', limits)


@pytest.fixture
def usd():
    pytest.importorskip('pxr')
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    return SimpleNamespace(Gf=Gf, Usd=Usd, UsdGeom=UsdGeom, UsdPhysics=UsdPhysics)


def artificial_stage(usd):
    Gf, UsdGeom, UsdPhysics = usd.Gf, usd.UsdGeom, usd.UsdPhysics
    stage = usd.Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, '/World/fr3')
    root.AddTranslateOp().Set(Gf.Vec3d(.048438, -.3, .2))
    root.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), 25.).GetQuat()))
    root.AddScaleOp().Set(Gf.Vec3f(1., 1., 1.))
    for i in range(8):
        body = UsdGeom.Xform.Define(stage, f'/World/fr3/link{i}')
        body.AddTranslateOp().Set(Gf.Vec3d(0., 0., i*.1))
    for i in range(1, 8):
        joint = UsdPhysics.RevoluteJoint.Define(stage, f'/World/fr3/link{i-1}/fr3_joint{i}')
        joint.CreateBody0Rel().SetTargets([f'/World/fr3/link{i-1}'])
        joint.CreateBody1Rel().SetTargets([f'/World/fr3/link{i}'])
        joint.CreateLocalPos0Attr(Gf.Vec3f(0., 0., .1))
        joint.CreateLocalRot0Attr(Gf.Quatf(1., Gf.Vec3f(0.)))
        joint.CreateLocalPos1Attr(Gf.Vec3f(.01, 0., 0.))
        joint.CreateLocalRot1Attr(Gf.Quatf(1., Gf.Vec3f(0.)))
        joint.CreateAxisAttr('Z')
        joint.CreateLowerLimitAttr(-180.)
        joint.CreateUpperLimitAttr(180.)
    return stage


def test_real_usd_fk_obeys_joint_constraints_and_keeps_base_root_and_source_layer(usd):
    stage = artificial_stage(usd)
    root_before = stage.GetRootLayer().ExportToString()
    base = stage.GetPrimAtPath('/World/fr3/link0')
    root = stage.GetPrimAtPath('/World/fr3')
    root_matrix = np.array(usd.UsdGeom.XformCache().GetLocalToWorldTransform(root))
    base_matrix = np.array(usd.UsdGeom.XformCache().GetLocalToWorldTransform(base))
    chain = MIRROR.JointChain(stage)
    positions = dict(zip(MIRROR.ARM_JOINTS, Q))
    chain.apply(positions)
    cache = usd.UsdGeom.XformCache()
    world = base_matrix.T
    for i, angle in enumerate(Q, 1):
        c, s = math.cos(angle), math.sin(angle)
        motion = np.array([[c,-s,0.,0.], [s,c,0.,0.], [0.,0.,1.,0.], [0.,0.,0.,1.]])
        frame0, frame1 = np.eye(4), np.eye(4)
        frame0[2,3], frame1[0,3] = .1, .01
        world = world @ frame0 @ motion @ np.linalg.inv(frame1)
        actual = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f'/World/fr3/link{i}'))).T
        np.testing.assert_allclose(actual, world, atol=3e-8)
    np.testing.assert_array_equal(np.array(cache.GetLocalToWorldTransform(root)), root_matrix)
    np.testing.assert_array_equal(np.array(cache.GetLocalToWorldTransform(base)), base_matrix)
    assert root.GetAttribute('xformOp:scale').Get() == usd.Gf.Vec3f(1.)
    assert stage.GetRootLayer().ExportToString() == root_before
    # A second input is absolute; FK must not accumulate rotations.
    chain.apply(positions)
    np.testing.assert_allclose(np.array(usd.UsdGeom.XformCache().GetLocalToWorldTransform(
        stage.GetPrimAtPath('/World/fr3/link7'))).T, world, atol=3e-8)


class Node:
    def __init__(self):
        self.now = 100.1
        self.logger = Mock()
        self.destroy_subscription = Mock()
        self.create_subscription = Mock(return_value=object())
    def get_logger(self):
        return self.logger
    def get_clock(self):
        return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=round(self.now*1e9)))


def test_render_thread_applies_only_valid_new_fresh_samples_and_stale_holds_last_pose(usd, monkeypatch):
    node, stage = Node(), artificial_stage(usd)
    mono = [10.]
    monkeypatch.setattr(MIRROR.time, 'monotonic', lambda: mono[0])
    mirror = MIRROR.RobotJointMirror(stage, node=node)
    mirror.receive(message())
    assert mirror.positions == {}  # ROS callback never writes USD.
    mirror.update()
    assert all(mirror.positions[name] == value for name, value in zip(MIRROR.ARM_JOINTS, Q))
    held = np.array(usd.UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath('/World/fr3/link7')))
    mirror.receive(message([1.]*7, stamp=99.9))  # older than the applied sample
    mirror.update()
    np.testing.assert_array_equal(np.array(usd.UsdGeom.XformCache().GetLocalToWorldTransform(
        stage.GetPrimAtPath('/World/fr3/link7'))), held)
    node.now, mono[0] = 101.2, 11.2
    mirror.receive(message([1.]*7, stamp=100.))  # stale capture
    mirror.update()
    assert mirror.stale and mirror.pending is None
    np.testing.assert_array_equal(np.array(usd.UsdGeom.XformCache().GetLocalToWorldTransform(
        stage.GetPrimAtPath('/World/fr3/link7'))), held)
    mirror.receive(message(stamp=102.))  # future capture
    assert mirror.pending is None
    mirror.close()
    node.destroy_subscription.assert_called_once_with(mirror.subscription)


def test_sample_that_expires_before_render_is_never_applied_and_fresh_recovery_is_absolute(usd, monkeypatch):
    node, stage = Node(), artificial_stage(usd)
    mono = [10.]
    monkeypatch.setattr(MIRROR.time, 'monotonic', lambda: mono[0])
    mirror = MIRROR.RobotJointMirror(stage, node=node)
    mirror.receive(message())
    node.now, mono[0] = 101.2, 11.2
    mirror.update()
    assert not mirror.positions and mirror.pending is None
    mirror.receive(message(stamp=101.2))
    mirror.update()
    assert mirror.positions['fr3_joint4'] == Q[3]
    mirror.receive(message(Q[:-1], ['clare_'+n for n in MIRROR.ARM_JOINTS][:-1], stamp=101.21))
    mirror.update()
    assert mirror.positions['fr3_joint4'] == Q[3]
    mirror.close()


def test_measured_fingers_open_oppositely_in_metres_without_moving_arm_or_base(usd):
    from pxr import Sdf

    Gf, UsdGeom, UsdPhysics = usd.Gf, usd.UsdGeom, usd.UsdPhysics
    stage = artificial_stage(usd)
    hand = UsdGeom.Xform.Define(stage, '/World/fr3/hand').GetPrim()
    fixed = UsdPhysics.FixedJoint.Define(stage, '/World/fr3/link7/hand_joint')
    fixed.CreateBody0Rel().SetTargets(['/World/fr3/link7'])
    fixed.CreateBody1Rel().SetTargets([hand.GetPath()])
    fixed.CreateLocalPos0Attr(Gf.Vec3f(.02, .01, .04))
    fixed.CreateLocalRot0Attr(Gf.Quatf(Gf.Rotation(Gf.Vec3d.ZAxis(), -30.).GetQuat()))
    fixed.CreateLocalPos1Attr(Gf.Vec3f(0.))
    fixed.CreateLocalRot1Attr(Gf.Quatf(1., Gf.Vec3f(0.)))
    fingers = []
    for i, sign in ((1, 1.), (2, -1.)):
        body = UsdGeom.Xform.Define(stage, f'/World/fr3/finger{i}').GetPrim()
        joint = UsdPhysics.PrismaticJoint.Define(stage, f'/World/fr3/hand/fr3_finger_joint{i}')
        joint.CreateBody0Rel().SetTargets([hand.GetPath()])
        joint.CreateBody1Rel().SetTargets([body.GetPath()])
        joint.CreateLocalPos0Attr(Gf.Vec3f(0., sign*.002, .01))
        joint.CreateLocalRot0Attr(Gf.Quatf(Gf.Rotation(Gf.Vec3d.ZAxis(), 0. if i == 1 else 180.).GetQuat()))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
        joint.CreateLocalRot1Attr(Gf.Quatf(1., Gf.Vec3f(0.)))
        joint.CreateAxisAttr('Y')
        joint.CreateLowerLimitAttr(0.)
        joint.CreateUpperLimitAttr(.04)
        state = joint.GetPrim().CreateAttribute('state:linear:physics:position', Sdf.ValueTypeNames.Float)
        state.Set(0.)
        fingers.append((body, state, sign))
    source = stage.GetRootLayer().ExportToString()
    root, base = stage.GetPrimAtPath('/World/fr3'), stage.GetPrimAtPath('/World/fr3/link0')
    before = [np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prim)) for prim in (root, base)]
    mirror = MIRROR.RobotJointMirror(stage, node=Node())
    names = ['clare_'+name for name in MIRROR.ARM_JOINTS+MIRROR.FINGER_JOINTS]
    mirror.receive(message(Q+[0., 0.], names))
    mirror.update()
    cache = UsdGeom.XformCache()
    arm_before = [np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f'/World/fr3/link{i}')))
                  for i in range(1, 8)]
    hand_world = np.array(cache.GetLocalToWorldTransform(hand)).T
    # The fixed hand must follow the measured wrist, including its mounting rotation.
    mount = np.eye(4)
    angle = math.radians(-30.)
    mount[:3,:3] = [[math.cos(angle), -math.sin(angle), 0.],
                     [math.sin(angle), math.cos(angle), 0.], [0., 0., 1.]]
    mount[:3,3] = [.02, .01, .04]
    np.testing.assert_allclose(hand_world, arm_before[-1].T @ mount, atol=3e-8)
    for stamp, opening in ((100.01, [.0399, .0387]), (100.02, [0., 0.]), (100.03, [.0399, .0387])):
        # Reverse the complete wire arrays so finger handling cannot depend on their order.
        mirror.receive(message((Q+opening)[::-1], names[::-1], stamp=stamp))
        mirror.update()
        cache = UsdGeom.XformCache()
        for (body, state, sign), value in zip(fingers, opening):
            expected = np.eye(4)
            expected[:3,:3] = np.diag([sign, sign, 1.])
            expected[:3,3] = [0., sign*(.002+value), .01]
            actual = np.array(cache.GetLocalToWorldTransform(body)).T
            np.testing.assert_allclose(actual, hand_world @ expected, atol=3e-8)
            assert state.Get() == pytest.approx(value, abs=2e-9)
        for i, original in enumerate(arm_before, 1):
            np.testing.assert_array_equal(np.array(cache.GetLocalToWorldTransform(
                stage.GetPrimAtPath(f'/World/fr3/link{i}'))), original)
        for prim, original in zip((root, base), before):
            np.testing.assert_array_equal(np.array(cache.GetLocalToWorldTransform(prim)), original)
        assert root.GetAttribute('xformOp:scale').Get() == Gf.Vec3f(1.)
        assert stage.GetRootLayer().ExportToString() == source
    mirror.close()


def test_official_fr3_asset_fk_matches_independent_urdf_and_fixed_hand_follows(usd):
    asset = Path('/tmp/assistware-fr3-asset-audit/fr3.usd')
    isaac = Path(os.environ.get('ISAAC_SIM_PATH', Path.home() / 'isaacsim')).expanduser()
    urdf = isaac / 'extsDeprecated/isaacsim.robot_motion.motion_generation/motion_policy_configs/FR3/fr3.urdf'
    if not asset.is_file() or not urdf.is_file():
        pytest.skip('Optional official asset audit needs the local FR3 asset and bundled URDF')
    from scipy.spatial.transform import Rotation

    stage = usd.Usd.Stage.CreateInMemory()
    robot = usd.UsdGeom.Xform.Define(stage, '/World/fr3')
    robot.GetPrim().GetReferences().AddReference(str(asset), '/fr3')
    robot.GetPrim().GetAttribute('xformOp:translate').Set(usd.Gf.Vec3d(.048438, .1, .2))
    robot.GetPrim().GetAttribute('xformOp:scale').Set(usd.Gf.Vec3d(1.))
    source = stage.GetRootLayer().ExportToString()
    chain = MIRROR.JointChain(stage)
    chain.apply(dict(zip(MIRROR.ARM_JOINTS, Q)))
    expected = np.eye(4)
    expected[:3,3] = [.048438, .1, .2]
    joints = {joint.attrib['name']: joint for joint in ET.parse(urdf).getroot().findall('joint')}
    for name, value in zip(MIRROR.ARM_JOINTS, Q):
        joint = joints[name]
        origin = joint.find('origin')
        frame, motion = np.eye(4), np.eye(4)
        frame[:3,3] = np.fromstring(origin.attrib['xyz'], sep=' ')
        frame[:3,:3] = Rotation.from_euler('xyz', np.fromstring(origin.attrib['rpy'], sep=' ')).as_matrix()
        axis = np.fromstring(joint.find('axis').attrib['xyz'], sep=' ')
        motion[:3,:3] = Rotation.from_rotvec(axis*value).as_matrix()
        expected = expected @ frame @ motion
        actual = np.array(usd.UsdGeom.XformCache().GetLocalToWorldTransform(
            stage.GetPrimAtPath('/World/fr3/'+joint.find('child').attrib['link']))).T
        np.testing.assert_allclose(actual, expected, atol=2e-6)
    cache = usd.UsdGeom.XformCache()
    for joint in chain.joints:
        if joint['name'] in ('fr3_joint8', 'fr3_hand_joint', 'fr3_hand_tcp_joint'):
            parent = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(joint['parent']))
            child = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(joint['child']))
            np.testing.assert_allclose(np.array(joint['frames'][1]*child),
                                       np.array(joint['frames'][0]*parent), atol=1e-10)
    # No finger measurements: keep the opening while following the transformed hand.
    initial = {name: chain.positions[name] for name in MIRROR.FINGER_JOINTS}
    chain.apply(dict(zip(MIRROR.ARM_JOINTS, np.array(Q)+.01)))
    assert {name: chain.positions[name] for name in MIRROR.FINGER_JOINTS} == initial
    assert stage.GetRootLayer().ExportToString() == source
