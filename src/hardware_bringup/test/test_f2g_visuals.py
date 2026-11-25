"""F2G boxes preserve canonical pose and full extent while rejecting stale data."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]/'scripts'))


SPEC = importlib.util.spec_from_file_location(
    'f2g_visuals', Path(__file__).parents[1]/'scripts/f2g_visuals.py')
VISUALS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VISUALS)


def payload():
    matrix = [[0., -1., 0., .4], [1., 0., 0., -.2], [0., 0., 1., .1], [0., 0., 0., 1.]]
    return dict(frame_id='world', stamp=dict(sec=100, nanosec=100000000),
                objects=dict(tea_cup=dict(T_world_obj=matrix, size_m=[.08, .09, .1])), inference_ms=50.)


def test_canonical_box_uses_full_dimensions_and_pose_without_pivot_offset():
    result = payload()
    stamp, objects = VISUALS.decode_prediction(json.dumps(result), 100.2)
    matrix, points = objects['tea_cup']
    assert stamp == 100.1 and points.shape == (24, 3)
    np.testing.assert_allclose(np.ptp(points, axis=0), [.08, .09, .1])
    np.testing.assert_allclose(points.mean(axis=0), [0., 0., 0.], atol=1e-12)
    world = points @ matrix[:3, :3].T+matrix[:3, 3]
    np.testing.assert_allclose(world.mean(axis=0), [.4, -.2, .1])
    np.testing.assert_allclose(np.ptp(world, axis=0), [.09, .08, .1])
    for start, end in points.reshape(-1, 2, 3):
        assert np.count_nonzero(start != end) == 1


@pytest.mark.parametrize('change', [
    lambda p: p.update(frame_id='camera_color_optical_frame'),
    lambda p: p['stamp'].update(sec=97),
    lambda p: p['stamp'].update(sec=101),
    lambda p: p['stamp'].update(nanosec=10**9),
    lambda p: p['objects']['tea_cup']['size_m'].__setitem__(0, -1.),
    lambda p: p['objects']['tea_cup']['size_m'].__setitem__(0, float('nan')),
    lambda p: p['objects']['tea_cup']['T_world_obj'][0].__setitem__(0, 2.),
    lambda p: p['objects']['tea_cup']['T_world_obj'][0].__setitem__(3, float('nan')),
    lambda p: p['objects']['tea_cup']['T_world_obj'][3].__setitem__(0, 1.),
    lambda p: p['objects'].update(unknown=p['objects']['tea_cup']),
])
def test_invalid_world_predictions_are_rejected(change):
    result = payload()
    change(result)
    with pytest.raises(ValueError):
        VISUALS.decode_prediction(json.dumps(result), 100.2)


def test_empty_complete_result_is_valid_and_clears_missing_objects():
    result = payload()
    result['objects'] = {}
    _, objects = VISUALS.decode_prediction(json.dumps(result), 100.2)
    assert objects == {}


def test_real_usd_rotation_visibility_expiry_and_session_only_edits(monkeypatch):
    pytest.importorskip('pxr')
    from pxr import Gf, Usd, UsdGeom

    class Node:
        now = 100.2
        def get_clock(self):
            return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=round(self.now*1e9)))
        def create_subscription(self, *_):
            return object()
        def destroy_subscription(self, _):
            pass

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, '/World')
    model = UsdGeom.Xform.Define(stage, '/World/tea_cup')
    model.AddScaleOp().Set(Gf.Vec3f(1.))
    original = stage.GetRootLayer().ExportToString()
    node = Node()
    boxes = VISUALS.F2GVisuals(stage, node)
    message = payload()
    boxes.receive(SimpleNamespace(data=json.dumps(message)))
    boxes.update()
    curve = boxes.curves['tea_cup']
    assert curve.GetWidthsInterpolation() == UsdGeom.Tokens.constant
    assert curve.GetVisibilityAttr().Get() == UsdGeom.Tokens.inherited
    assert boxes.curves['tea_infuser'].GetVisibilityAttr().Get() == UsdGeom.Tokens.invisible
    points = np.array(curve.GetPointsAttr().Get())
    matrix = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(curve.GetPrim()))
    np.testing.assert_allclose(matrix, np.array(message['objects']['tea_cup']['T_world_obj']).T)
    np.testing.assert_allclose((points @ matrix[:3, :3]+matrix[3, :3]).mean(axis=0), [.4, -.2, .1])
    # A delayed older result cannot move the currently displayed box backwards.
    old = payload(); old['stamp']['nanosec'] = 0
    boxes.receive(SimpleNamespace(data=json.dumps(old)))
    assert boxes.pending is None
    node.now = 102.2
    boxes.update()
    assert curve.GetVisibilityAttr().Get() == UsdGeom.Tokens.invisible
    node.now = 100.2
    boxes.receive(SimpleNamespace(data=json.dumps(message)))
    boxes.hide()
    boxes.update()
    assert boxes.pending is None and curve.GetVisibilityAttr().Get() == UsdGeom.Tokens.invisible
    assert stage.GetRootLayer().ExportToString() == original
    assert model.GetPrim().GetAttribute('xformOp:scale').Get() == Gf.Vec3f(1.)
    boxes.close()


def test_real_usd_takeover_and_raw_fallback_without_waiting_for_a_new_f2g_capture(monkeypatch):
    pytest.importorskip('pxr')
    from geometry_msgs.msg import PoseStamped
    from pxr import Usd, UsdGeom
    import stable_pose_override

    mono = [5.]
    monkeypatch.setattr(stable_pose_override.time, 'monotonic', lambda: mono[0])
    class Node:
        def get_clock(self):
            return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100200000000))
        def create_subscription(self, *_):
            return object()
        def destroy_subscription(self, _):
            pass
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, '/World')
    boxes = VISUALS.F2GVisuals(stage, Node())
    message = payload()
    boxes.receive(SimpleNamespace(data=json.dumps(message)))
    boxes.update()
    raw = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(boxes.curves['tea_cup'].GetPrim()))
    stable = PoseStamped()
    stable.header.frame_id = 'world'
    stable.header.stamp.sec, stable.header.stamp.nanosec = 100, 100000000
    stable.pose.position.x, stable.pose.position.y, stable.pose.position.z = .7, -.3, .05
    stable.pose.orientation.w = 1.
    boxes.overrides.receive(stable, 'tea_cup')
    boxes.update()
    matrix = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(boxes.curves['tea_cup'].GetPrim()))
    np.testing.assert_allclose(matrix[3, :3], [.7, -.3, .05])
    mono[0] += .601
    boxes.update()  # No new raw capture is needed to restore the original box.
    matrix = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(boxes.curves['tea_cup'].GetPrim()))
    np.testing.assert_array_equal(matrix, raw)
    assert boxes.curves['tea_cup'].ComputeVisibility() != UsdGeom.Tokens.invisible
    boxes.close()


def test_real_usd_missing_raw_object_coasts_only_while_stable_pose_and_geometry_are_fresh(monkeypatch):
    pytest.importorskip('pxr')
    from geometry_msgs.msg import PoseStamped
    from pxr import Usd, UsdGeom
    import stable_pose_override

    mono = [5.]
    monkeypatch.setattr(stable_pose_override.time, 'monotonic', lambda: mono[0])
    class Node:
        now = 100.2
        def get_clock(self):
            return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=round(self.now*1e9)))
        def create_subscription(self, *_):
            return object()
        def destroy_subscription(self, _):
            pass
    node = Node()
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, '/World')
    boxes = VISUALS.F2GVisuals(stage, node)
    boxes.receive(SimpleNamespace(data=json.dumps(payload())))
    boxes.update()
    stable = PoseStamped()
    stable.header.frame_id = 'world'
    stable.header.stamp.sec, stable.header.stamp.nanosec = 100, 100000000
    stable.pose.position.x, stable.pose.orientation.w = .7, 1.
    boxes.overrides.receive(stable, 'tea_cup')
    missing = payload(); missing['objects'] = {}; missing['stamp']['nanosec'] = 150000000
    boxes.receive(SimpleNamespace(data=json.dumps(missing)))
    boxes.update()
    curve = boxes.curves['tea_cup']
    assert curve.ComputeVisibility() != UsdGeom.Tokens.invisible
    assert np.array(UsdGeom.XformCache().GetLocalToWorldTransform(curve.GetPrim()))[3, 0] == .7
    stable.pose.position.x = float('nan')
    boxes.overrides.receive(stable, 'tea_cup')
    boxes.update()
    assert curve.ComputeVisibility() == UsdGeom.Tokens.invisible
    stable.pose.position.x = .7
    boxes.overrides.receive(stable, 'tea_cup')
    boxes.update()
    assert curve.ComputeVisibility() != UsdGeom.Tokens.invisible
    mono[0] += .601
    boxes.update()
    assert curve.ComputeVisibility() == UsdGeom.Tokens.invisible
    node.now = 102.2
    stable.header.stamp.sec, stable.header.stamp.nanosec = 102, 200000000
    boxes.overrides.receive(stable, 'tea_cup')
    boxes.update()
    assert curve.ComputeVisibility() == UsdGeom.Tokens.invisible
    boxes.close()


@pytest.mark.parametrize('count', [1, 3, 10])
def test_world_predictions_accept_exactly_the_configured_names(count):
    names = tuple(f'object_{index}' for index in range(count))
    result = payload()
    template = result['objects']['tea_cup']
    result['objects'] = {name: template for name in names}
    stamp, decoded = VISUALS.decode_prediction(json.dumps(result), 100.2, objects=names)
    assert stamp == 100.1 and list(decoded) == list(names)
    result['objects']['tea_cup'] = template
    with pytest.raises(ValueError, match='Unexpected F2G objects'):
        VISUALS.decode_prediction(json.dumps(result), 100.2, objects=names)


def test_real_usd_ten_configured_boxes_and_expiry():
    pytest.importorskip('pxr')
    from pxr import Usd, UsdGeom

    class Node:
        now = 100.2
        def get_clock(self):
            return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=round(self.now*1e9)))
        def create_subscription(self, *_): return object()
        def destroy_subscription(self, _): pass

    names = tuple(f'object_{index}' for index in range(10))
    stage, node = Usd.Stage.CreateInMemory(), Node()
    original = stage.GetRootLayer().ExportToString()
    boxes = VISUALS.F2GVisuals(stage, node, objects=names, colors=[(30, 120, 230)]*10)
    message = payload()
    template = message['objects']['tea_cup']
    message['objects'] = {name: template for name in names}
    boxes.receive(SimpleNamespace(data=json.dumps(message)))
    boxes.update()
    assert set(boxes.curves) == set(names)
    assert all(curve.ComputeVisibility() != UsdGeom.Tokens.invisible for curve in boxes.curves.values())
    node.now = 102.2
    boxes.update()
    assert all(curve.ComputeVisibility() == UsdGeom.Tokens.invisible for curve in boxes.curves.values())
    assert stage.GetRootLayer().ExportToString() == original
    boxes.close()
