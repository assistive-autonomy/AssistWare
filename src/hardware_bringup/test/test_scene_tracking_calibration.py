"""Camera-reference changes invalidate render-thread history without needing USD."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from rclpy.time import Time


SCRIPTS = Path(__file__).parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location('scene_calibration_test', SCRIPTS / 'scene_tracking.py')
SCENE = importlib.util.module_from_spec(SPEC)
with patch.dict(sys.modules, {'pxr': SimpleNamespace(Gf=None, Usd=None, UsdGeom=None)}):
    SPEC.loader.exec_module(SCENE)


def test_recalibration_removes_previous_world_fits_and_delayed_messages():
    now = [10.]
    scene = SimpleNamespace(calibration_status='ready', calibration_valid_after_ns=0,
        poses={'tea_cup': object()}, clouds={'tea_cup': object()}, previous={'tea_cup': object()},
        last_camera=9., node=SimpleNamespace(get_clock=lambda: SimpleNamespace(
            now=lambda: Time(seconds=now[0]))))
    SCENE.SceneTracking.calibration(scene, SimpleNamespace(data='calibrating'))
    assert not scene.poses and not scene.clouds and not scene.previous
    assert scene.last_camera == 0.
    message = SimpleNamespace(header=SimpleNamespace(stamp=Time(seconds=10.1).to_msg()))
    SCENE.SceneTracking.receive(scene, message, 'tea_cup', scene.poses)
    assert not scene.poses
    now[0] = 10.5
    SCENE.SceneTracking.calibration(scene, SimpleNamespace(data='ready'))
    SCENE.SceneTracking.receive(scene, message, 'tea_cup', scene.poses)
    assert not scene.poses  # Queued messages acquired during calibration stay invalid.
    message.header.stamp = Time(seconds=10.6).to_msg()
    SCENE.SceneTracking.receive(scene, message, 'tea_cup', scene.poses)
    assert scene.poses == {'tea_cup': message}


def test_scene_update_while_calibrating_never_enters_usd_and_clears_all_inputs():
    scene = SimpleNamespace(executor=SimpleNamespace(spin_once=lambda **_: None),
        calibration_status='calibrating', poses={'cup': object()}, clouds={'cup': object()},
        previous={'cup': object()})
    SCENE.SceneTracking.update(scene)
    assert not scene.poses and not scene.clouds and not scene.previous


def configured_scene(monkeypatch, names):
    from contextlib import nullcontext
    from unittest.mock import MagicMock
    import numpy as np

    node = MagicMock()
    node.get_clock.return_value.now.side_effect = lambda: Time.from_msg(Time(seconds=100.).to_msg())
    context = SimpleNamespace(ok=lambda: False)
    monkeypatch.setattr(SCENE, 'Context', lambda: context)
    monkeypatch.setattr(SCENE.rclpy, 'init', lambda **_: None)
    monkeypatch.setattr(SCENE.rclpy, 'create_node', lambda *_, **__: node)
    monkeypatch.setattr(SCENE, 'SingleThreadedExecutor', lambda **_: MagicMock())
    monkeypatch.setattr(SCENE, 'Buffer', lambda **_: object())
    monkeypatch.setattr(SCENE, 'TransformListener', lambda *_: object())
    monkeypatch.setattr(SCENE, 'Gf', SimpleNamespace(Vec3d=lambda *values: tuple(values)))
    monkeypatch.setattr(SCENE, 'Usd', SimpleNamespace(
        EditContext=lambda *_: nullcontext(), TimeCode=SimpleNamespace(Default=lambda: None)))
    shapes = {}
    def sphere(stage, path):
        shapes[path.rsplit('/', 1)[-1]] = result = MagicMock()
        return result
    bbox = SimpleNamespace(GetMin=lambda: np.array([-1., -1., 0.]),
                           GetMax=lambda: np.array([1., 1., .1]))
    monkeypatch.setattr(SCENE, 'UsdGeom', SimpleNamespace(
        Sphere=SimpleNamespace(Define=sphere),
        Tokens=SimpleNamespace(default_='default', invisible='invisible', inherited='inherited'),
        BBoxCache=lambda *_: SimpleNamespace(ComputeWorldBound=lambda *_:
            SimpleNamespace(ComputeAlignedBox=lambda: bbox))))
    fit_calls = []
    monkeypatch.setattr(SCENE, 'body_surface', lambda stage, name: fit_calls.append(name) or object())
    scene = SCENE.SceneTracking(MagicMock(), objects=names)
    return scene, shapes, fit_calls, node


def test_one_registered_object_only_builds_its_existing_body_fit(monkeypatch):
    scene, markers, fit_calls, node = configured_scene(monkeypatch, ('tea_infuser',))
    assert fit_calls == ['tea_infuser'] and not markers
    topics = [call.args[1] for call in node.create_subscription.call_args_list]
    assert '/object_tracker/tea_infuser/pose' in topics
    assert not any('/tea_cup/' in topic for topic in topics)
    assert set(scene.publishers) == {'tea_infuser'}


def test_ten_new_objects_use_independent_surface_markers_and_expire(monkeypatch):
    from geometry_msgs.msg import PoseStamped
    import numpy as np

    now = [5.]
    monkeypatch.setattr(SCENE.time, 'monotonic', lambda: now[0])
    names = tuple(f'object_{index}' for index in range(10))
    scene, markers, fit_calls, node = configured_scene(monkeypatch, names)
    assert not fit_calls and set(markers) == set(names)
    for index, name in enumerate(names):
        pose = PoseStamped()
        pose.header.frame_id, pose.header.stamp.sec = 'world', 100
        pose.pose.position.x, pose.pose.position.z = float(index), .2
        scene.poses[name] = pose
        scene.clouds[name] = SimpleNamespace(header=pose.header, width=40)
    scene.update()
    for index, name in enumerate(names):
        np.testing.assert_allclose(scene.marker_positions[name].Set.call_args.args[0], [index, 0., .2])
        assert markers[name].GetVisibilityAttr().Set.call_args.args[0] == 'inherited'
    assert set(scene.marker_stamps) == set(names)
    now[0] += .601
    scene.update()
    assert all(marker.GetVisibilityAttr().Set.call_args.args[0] == 'invisible' for marker in markers.values())
    scene.calibration_status = 'calibrating'
    scene.update()
    assert not scene.marker_stamps


def test_real_usd_unknown_object_marker_is_session_only_and_hides_when_stale(monkeypatch):
    import numpy as np
    import pytest
    from unittest.mock import MagicMock
    pytest.importorskip('pxr')
    from pxr import Gf, Usd, UsdGeom
    from geometry_msgs.msg import PoseStamped

    monkeypatch.setattr(SCENE, 'Gf', Gf)
    monkeypatch.setattr(SCENE, 'Usd', Usd)
    monkeypatch.setattr(SCENE, 'UsdGeom', UsdGeom)
    node = MagicMock()
    node.get_clock.return_value.now.side_effect = lambda: Time.from_msg(Time(seconds=100.).to_msg())
    monkeypatch.setattr(SCENE, 'Context', lambda: object())
    monkeypatch.setattr(SCENE.rclpy, 'init', lambda **_: None)
    monkeypatch.setattr(SCENE.rclpy, 'create_node', lambda *_, **__: node)
    monkeypatch.setattr(SCENE, 'SingleThreadedExecutor', lambda **_: MagicMock())
    monkeypatch.setattr(SCENE, 'Buffer', lambda **_: object())
    monkeypatch.setattr(SCENE, 'TransformListener', lambda *_: object())
    now = [5.]
    monkeypatch.setattr(SCENE.time, 'monotonic', lambda: now[0])
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Cube.Define(stage, '/World/kitchen_island')
    original = stage.GetRootLayer().ExportToString()
    scene = SCENE.SceneTracking(stage, objects=('apple',), colors=[(30, 200, 40)])
    assert not scene.models and set(scene.markers) == {'apple'}
    pose = PoseStamped()
    pose.header.frame_id, pose.header.stamp.sec = 'world', 100
    pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = .4, -.2, .1
    scene.poses['apple'] = pose
    scene.clouds['apple'] = SimpleNamespace(header=pose.header, width=40)
    scene.update()
    marker = scene.markers['apple']
    matrix = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(marker.GetPrim()))
    np.testing.assert_allclose(matrix[3, :3], [.4, -.2, .1])
    assert marker.ComputeVisibility() != UsdGeom.Tokens.invisible
    now[0] += .601
    scene.update()
    assert marker.ComputeVisibility() == UsdGeom.Tokens.invisible
    assert stage.GetRootLayer().ExportToString() == original
