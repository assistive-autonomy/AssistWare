#!/usr/bin/env python3
"""Static hardware reference scene; all edits stay in the USD session layer."""
import argparse
import json
import signal
import traceback


# Measured visual meshes: cup body diameter/height 0.080/0.094 m;
# infuser bottom diameter/height 0.044/0.166 m. The island already matches.
SCALES = {
    "tea_cup": (0.102080993, 0.100012973, 0.110651001),
    "tea_infuser": (0.136300996, 0.136140123, 0.169486135),
}


def align_robot_x(stage):
    """Translate the robot so its fixed base ends 32 cm from the island origin."""
    from pxr import Gf, Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    island = cache.ComputeWorldBound(stage.GetPrimAtPath("/World/kitchen_island")).ComputeAlignedBox()
    base = cache.ComputeWorldBound(stage.GetPrimAtPath("/World/fr3/fr3_link0/visuals")).ComputeAlignedBox()
    if island.IsEmpty() or base.IsEmpty():
        raise RuntimeError("Cannot register the robot without island and fixed-base visual bounds")
    target_x = island.GetMin()[0] + 0.320
    delta_x = target_x - base.GetMax()[0]
    translation = stage.GetPrimAtPath("/World/fr3").GetAttribute("xformOp:translate")
    original = translation.Get()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        translation.Set(Gf.Vec3d(original[0] + delta_x, original[1], original[2]))
    print(f"FR3 X REGISTERED: base edge at island X=0.320 m; robot moved {delta_x:+.6f} m.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--headless", choices=("true", "false"), default="false")
    parser.add_argument("--tracking", choices=("true", "false"), default="false")
    parser.add_argument("--robot-state", choices=("true", "false"), default="false")
    parser.add_argument("--joint-prefix", default="clare_")
    parser.add_argument("--f2g", choices=("true", "false"), default="false")
    parser.add_argument("--objects", default='["tea_cup", "tea_infuser"]')
    parser.add_argument("--object-colors", default="null")
    args = parser.parse_args()
    objects, colors = tuple(json.loads(args.objects)), json.loads(args.object_colors)

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": args.headless == "true",
                         "extra_args": ["--/app/player/playSimulations=false"]})
    running = True

    def stop(*_):
        nonlocal running
        running = False

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, stop)
    exit_code = 0
    tracking = None
    f2g_visuals = None
    robot_joints = None
    try:
        import carb
        import omni.kit.app
        import omni.timeline
        import omni.usd
        from omni.kit.widget.toolbar import get_instance
        from pxr import Gf, Usd

        carb.settings.get_settings().set_bool("/app/player/playSimulations", False)
        timeline = omni.timeline.get_timeline_interface()
        timeline.stop()
        timeline.set_auto_update(False)
        context = omni.usd.get_context()
        if not context.open_stage(args.scene):
            raise RuntimeError(f"Could not open scene: {args.scene}")
        stage = context.get_stage()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for name, scale in SCALES.items():
                stage.GetPrimAtPath("/World/" + name).GetAttribute("xformOp:scale").Set(Gf.Vec3f(*scale))
        ready = False
        while running and app.is_running():
            # Reapply after toolbar rebuilds (for example, when docking panels).
            toolbar = get_instance()
            play = toolbar.get_widget("play") if toolbar else None
            if play:
                play.enabled = False
            timeline.stop()
            if not ready and not context.get_stage_loading_status()[2]:
                align_robot_x(stage)
                if args.tracking == "true" or args.robot_state == "true":
                    manager = omni.kit.app.get_app().get_extension_manager()
                    if not manager.set_extension_enabled_immediate("isaacsim.ros2.core", True):
                        raise RuntimeError("Could not enable Isaac's bundled ROS runtime")
                if args.tracking == "true":
                    from scene_tracking import SceneTracking
                    tracking = SceneTracking(stage, objects=objects, colors=colors)
                    if args.f2g == "true":
                        from f2g_visuals import F2GVisuals
                        f2g_visuals = F2GVisuals(stage, node=tracking.node, objects=objects, colors=colors)
                if args.robot_state == "true":
                    from robot_joint_mirror import RobotJointMirror
                    robot_joints = RobotJointMirror(stage, node=tracking.node if tracking else None,
                                                   joint_prefix=args.joint_prefix)
                print("HARDWARE SCENE READY: living lab; physics and Play disabled.", flush=True)
                ready = True
            if tracking is not None:
                tracking.update()
            if robot_joints is not None:
                robot_joints.update()
            if f2g_visuals is not None:
                if tracking.calibration_status in (None, "ready"):
                    f2g_visuals.update()
                else:
                    f2g_visuals.hide()
            app.update()
    except BaseException:
        exit_code = 1
        traceback.print_exc()
        raise
    finally:
        if f2g_visuals is not None:
            f2g_visuals.close()
        if robot_joints is not None:
            robot_joints.close()
        if tracking is not None:
            tracking.close()
        app.close(exit_code=exit_code)


if __name__ == "__main__":
    main()
