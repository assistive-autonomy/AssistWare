# Target following

Start this instead of the normal Isaac launch:

```bash
cd ~/AssistWare
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-up-to target_following
source install/setup.bash
ros2 launch target_following target_following.launch.py
```

Wait for `TARGET FOLLOWING READY`. The existing scene, FR3 controllers and both
ROS cameras start together. The arm first moves to its normal bent home pose
with open fingers, then switches to Cartesian impedance. No localisation or
F2G server is needed.

Select **World → target** in Isaac's Stage panel, press **W** (Move), and drag
its arrows. The orange sphere starts 2 cm beyond the finger TCP. The arm follows
while keeping its starting hand orientation and that offset. The sphere has no
physics/collision; it is a handle, not a physical attachment. Move within the
arm's reachable workspace. Slow and moderate drags track closely. Rapid drags
and reversals are softened: the arm accelerates and brakes gradually instead
of copying sudden target jumps. Its reference is limited to **0.35 m/s** and
**0.8 m/s²**, both in simulation time. It catches up smoothly when you stop.

For an even gentler response, add `max_speed:=0.25 max_acceleration:=0.5`.
The existing impedance controller uses 800 N/m translation stiffness and
velocity feed-forward from the acceleration-limited reference. The normal
FR3 launch keeps its original control settings.

Stop → Play resets the handle beside the fingers and reactivates Cartesian
control. Ctrl+C closes this launch. The handle is runtime-only; the saved USD
and the normal `fr3_isaac` launch remain unchanged.

Optional: `headless:=true`, `isaac_sim_path:=/path/to/isaacsim`, or `ros_domain_id:=N`.

For scripts, publish `geometry_msgs/PoseStamped` to
`/target_following/set_target` with `header.frame_id: world` and a position in
metres (orientation is ignored). `/target_following/target_pose` reports the
handle position; `/fr3/cartesian_impedance/current_pose` reports the actual TCP.

Optional checks, from the repo root in a sourced terminal:

```bash
python3 -B -m unittest discover -s src/target_following/test -v
python3 -B src/target_following/test/check_isaac.py
python3 -B src/target_following/test/check_response.py
```

The live checks move the target: the first checks XYZ moves and both cameras;
the second checks slow/moderate tracking, speed saturation and rapid up/down
reversals using the default limits. Keep this
package's Isaac launch running; Stop → Play first, then wait for READY. Add
`--report path/to/report.json` to either live check to save its results.
