"""Exercise remote-shell quoting and duplicate guards with fake SSH/Docker only."""
import json
import os
from pathlib import Path
import shlex
import subprocess

import pytest


SCRIPT = Path(__file__).parents[1]/'scripts/start_robot.sh'


@pytest.mark.parametrize('processes,top_status,launches', [
    ('PID COMMAND\n  10224 /opt/ros/humble/lib/controller_manager/ros2_control_node --ros-args\n', 0, False),
    ('', 125, False),
    ('PID COMMAND\n', 0, True),
    ('PID COMMAND\n42 grep /opt/ros/humble/lib/controller_manager/ros2_control_node\n', 0, True),
])
def test_startup_checks_processes_before_launch_and_fails_closed(tmp_path, processes, top_status, launches):
    mock = tmp_path/'bin'
    mock.mkdir()
    (mock/'ssh').write_text("""#!/usr/bin/python3
import subprocess, sys
assert sys.argv[-2] == 'robot@192.168.106.24'
assert 'BatchMode=yes' in sys.argv and 'StrictHostKeyChecking=yes' in sys.argv
raise SystemExit(subprocess.run(['bash', '-c', sys.argv[-1]]).returncode)
""")
    (mock/'docker').write_text("""#!/usr/bin/python3
import json, os, pathlib, sys
if sys.argv[1] == 'top':
    assert sys.argv[2:] == ['cooked_deploy', '-eo', 'pid,args']
    print(os.environ['MOCK_PROCESS_TABLE'], end='')
    raise SystemExit(int(os.environ['MOCK_TOP_STATUS']))
assert sys.argv[1:6] == ['exec', '-it', 'cooked_deploy', 'bash', '-lc']
pathlib.Path(os.environ['MOCK_LAUNCH']).write_text(json.dumps(sys.argv[1:]))
""")
    for program in mock.iterdir():
        program.chmod(0o755)
    launched = tmp_path/'launch.json'
    environment = dict(os.environ, PATH=str(mock)+os.pathsep+os.environ['PATH'],
                       MOCK_PROCESS_TABLE=processes, MOCK_TOP_STATUS=str(top_status),
                       MOCK_LAUNCH=str(launched))
    result = subprocess.run(['bash', str(SCRIPT)], env=environment, capture_output=True, text=True, timeout=5)
    assert launched.exists() is launches
    assert (result.returncode == 0) is launches
    if launches:
        command = json.loads(launched.read_text())[-1]
        tokens = shlex.split(command)
        assert tokens[:7] == ['source', '/opt/ros/humble/setup.bash', '&&', 'exec',
                              'env', 'RMW_IMPLEMENTATION=rmw_fastrtps_cpp', 'ros2']
        assert tokens[7] == 'launch'
        assert tokens[tokens.index('--launch-prefix-filter')+1] == '^crisp_py_franka_hand_adapter[.]py$'
        assert tokens[-2:] == ['franka_bringup.launch.py', 'robot_name:=clare']
    elif top_status == 0:
        assert 'already running' in result.stdout
