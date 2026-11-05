#!/usr/bin/env bash
set -euo pipefail
f2g_integration_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$f2g_integration_dir/activate_f2g.sh"
exec python -u "$f2g_integration_dir/f2g_pose_server.py" --repo "$F2G_ROOT/F2G-Pose" --warmup "$@"
