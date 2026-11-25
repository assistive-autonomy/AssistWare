#!/usr/bin/env bash
# Run as the destination user, from their own checkout on the Ubuntu 24.04 PC.
set -eo pipefail
die() { printf 'setup_user: %s\n' "$*" >&2; exit 1; }
if [[ ${1:-} == --help ]]; then
    echo 'Usage: bash scripts/setup_user.sh [shared-directory]'
    exit 0
fi
(( $# <= 1 && EUID != 0 )) || die 'Run as the destination user with at most one shared-directory argument.'
workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$workspace"
shared=${1:-${ASSISTWARE_SHARED_ROOT:-/srv/assistware}}
if [[ $# == 0 && -z ${ASSISTWARE_SHARED_ROOT:-} && ! -d "$shared/installers" ]]; then
    shared=/var/tmp/assistware-shared
fi
[[ -d "$shared" ]] || die "Shared dependencies unavailable at $shared. Pass their directory as the first argument."
shared=$(realpath -- "$shared")
[[ -O . && -w . ]] || die 'Use your own writable AssistWare checkout.'
. /etc/os-release
[[ $ID == ubuntu && $VERSION_ID == 24.04 && $(uname -m) == x86_64 ]] || die 'This setup is for Ubuntu 24.04 x86_64.'

# Already provisioned PCs need neither sudo nor network access.
installed() { [[ $(dpkg-query -W -f='${db:Status-Status}' "$1" 2>/dev/null) == installed ]]; }
missing=()
for pkg in git-lfs unzip build-essential python3-colcon-common-extensions python3-rosdep python3.12-venv curl; do
    installed "$pkg" || missing+=("$pkg")
done
[[ -f /opt/ros/jazzy/setup.bash ]] || missing+=(ros-jazzy-desktop)
if (( ${#missing[@]} )); then
    sudo apt-get update
    sudo apt-get install -y "${missing[@]}"
fi
source /opt/ros/jazzy/setup.bash
# Read manifest keys from this checkout. Consult rosdep when a dependency is
# missing, without requiring a new user's network cache on a provisioned PC.
system_keys=$(/usr/bin/python3 - <<'PY'
from pathlib import Path
import xml.etree.ElementTree as ET
from ament_index_python.packages import get_packages_with_prefixes
packages = [ET.parse(p).getroot() for p in Path('src').glob('*/package.xml')]
local = {p.findtext('name') for p in packages}
deps = {d.text for p in packages for d in p if d.tag == 'depend' or d.tag.endswith('_depend')}
print('\n'.join(sorted(deps - local - get_packages_with_prefixes().keys())))
PY
)
for key in $system_keys; do
    if ! installed "$key"; then
        [[ -e /etc/ros/rosdep/sources.list.d/20-default.list ]] || sudo rosdep init
        rosdep update --rosdistro jazzy
        rosdep install --from-paths src --ignore-src --rosdistro jazzy -y
        break
    fi
done

git lfs install --local --skip-repo
git lfs checkout
if git lfs ls-files | grep -q ' - '; then git lfs pull; fi
[[ -z $(git lfs ls-files | awk '$2 == "-"') ]] || die 'The USD files are still Git LFS pointers.'

isaac=${ISAAC_SIM_PATH:-"$HOME/isaacsim"}
if [[ ! -x "$isaac/python.sh" ]]; then
    [[ ! -e "$isaac" && ! -L "$isaac" ]] || die "Existing incomplete installation at $isaac; set ISAAC_SIM_PATH to a complete installation."
    archive="$shared/installers/isaac-sim-standalone-6.2.0-linux-x86_64.zip"
    [[ -r "$archive" ]] || die "Missing $archive"
    mkdir -p -- "$(dirname -- "$isaac")"
    staging=$(mktemp -d -- "${isaac}.extract.XXXXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
    echo 'Extracting Isaac Sim 6.2 into your account; this may take several minutes.'
    unzip -q -- "$archive" -d "$staging"
    [[ -x "$staging/python.sh" ]] || die 'Unexpected Isaac archive layout.'
    mv -Tn -- "$staging" "$isaac"
    [[ ! -d "$staging" ]] || die "Installation appeared at $isaac while extracting."
    trap - EXIT
fi
[[ -d "$isaac/exts/isaacsim.ros2.core/jazzy" && -d "$isaac/exts/isaacsim.ros2.control/jazzy" ]] || die "Isaac Sim lacks the Jazzy extensions at $isaac."

runtime_root() {
    local name=$1 override=$2
    if [[ -n "$override" ]]; then printf '%s\n' "$override"
    elif [[ -x "$shared/$name/.venv/bin/python" ]]; then printf '%s\n' "$shared/$name"
    else printf '%s\n' "$HOME/$name"
    fi
}
sam=$(runtime_root sam2_home "${SAM2_ROOT:-}")
yolo=$(runtime_root yolo_home "${YOLO_ROOT:-}")
f2g=$(runtime_root f2g_pose_work "${F2G_ROOT:-}")
if [[ ! -x "$f2g/.venv/bin/python" || ! -s "$f2g/F2G-Pose/weights/f2g-pose.pt" || ! -s "$f2g/F2G-Pose/weights/radio-v2.5-l_half.pth.tar" ]]; then
    installer="$shared/installers/f2g_work_5080_isaac62/install_f2g_work.sh"
    [[ $f2g == "$HOME/f2g_pose_work" && -r "$installer" ]] || die "Incomplete F2G runtime: $f2g"
    bash "$installer"
fi
if [[ ! -x "$sam/.venv/bin/python" || ! -s "$sam/checkpoints/sam2.1_hiera_small.pt" ]]; then
    [[ "$sam" != "$shared" && "$sam" != "$shared/"* ]] || die "Incomplete shared SAM runtime: $sam"
    SAM2_ROOT="$sam" bash src/sam2_segmentation/scripts/install_sam2.sh
fi
if [[ ! -x "$yolo/.venv/bin/python" || ! -s "$yolo/checkpoints/yoloe-26m-seg.pt" ]]; then
    [[ "$yolo" != "$shared" && "$yolo" != "$shared/"* ]] || die "Incomplete shared YOLO runtime: $yolo"
    YOLO_ROOT="$yolo" bash src/yolo_segmentation/scripts/install_yolo.sh
fi

colcon build --base-paths src --symlink-install
config="$HOME/.config/AssistWare"
mkdir -p -- "$config" "$HOME/.config/ultralytics"
calibration="$config/realsense_extrinsics.json"
if [[ ! -e "$calibration" && ! -L "$calibration" ]]; then
    seed="$shared/calibration/realsense_extrinsics.json"
    [[ -r "$seed" ]] || die "Missing saved camera calibration: $seed"
    (umask 077; cp -nT -- "$seed" "$calibration")
fi
env_file="$config/env.sh"
marker='# Generated by AssistWare scripts/setup_user.sh. Source in each ROS/F2G terminal.'
if [[ -L "$env_file" ]] || [[ -e "$env_file" && $(head -n 1 -- "$env_file") != "$marker" ]]; then
    die "Existing $env_file was not generated by this installer. Move it aside before retrying."
fi
temporary=$(mktemp -- "$config/.env.XXXXXXXX")
trap 'rm -f -- "$temporary"' EXIT
{
    echo "$marker"
    printf 'export ISAAC_SIM_PATH=%q\nexport SAM2_ROOT=%q\nexport YOLO_ROOT=%q\nexport F2G_ROOT=%q\n' "$isaac" "$sam" "$yolo" "$f2g"
    printf 'export YOLO_CONFIG_DIR=%q\n' "$HOME/.config/ultralytics"
    echo 'source /opt/ros/jazzy/setup.bash'
    printf 'source %q\n' "$workspace/install/local_setup.bash"
} > "$temporary"
mv -T -- "$temporary" "$env_file"
trap - EXIT
printf 'Setup complete. In each terminal run: source %q\n' "$env_file"
