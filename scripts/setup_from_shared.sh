#!/usr/bin/env bash
# Installed as /srv/assistware/setup.sh alongside AssistWare.bundle and lfs/objects.
set -euo pipefail
shared=$(cd -- "${1:-$(dirname -- "$0")}" && pwd -P)
workspace=${ASSISTWARE_WORKSPACE:-"$HOME/AssistWare"}
bundle="$shared/AssistWare.bundle"
origin=https://github.com/assistive-autonomy/AssistWare.git
[[ -r "$bundle" && -d "$shared/lfs/objects" ]] || {
    echo "Shared checkout or LFS objects missing in $shared" >&2; exit 1;
}
if ! command -v git >/dev/null || ! git lfs version >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y git git-lfs
fi
if [[ ! -e "$workspace" && ! -L "$workspace" ]]; then
    mkdir -p -- "$(dirname -- "$workspace")"
    stage=$(mktemp -d -- "${workspace}.setup.XXXXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    GIT_LFS_SKIP_SMUDGE=1 git clone --branch main -- "$bundle" "$stage"
    git -C "$stage" lfs install --local
    mkdir -p "$stage/.git/lfs/objects"
    cp -R --reflink=auto -- "$shared/lfs/objects/." "$stage/.git/lfs/objects/"
    git -C "$stage" lfs checkout
    git -C "$stage" lfs fsck
    git -C "$stage" remote set-url origin "$origin"
    mv -T -- "$stage" "$workspace"
    trap - EXIT
else
    if [[ ! -d "$workspace/.git" || ! -f "$workspace/scripts/setup_user.sh" ]]; then
        echo "Existing $workspace cannot run setup. Update it or choose a new ASSISTWARE_WORKSPACE." >&2
        exit 1
    fi
    echo "Using existing checkout at $workspace."
fi
exec bash "$workspace/scripts/setup_user.sh" "$shared"
