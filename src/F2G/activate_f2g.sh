# Source this file; dependencies and weights stay outside the workspace.
# F2G_ROOT can select another installation. Prefer this PC's work environment.
if [[ -z "${F2G_ROOT:-}" ]]; then
    if [[ -f "$HOME/f2g_pose_work/activate_f2g.sh" ]]; then
        export F2G_ROOT="$HOME/f2g_pose_work"
    else
        export F2G_ROOT="$HOME/f2g_pose_home"
    fi
fi
if [[ ! -f "$F2G_ROOT/activate_f2g.sh" ]]; then
    printf 'F2G activation not found: %s/activate_f2g.sh\nSet F2G_ROOT to the installed F2G directory.\n' "$F2G_ROOT" >&2
    return 1
fi
source "$F2G_ROOT/activate_f2g.sh"
