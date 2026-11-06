#!/usr/bin/env bash
set -euo pipefail
yolo_root="${YOLO_ROOT:-$HOME/yolo_home}"
mkdir -p "$yolo_root/checkpoints" "$yolo_root/.config"
if [[ ! -x "$yolo_root/.venv/bin/python" ]]; then
    /usr/bin/python3.12 -m venv --system-site-packages "$yolo_root/.venv"
fi
yolo_python="$yolo_root/.venv/bin/python"
cat > "$yolo_root/constraints.txt" <<'PINS'
numpy==1.26.4
opencv-python==4.11.0.86
torch==2.8.0+cu128
torchvision==0.23.0+cu128
PINS
"$yolo_python" -m pip install -c "$yolo_root/constraints.txt" \
    torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
"$yolo_python" -m pip install -c "$yolo_root/constraints.txt" ultralytics==8.4.203
yolo_checkpoint="$yolo_root/checkpoints/yoloe-26m-seg.pt"
if [[ ! -s "$yolo_checkpoint" ]]; then
    curl --fail --location --retry 3 \
        https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26m-seg.pt \
        --output "$yolo_checkpoint.part"
    mv "$yolo_checkpoint.part" "$yolo_checkpoint"
fi
YOLO_CONFIG_DIR="$yolo_root/.config" "$yolo_python" - <<'PY'
from ultralytics import settings
settings.update({'sync': False})
PY
printf 'YOLOE Medium ready: %s\n' "$yolo_root"
