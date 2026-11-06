#!/usr/bin/env bash
set -euo pipefail
sam2_root="${SAM2_ROOT:-$HOME/sam2_home}"
sam2_revision=2b90b9f5ceec907a1c18123530e92e794ad901a4
mkdir -p "$sam2_root/checkpoints"
if [[ ! -x "$sam2_root/.venv/bin/python" ]]; then
    /usr/bin/python3.12 -m venv --system-site-packages "$sam2_root/.venv"
fi
sam2_python="$sam2_root/.venv/bin/python"
printf 'numpy==1.26.4\n' > "$sam2_root/constraints.txt"
"$sam2_python" -m pip install wheel -c "$sam2_root/constraints.txt"
"$sam2_python" -m pip install -c "$sam2_root/constraints.txt" numpy==1.26.4 \
    torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
if [[ ! -d "$sam2_root/sam2_repo/.git" ]]; then
    git clone --filter=blob:none https://github.com/facebookresearch/sam2.git "$sam2_root/sam2_repo"
fi
if ! git -C "$sam2_root/sam2_repo" cat-file -e "$sam2_revision^{commit}" 2>/dev/null; then
    git -C "$sam2_root/sam2_repo" fetch --depth 1 origin "$sam2_revision"
fi
git -C "$sam2_root/sam2_repo" checkout --detach "$sam2_revision"
if [[ -x /usr/local/cuda-12.8/bin/nvcc ]]; then
    export CUDA_HOME=/usr/local/cuda-12.8
    export PATH="$CUDA_HOME/bin:$PATH"
    export SAM2_BUILD_CUDA=1 SAM2_BUILD_ALLOW_ERRORS=0
else
    export SAM2_BUILD_CUDA=0
fi
"$sam2_python" -m pip install -c "$sam2_root/constraints.txt" --no-build-isolation \
    -e "$sam2_root/sam2_repo"
sam2_checkpoint="$sam2_root/checkpoints/sam2.1_hiera_small.pt"
if [[ ! -s "$sam2_checkpoint" ]]; then
    curl --fail --location --retry 3 \
        https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt \
        --output "$sam2_checkpoint.part"
    mv "$sam2_checkpoint.part" "$sam2_checkpoint"
fi
printf 'SAM 2.1 Small ready: %s\n' "$sam2_root"
