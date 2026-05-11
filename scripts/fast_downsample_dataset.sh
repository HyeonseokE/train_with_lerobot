#!/usr/bin/env bash
# 고속 dataset fps downsample (ffmpeg 직접 호출)
#
# Usage:
#   ./fast_downsample_dataset.sh
#   SRC_FPS=30 TGT_FPS=10 ./fast_downsample_dataset.sh
#   PUSH_TO_HUB=true TGT_REPO_ID=skkuprism/xyz_10fps ./fast_downsample_dataset.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

CONDA_ENV="${CONDA_ENV:-hscho}"
# shellcheck disable=SC1091
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export PYTHONNOUSERSITE=1

SRC_REPO_ID="${SRC_REPO_ID:-skkuprism/test_pick_red_place_blue_50epi}"
TGT_REPO_ID="${TGT_REPO_ID:-skkuprism/test_pick_red_place_blue_50epi_10fps_fast}"
SRC_FPS="${SRC_FPS:-30}"
TGT_FPS="${TGT_FPS:-10}"
PUSH_TO_HUB="${PUSH_TO_HUB:-false}"
TGT_ROOT="${TGT_ROOT:-}"
VCODEC="${VCODEC:-libsvtav1}"

cat <<EOF
========= Fast Dataset Downsample =========
 src   : $SRC_REPO_ID ($SRC_FPS fps)
 tgt   : $TGT_REPO_ID ($TGT_FPS fps)  stride=$((SRC_FPS / TGT_FPS))
 root  : ${TGT_ROOT:-<auto>}
 push  : $PUSH_TO_HUB
 codec : $VCODEC
============================================
EOF

ARGS=(
    --src_repo_id="$SRC_REPO_ID"
    --tgt_repo_id="$TGT_REPO_ID"
    --src_fps="$SRC_FPS"
    --tgt_fps="$TGT_FPS"
    --push_to_hub="$PUSH_TO_HUB"
    --vcodec="$VCODEC"
)
[ -n "$TGT_ROOT" ] && ARGS+=(--tgt_root="$TGT_ROOT")

python scripts/fast_downsample_dataset.py "${ARGS[@]}"
