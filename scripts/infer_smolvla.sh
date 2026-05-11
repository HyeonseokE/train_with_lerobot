#!/usr/bin/env bash
# SmolVLA 실제 로봇 inference (lerobot-record --policy.path)
#
#   ./infer_smolvla.sh                                      # 기본값으로 실행
#   CHECKPOINT=outputs/train/.../checkpoints/020000/pretrained_model ./infer_smolvla.sh
#   NUM_EPISODES=5 EPISODE_TIME=30 ./infer_smolvla.sh
#   ROBOT_PORT=/dev/ttyACM1 ./infer_smolvla.sh
#
# 학습 시 rename_map 으로 카메라 이름을 변환했으므로,
# 로봇의 실제 카메라 이름 (left_wrist, top) 을 그대로 사용한다.
# lerobot-record 가 내부적으로 policy 의 preprocessor 를 통해 rename 처리.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

# -------- conda env --------
CONDA_ENV="${CONDA_ENV:-hscho}"
# shellcheck disable=SC1091
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export PYTHONNOUSERSITE=1

# -------- 체크포인트 --------
# 가장 최근 학습 run 의 last checkpoint 를 자동 탐색.
# CHECKPOINT 환경변수로 직접 지정 가능.
if [ -z "${CHECKPOINT:-}" ]; then
    LATEST_RUN="$(ls -dt outputs/train/smolvla_* 2>/dev/null | head -1)"
    if [ -z "$LATEST_RUN" ]; then
        echo "ERROR: outputs/train/smolvla_* 에 학습 결과가 없습니다." >&2
        exit 1
    fi
    CHECKPOINT="$LATEST_RUN/checkpoints/last/pretrained_model"
fi
if [ ! -f "$CHECKPOINT/config.json" ]; then
    echo "ERROR: $CHECKPOINT/config.json 이 없습니다. 올바른 pretrained_model 경로를 지정하세요." >&2
    exit 1
fi

# -------- 로봇 설정 --------
ROBOT_TYPE="${ROBOT_TYPE:-so101_follower}"
ROBOT_PORT="${ROBOT_PORT:-/dev/ttyACM0}"
ROBOT_ID="${ROBOT_ID:-follower}"

# -------- 카메라 설정 --------
# 학습 데이터셋과 동일한 카메라 이름 (left_wrist, top) 사용.
# 해상도/fps 는 로봇 환경에 맞게 조정.
CAM_TOP_INDEX="${CAM_TOP_INDEX:-0}"
CAM_TOP_WIDTH="${CAM_TOP_WIDTH:-640}"
CAM_TOP_HEIGHT="${CAM_TOP_HEIGHT:-480}"
CAM_TOP_FPS="${CAM_TOP_FPS:-30}"

CAM_WRIST_INDEX="${CAM_WRIST_INDEX:-1}"
CAM_WRIST_WIDTH="${CAM_WRIST_WIDTH:-640}"
CAM_WRIST_HEIGHT="${CAM_WRIST_HEIGHT:-480}"
CAM_WRIST_FPS="${CAM_WRIST_FPS:-30}"

CAMERAS_JSON="{
  top: {type: opencv, index_or_path: $CAM_TOP_INDEX, width: $CAM_TOP_WIDTH, height: $CAM_TOP_HEIGHT, fps: $CAM_TOP_FPS},
  left_wrist: {type: opencv, index_or_path: $CAM_WRIST_INDEX, width: $CAM_WRIST_WIDTH, height: $CAM_WRIST_HEIGHT, fps: $CAM_WRIST_FPS}
}"

# -------- 에피소드 설정 --------
NUM_EPISODES="${NUM_EPISODES:-10}"
EPISODE_TIME="${EPISODE_TIME:-60}"
RESET_TIME="${RESET_TIME:-60}"
TASK="${TASK:-Pick the red block and place it on the blue dish}"

# -------- 기록 설정 --------
DATASET_REPO_ID="${DATASET_REPO_ID:-}"        # 빈 값이면 기록 안 함
DISPLAY_DATA="${DISPLAY_DATA:-true}"
DEVICE="${DEVICE:-cuda}"

# -------- 요약 출력 --------
cat <<EOF
========= SmolVLA Inference =========
 env        : $CONDA_ENV ($(python --version 2>&1))
 checkpoint : $CHECKPOINT
 robot      : $ROBOT_TYPE ($ROBOT_PORT) id=$ROBOT_ID
 cameras    : top(idx=$CAM_TOP_INDEX) left_wrist(idx=$CAM_WRIST_INDEX)
 task       : $TASK
 episodes   : $NUM_EPISODES (${EPISODE_TIME}s each, ${RESET_TIME}s reset)
 device     : $DEVICE
 display    : $DISPLAY_DATA
 record to  : ${DATASET_REPO_ID:-<not recording>}
=====================================
EOF

# -------- 실행 --------
INFER_ARGS=(
    --robot.type="$ROBOT_TYPE"
    --robot.port="$ROBOT_PORT"
    --robot.id="$ROBOT_ID"
    --robot.cameras="$CAMERAS_JSON"
    --policy.path="$CHECKPOINT"
    --policy.device="$DEVICE"
    --dataset.single_task="$TASK"
    --dataset.num_episodes="$NUM_EPISODES"
    --dataset.episode_time_s="$EPISODE_TIME"
    --dataset.reset_time_s="$RESET_TIME"
    --display_data="$DISPLAY_DATA"
)

# 기록용 dataset repo_id 가 있을 때만 추가
if [ -n "$DATASET_REPO_ID" ]; then
    INFER_ARGS+=(--dataset.repo_id="$DATASET_REPO_ID")
else
    INFER_ARGS+=(--dataset.repo_id="${USER}/smolvla_eval_$(date +%Y%m%d_%H%M%S)")
    INFER_ARGS+=(--dataset.push_to_hub=false)
fi

INFER_ARGS+=("$@")

python -m lerobot.scripts.lerobot_record "${INFER_ARGS[@]}"
