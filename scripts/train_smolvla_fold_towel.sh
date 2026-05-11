#!/usr/bin/env bash
# SmolVLA 학습 - SO101 DualArm fold_towel (dual-arm, 12-DoF, 3 cameras)
#
#   ./train_smolvla_fold_towel.sh                                 # 기본값
#   NUM_GPUS=4 ./train_smolvla_fold_towel.sh                      # 4 GPU DDP
#   CUDA_VISIBLE_DEVICES=0,2 ./train_smolvla_fold_towel.sh
#   STEPS=10000 ./train_smolvla_fold_towel.sh
#
# Dual-arm note:
#   - dataset action/state shape = [12]; SmolVLA 은 max_action_dim=32 으로 자동 zero-pad.
#   - dataset cameras = left_wrist, left_top, right_wrist; SmolVLA 은 카메라 개수 제한 없음.
#
# effective batch = BATCH_SIZE × NUM_GPUS.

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

# -------- 학습 설정 --------
POLICY_TYPE="${POLICY_TYPE:-smolvla}"
POLICY_PATH="${POLICY_PATH:-lerobot/smolvla_base}"
POLICY_REPO_ID="${POLICY_REPO_ID:-}"

DATASET_REPO_ID="${DATASET_REPO_ID:-CoRL2026-CSI/SO101-DualArm-teleop_fold_towel_100epi}"
JOB_NAME="${JOB_NAME:-teleop_smolvla_fold_towel}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_DIR/outputs/train/$JOB_NAME}"

BATCH_SIZE="${BATCH_SIZE:-128}"
# 50 epoch ≈ 65151 frames × 50 / (128 × 2) = 12724  →  12800
STEPS="${STEPS:-12800}"
NUM_WORKERS="${NUM_WORKERS:-6}"
PERSISTENT_WORKERS="${PERSISTENT_WORKERS:-true}"
SEED="${SEED:-1000}"
DEVICE="${DEVICE:-cuda}"

CHUNK_SIZE="${CHUNK_SIZE:-50}"
N_ACTION_STEPS="${N_ACTION_STEPS:-$CHUNK_SIZE}"
N_OBS_STEPS="${N_OBS_STEPS:-1}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
    export CUDA_VISIBLE_DEVICES
    _n_visible=$(awk -F',' '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
    NUM_GPUS="${NUM_GPUS:-$_n_visible}"
    unset _n_visible
fi
NUM_GPUS="${NUM_GPUS:-2}"
MIXED_PRECISION="${MIXED_PRECISION:-no}"
MASTER_PORT="${MASTER_PORT:-0}"

SAVE_FREQ="${SAVE_FREQ:-12800}"
LOG_FREQ="${LOG_FREQ:-100}"
EVAL_FREQ="${EVAL_FREQ:-0}"

WANDB_ENABLE="${WANDB_ENABLE:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-lerobot-smolvla}"

# -------- 이미지 augmentation --------
IMG_AUG="${IMG_AUG:-true}"
IMG_AUG_MAX_NUM="${IMG_AUG_MAX_NUM:-3}"
IMG_AUG_RANDOM_ORDER="${IMG_AUG_RANDOM_ORDER:-true}"
IMG_AUG_BRIGHTNESS="${IMG_AUG_BRIGHTNESS:-1}"
IMG_AUG_CONTRAST="${IMG_AUG_CONTRAST:-1}"
IMG_AUG_SATURATION="${IMG_AUG_SATURATION:-1}"
IMG_AUG_HUE="${IMG_AUG_HUE:-1}"
IMG_AUG_SHARPNESS="${IMG_AUG_SHARPNESS:-1}"
IMG_AUG_AFFINE="${IMG_AUG_AFFINE:-1}"

# -------- 카메라 rename (dataset → policy) --------
# fold_towel dataset cameras: left_wrist, left_top, right_wrist (3개)
CAMERA_RENAME_PAIRS=(
    "left_wrist:camera1"
    "left_top:camera2"
    "right_wrist:camera3"
)

if [ -z "${POLICY_RENAME_MAP+x}" ]; then
    POLICY_RENAME_MAP=""
    if (( ${#CAMERA_RENAME_PAIRS[@]} )); then
        for _p in "${CAMERA_RENAME_PAIRS[@]}"; do
            _src="${_p%%:*}"; _dst="${_p##*:}"
            POLICY_RENAME_MAP+="${POLICY_RENAME_MAP:+, }\"observation.images.${_src}\": \"observation.images.${_dst}\""
        done
        POLICY_RENAME_MAP="{${POLICY_RENAME_MAP}}"
    fi
fi

# -------- policy CLI 분기 --------
POLICY_CLI_ARGS=()
if [ -n "$POLICY_PATH" ]; then
    POLICY_CLI_ARGS+=(--policy.path="$POLICY_PATH")
else
    POLICY_CLI_ARGS+=(--policy.type="$POLICY_TYPE")
fi
if [ -n "$POLICY_REPO_ID" ]; then
    POLICY_CLI_ARGS+=(--policy.push_to_hub=true --policy.repo_id="$POLICY_REPO_ID")
else
    POLICY_CLI_ARGS+=(--policy.push_to_hub=false)
fi

# -------- 요약 출력 --------
EFFECTIVE_BS=$(( BATCH_SIZE * NUM_GPUS ))
if [ "$IMG_AUG" = "true" ]; then
    _aug_list=""
    [ "$IMG_AUG_BRIGHTNESS" = "1" ] && _aug_list+="brightness "
    [ "$IMG_AUG_CONTRAST"   = "1" ] && _aug_list+="contrast "
    [ "$IMG_AUG_SATURATION" = "1" ] && _aug_list+="saturation "
    [ "$IMG_AUG_HUE"        = "1" ] && _aug_list+="hue "
    [ "$IMG_AUG_SHARPNESS"  = "1" ] && _aug_list+="sharpness "
    [ "$IMG_AUG_AFFINE"     = "1" ] && _aug_list+="affine "
    IMG_AUG_SUMMARY="on [${_aug_list% }] (max_num=$IMG_AUG_MAX_NUM, random_order=$IMG_AUG_RANDOM_ORDER)"
    unset _aug_list
else
    IMG_AUG_SUMMARY="off"
fi
cat <<EOF
========= SmolVLA Training (fold_towel / DualArm) =========
 env     : $CONDA_ENV ($(python --version 2>&1))
 policy  : type=$POLICY_TYPE  path=${POLICY_PATH:-<scratch>}  hub=${POLICY_REPO_ID:-off}
 dataset : $DATASET_REPO_ID  (action=12, state=12, 3 cameras)
 output  : $OUTPUT_DIR
 train   : steps=$STEPS  batch=$BATCH_SIZE (global=$EFFECTIVE_BS)  workers=$NUM_WORKERS (persistent=$PERSISTENT_WORKERS)
 chunk   : size=$CHUNK_SIZE  n_action=$N_ACTION_STEPS  n_obs=$N_OBS_STEPS  infer_steps=$NUM_INFERENCE_STEPS
 device  : $DEVICE  gpus=$NUM_GPUS (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<all>})  precision=$MIXED_PRECISION
 wandb   : $WANDB_ENABLE (project=$WANDB_PROJECT)
 rename  : ${POLICY_RENAME_MAP:-<none>}
 img aug : $IMG_AUG_SUMMARY
==========================================================
EOF

# -------- 실행 --------
TRAIN_ARGS=(
    "${POLICY_CLI_ARGS[@]}"
    --policy.device="$DEVICE"
    --policy.chunk_size="$CHUNK_SIZE"
    --policy.n_action_steps="$N_ACTION_STEPS"
    --policy.n_obs_steps="$N_OBS_STEPS"
    --policy.num_steps="$NUM_INFERENCE_STEPS"
    --dataset.repo_id="$DATASET_REPO_ID"
    --output_dir="$OUTPUT_DIR"
    --job_name="$JOB_NAME"
    --batch_size="$BATCH_SIZE"
    --steps="$STEPS"
    --num_workers="$NUM_WORKERS"
    --persistent_workers="$PERSISTENT_WORKERS"
    --seed="$SEED"
    --save_freq="$SAVE_FREQ"
    --log_freq="$LOG_FREQ"
    --eval_freq="$EVAL_FREQ"
    --wandb.enable="$WANDB_ENABLE"
    --wandb.project="$WANDB_PROJECT"
)
[ -n "$POLICY_RENAME_MAP" ] && TRAIN_ARGS+=(--rename_map="$POLICY_RENAME_MAP")

if [ "$IMG_AUG" = "true" ]; then
    _tfs="" ; _n=0
    _add() {
        [ -n "$_tfs" ] && _tfs+=", "
        _tfs+="\"$1\": {\"weight\": 1.0, \"type\": \"$2\", \"kwargs\": $3}"
        _n=$((_n+1))
    }
    [ "$IMG_AUG_BRIGHTNESS" = "1" ] && _add brightness ColorJitter     '{"brightness": [0.8, 1.2]}'
    [ "$IMG_AUG_CONTRAST"   = "1" ] && _add contrast   ColorJitter     '{"contrast": [0.8, 1.2]}'
    [ "$IMG_AUG_SATURATION" = "1" ] && _add saturation ColorJitter     '{"saturation": [0.5, 1.5]}'
    [ "$IMG_AUG_HUE"        = "1" ] && _add hue        ColorJitter     '{"hue": [-0.05, 0.05]}'
    [ "$IMG_AUG_SHARPNESS"  = "1" ] && _add sharpness  SharpnessJitter '{"sharpness": [0.5, 1.5]}'
    [ "$IMG_AUG_AFFINE"     = "1" ] && _add affine     RandomAffine    '{"degrees": [-5.0, 5.0], "translate": [0.05, 0.05]}'
    unset -f _add
    if (( _n > 0 )); then
        _max_n="$IMG_AUG_MAX_NUM"
        (( _max_n > _n )) && _max_n="$_n"
        TRAIN_ARGS+=(
            --dataset.image_transforms.enable=true
            --dataset.image_transforms.max_num_transforms="$_max_n"
            --dataset.image_transforms.random_order="$IMG_AUG_RANDOM_ORDER"
            --dataset.image_transforms.tfs="{${_tfs}}"
        )
    else
        echo "WARN: IMG_AUG=true but all individual transforms are off; augmentation disabled." >&2
    fi
    unset _tfs _n _max_n
fi

TRAIN_ARGS+=("$@")

if [ "$NUM_GPUS" -gt 1 ]; then
    LEROBOT_TRAIN_BIN="$(command -v lerobot-train)"
    [ -z "$LEROBOT_TRAIN_BIN" ] && { echo "ERROR: lerobot-train not found in '$CONDA_ENV'" >&2; exit 1; }
    python -m accelerate.commands.launch \
        --multi_gpu \
        --num_processes="$NUM_GPUS" \
        --num_machines=1 \
        --mixed_precision="$MIXED_PRECISION" \
        --main_process_port="$MASTER_PORT" \
        "$LEROBOT_TRAIN_BIN" \
        "${TRAIN_ARGS[@]}"
else
    python -m lerobot.scripts.lerobot_train "${TRAIN_ARGS[@]}"
fi
