#!/usr/bin/env bash
# SmolVLA 학습 실행 스크립트
#
#   ./train_smolvla.sh                                    # 기본값으로 학습
#   NUM_GPUS=4 ./train_smolvla.sh                         # 4 GPU DDP
#   NUM_GPUS=2 MIXED_PRECISION=bf16 ./train_smolvla.sh    # bf16
#   CUDA_VISIBLE_DEVICES=0,2 ./train_smolvla.sh           # GPU 0,2 만 사용 (NUM_GPUS 자동=2)
#   STEPS=1000 ./train_smolvla.sh                         # 환경변수 override
#   ./train_smolvla.sh --optimizer.lr=2e-4                # draccus 인자 직접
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
export PYTHONNOUSERSITE=1   # ~/.local (user-site) 차단

# -------- 학습 설정 --------
POLICY_TYPE="${POLICY_TYPE:-smolvla}"
POLICY_PATH="${POLICY_PATH:-lerobot/smolvla_base}"   # "" 이면 from scratch
POLICY_REPO_ID="${POLICY_REPO_ID:-}"                 # 값 있으면 push_to_hub=true
# DATASET_REPO_ID="${DATASET_REPO_ID:-CoRL2026-CSI/isaaclab-pickplacecube-so101-1000epis-no-randomize}"
DATASET_REPO_ID="${DATASET_REPO_ID:-CoRL2026-CSI/SO101-teleop_sort_blocks_100epi}"
# JOB_NAME="${JOB_NAME:-smolvla_$(date +%Y%m%d_%H%M%S)}"
JOB_NAME="${JOB_NAME:-teleop_smolvla_sort_blocks}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_DIR/outputs/train/$JOB_NAME}"

BATCH_SIZE="${BATCH_SIZE:-128}"
STEPS="${STEPS:-18500}"
NUM_WORKERS="${NUM_WORKERS:-6}"
# epoch 경계마다 dataloader worker 재생성 비용을 없앰 (작은 dataset + AV1 디코더 환경에서 효과 큼).
# num_workers > 0 일 때만 의미 있음.
PERSISTENT_WORKERS="${PERSISTENT_WORKERS:-true}"
SEED="${SEED:-1000}"
DEVICE="${DEVICE:-cuda}"

# -------- 액션 청크 / 관측 / inference 설정 --------
# CHUNK_SIZE: 한 번에 예측하는 action step 수 (학습 타겟 chunk 길이)
# N_ACTION_STEPS: 실제로 실행할 action step 수 (CHUNK_SIZE 이하)
# N_OBS_STEPS: 정책 입력으로 들어가는 과거 관측 step 수
# NUM_INFERENCE_STEPS: flow matching 의 denoising iteration 수
CHUNK_SIZE="${CHUNK_SIZE:-50}"
N_ACTION_STEPS="${N_ACTION_STEPS:-$CHUNK_SIZE}"
N_OBS_STEPS="${N_OBS_STEPS:-1}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"   # 예: "0,2" → GPU 0,2 만 사용. 비우면 모든 GPU
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
    export CUDA_VISIBLE_DEVICES
    # CUDA_VISIBLE_DEVICES 가 명시되면 NUM_GPUS 는 그 개수로 자동 설정
    _n_visible=$(awk -F',' '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
    NUM_GPUS="${NUM_GPUS:-$_n_visible}"
    unset _n_visible
fi
NUM_GPUS="${NUM_GPUS:-2}"
MIXED_PRECISION="${MIXED_PRECISION:-no}"   # no | fp16 | bf16
MASTER_PORT="${MASTER_PORT:-0}"            # 0 = auto

SAVE_FREQ="${SAVE_FREQ:-18500}"
LOG_FREQ="${LOG_FREQ:-100}"
EVAL_FREQ="${EVAL_FREQ:-0}"

WANDB_ENABLE="${WANDB_ENABLE:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-lerobot-smolvla}"

# -------- 이미지 augmentation (각 transform 개별 on/off) --------
# IMG_AUG=true 일 때만 활성. 각 transform 은 1=on / 0=off.
# MAX_NUM 은 매 프레임당 샘플링할 개수 (자동으로 켜진 개수 이하로 clip).
# 파라미터 범위는 lerobot 기본값 사용.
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
# "dataset_name:policy_name" 형태, `observation.images.` prefix 자동.
# 비우려면 CAMERA_RENAME_PAIRS=()
# 완전한 JSON override 는 POLICY_RENAME_MAP 환경변수로.
CAMERA_RENAME_PAIRS=(
    "left_wrist:camera1"
    "top:camera2"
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
# --policy.path 와 --policy.type 은 배타적 (lerobot parser.py).
POLICY_CLI_ARGS=()
if [ -n "$POLICY_PATH" ]; then
    POLICY_CLI_ARGS+=(--policy.path="$POLICY_PATH")
else
    POLICY_CLI_ARGS+=(--policy.type="$POLICY_TYPE")
fi
# smolvla_base 의 기본 config 는 push_to_hub=true 라서 명시적으로 꺼야 함.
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
========= SmolVLA Training =========
 env     : $CONDA_ENV ($(python --version 2>&1))
 policy  : type=$POLICY_TYPE  path=${POLICY_PATH:-<scratch>}  hub=${POLICY_REPO_ID:-off}
 dataset : $DATASET_REPO_ID
 output  : $OUTPUT_DIR
 train   : steps=$STEPS  batch=$BATCH_SIZE (global=$EFFECTIVE_BS)  workers=$NUM_WORKERS (persistent=$PERSISTENT_WORKERS)
 chunk   : size=$CHUNK_SIZE  n_action=$N_ACTION_STEPS  n_obs=$N_OBS_STEPS  infer_steps=$NUM_INFERENCE_STEPS
 device  : $DEVICE  gpus=$NUM_GPUS (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<all>})  precision=$MIXED_PRECISION
 wandb   : $WANDB_ENABLE (project=$WANDB_PROJECT)
 rename  : ${POLICY_RENAME_MAP:-<none>}
 img aug : $IMG_AUG_SUMMARY
====================================
EOF

# -------- 실행 --------
# OUTPUT_DIR 은 mkdir 하지 않음 (train.py:122 가 존재 시 에러)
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

# 이미지 augmentation: 켜진 transform 만 JSON dict 로 조립해서 한 번에 전달.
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
    # lerobot 공식 multi-GPU 방식: docs/source/multi_gpu_training.mdx
    # accelerate 바이너리가 user-site 에 있을 수 있어 python -m 으로 호출.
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

##############################################################################################

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

# -------- conda env --------
CONDA_ENV="${CONDA_ENV:-hscho}"
# shellcheck disable=SC1091
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export PYTHONNOUSERSITE=1   # ~/.local (user-site) 차단

# -------- 학습 설정 --------
POLICY_TYPE="${POLICY_TYPE:-smolvla}"
POLICY_PATH="${POLICY_PATH:-lerobot/smolvla_base}"   # "" 이면 from scratch
POLICY_REPO_ID="${POLICY_REPO_ID:-}"                 # 값 있으면 push_to_hub=true
# DATASET_REPO_ID="${DATASET_REPO_ID:-CoRL2026-CSI/isaaclab-pickplacecube-so101-1000epis-no-randomize}"
DATASET_REPO_ID="${DATASET_REPO_ID:-CoRL2026-CSI/SO101-DualArm-teleop_fold_towel_100epi}"
# JOB_NAME="${JOB_NAME:-smolvla_$(date +%Y%m%d_%H%M%S)}"
JOB_NAME="${JOB_NAME:-teleop_smolvla_fold_towel}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_DIR/outputs/train/$JOB_NAME}"

BATCH_SIZE="${BATCH_SIZE:-128}"
STEPS="${STEPS:-12800}"
NUM_WORKERS="${NUM_WORKERS:-6}"
# epoch 경계마다 dataloader worker 재생성 비용을 없앰 (작은 dataset + AV1 디코더 환경에서 효과 큼).
# num_workers > 0 일 때만 의미 있음.
PERSISTENT_WORKERS="${PERSISTENT_WORKERS:-true}"
SEED="${SEED:-1000}"
DEVICE="${DEVICE:-cuda}"

# -------- 액션 청크 / 관측 / inference 설정 --------
# CHUNK_SIZE: 한 번에 예측하는 action step 수 (학습 타겟 chunk 길이)
# N_ACTION_STEPS: 실제로 실행할 action step 수 (CHUNK_SIZE 이하)
# N_OBS_STEPS: 정책 입력으로 들어가는 과거 관측 step 수
# NUM_INFERENCE_STEPS: flow matching 의 denoising iteration 수
CHUNK_SIZE="${CHUNK_SIZE:-50}"
N_ACTION_STEPS="${N_ACTION_STEPS:-$CHUNK_SIZE}"
N_OBS_STEPS="${N_OBS_STEPS:-1}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"   # 예: "0,2" → GPU 0,2 만 사용. 비우면 모든 GPU
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
    export CUDA_VISIBLE_DEVICES
    # CUDA_VISIBLE_DEVICES 가 명시되면 NUM_GPUS 는 그 개수로 자동 설정
    _n_visible=$(awk -F',' '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
    NUM_GPUS="${NUM_GPUS:-$_n_visible}"
    unset _n_visible
fi
NUM_GPUS="${NUM_GPUS:-2}"
MIXED_PRECISION="${MIXED_PRECISION:-no}"   # no | fp16 | bf16
MASTER_PORT="${MASTER_PORT:-0}"            # 0 = auto

SAVE_FREQ="${SAVE_FREQ:-12800}"
LOG_FREQ="${LOG_FREQ:-100}"
EVAL_FREQ="${EVAL_FREQ:-0}"

WANDB_ENABLE="${WANDB_ENABLE:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-lerobot-smolvla}"

# -------- 이미지 augmentation (각 transform 개별 on/off) --------
# IMG_AUG=true 일 때만 활성. 각 transform 은 1=on / 0=off.
# MAX_NUM 은 매 프레임당 샘플링할 개수 (자동으로 켜진 개수 이하로 clip).
# 파라미터 범위는 lerobot 기본값 사용.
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
# "dataset_name:policy_name" 형태, `observation.images.` prefix 자동.
# 비우려면 CAMERA_RENAME_PAIRS=()
# 완전한 JSON override 는 POLICY_RENAME_MAP 환경변수로.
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
# --policy.path 와 --policy.type 은 배타적 (lerobot parser.py).
POLICY_CLI_ARGS=()
if [ -n "$POLICY_PATH" ]; then
    POLICY_CLI_ARGS+=(--policy.path="$POLICY_PATH")
else
    POLICY_CLI_ARGS+=(--policy.type="$POLICY_TYPE")
fi
# smolvla_base 의 기본 config 는 push_to_hub=true 라서 명시적으로 꺼야 함.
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
========= SmolVLA Training =========
 env     : $CONDA_ENV ($(python --version 2>&1))
 policy  : type=$POLICY_TYPE  path=${POLICY_PATH:-<scratch>}  hub=${POLICY_REPO_ID:-off}
 dataset : $DATASET_REPO_ID
 output  : $OUTPUT_DIR
 train   : steps=$STEPS  batch=$BATCH_SIZE (global=$EFFECTIVE_BS)  workers=$NUM_WORKERS (persistent=$PERSISTENT_WORKERS)
 chunk   : size=$CHUNK_SIZE  n_action=$N_ACTION_STEPS  n_obs=$N_OBS_STEPS  infer_steps=$NUM_INFERENCE_STEPS
 device  : $DEVICE  gpus=$NUM_GPUS (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<all>})  precision=$MIXED_PRECISION
 wandb   : $WANDB_ENABLE (project=$WANDB_PROJECT)
 rename  : ${POLICY_RENAME_MAP:-<none>}
 img aug : $IMG_AUG_SUMMARY
====================================
EOF

# -------- 실행 --------
# OUTPUT_DIR 은 mkdir 하지 않음 (train.py:122 가 존재 시 에러)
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

# 이미지 augmentation: 켜진 transform 만 JSON dict 로 조립해서 한 번에 전달.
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
    # lerobot 공식 multi-GPU 방식: docs/source/multi_gpu_training.mdx
    # accelerate 바이너리가 user-site 에 있을 수 있어 python -m 으로 호출.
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
