#!/usr/bin/env bash
# π0.5 학습 실행 스크립트
#
#   ./train_pi05.sh                                       # 기본값으로 학습 (GPU 1번)
#   ./train_pi05.sh --gpu 0                               # GPU 0번만 사용
#   ./train_pi05.sh -g 0,1 --num-gpus 2                   # GPU 0,1번으로 DDP
#   ./train_pi05.sh --gpu 2 --optimizer.lr=5e-5           # CLI 옵션 + draccus 인자
#   NUM_GPUS=4 ./train_pi05.sh                            # 4 GPU DDP (환경변수도 지원)
#   NUM_GPUS=2 MIXED_PRECISION=bf16 ./train_pi05.sh       # bf16
#   STEPS=3000 ./train_pi05.sh                            # 환경변수 override
#
# effective batch = BATCH_SIZE × NUM_GPUS.
# 공식 가이드: docs/source/pi05.mdx

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

# -------- CLI 인자 파싱 --------
# --gpu / -g <ids>       : CUDA_VISIBLE_DEVICES 지정 (예: 0 또는 0,1,2)
# --num-gpus / -n <N>    : DDP process 개수 (NUM_GPUS)
# 그 외 인자는 draccus(lerobot-train) 로 그대로 전달.
CLI_CUDA_VISIBLE_DEVICES="0,1,2,3"  # 기본값: GPU 0,1,2,3 사용 (필요에 따라 조정)
CLI_NUM_GPUS="4"
PASSTHROUGH_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu|-g)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value (e.g. --gpu 0 or --gpu 0,1)" >&2; exit 1; }
            CLI_CUDA_VISIBLE_DEVICES="$2"; shift 2 ;;
        --gpu=*)
            CLI_CUDA_VISIBLE_DEVICES="${1#*=}"; shift ;;
        --num-gpus|-n)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 1; }
            CLI_NUM_GPUS="$2"; shift 2 ;;
        --num-gpus=*)
            CLI_NUM_GPUS="${1#*=}"; shift ;;
        --)
            shift; PASSTHROUGH_ARGS+=("$@"); break ;;
        *)
            PASSTHROUGH_ARGS+=("$1"); shift ;;
    esac
done
set -- "${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"}"

# -------- conda env --------
CONDA_ENV="${CONDA_ENV:-hscho}"
# shellcheck disable=SC1091
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export PYTHONNOUSERSITE=1

# -------- 모델 설정 --------
POLICY_TYPE="${POLICY_TYPE:-pi05}"
POLICY_PATH="${POLICY_PATH:-lerobot/pi05_base}"  # pretrained ("" = from scratch)
POLICY_REPO_ID="${POLICY_REPO_ID:-}"             # 값 있으면 push_to_hub=true
DATASET_REPO_ID="${DATASET_REPO_ID:-CoRL2026-CSI/SO101-teleop_distribute_chocolate_pie_each_plate_100epi}"
# JOB_NAME="${JOB_NAME:-pi05_$(date +%Y%m%d_%H%M%S)}"
JOB_NAME="${JOB_NAME:-teleop_distribute_chocolate_pie_each_plate_100epi}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_DIR/outputs/train/$JOB_NAME}"

# -------- 학습 하이퍼파라미터 --------
BATCH_SIZE="${BATCH_SIZE:-32}"
STEPS="${STEPS:-14000}"
NUM_WORKERS="${NUM_WORKERS:-24}"
PERSISTENT_WORKERS="${PERSISTENT_WORKERS:-true}"
SEED="${SEED:-1000}"
DEVICE="${DEVICE:-cuda}"

# -------- π0.5 전용 설정 --------
# VLM backbone: gemma_2b (기본) / gemma_300m (경량)
PALIGEMMA_VARIANT="${PALIGEMMA_VARIANT:-gemma_2b}"
ACTION_EXPERT_VARIANT="${ACTION_EXPERT_VARIANT:-gemma_300m}"
DTYPE="${DTYPE:-bfloat16}"                        # bfloat16 | float32
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-true}"
COMPILE_MODEL="${COMPILE_MODEL:-false}"

# freeze 설정
# 공식 권장: 둘 다 false (full fine-tune). 메모리 부족 시 train_expert_only=true.
FREEZE_VISION_ENCODER="${FREEZE_VISION_ENCODER:-false}"
TRAIN_EXPERT_ONLY="${TRAIN_EXPERT_ONLY:-false}"

# normalization (pi05 기본: QUANTILES. 데이터셋에 quantile stats 없으면 MEAN_STD 로)
NORM_MAP="${NORM_MAP:-{\"ACTION\": \"MEAN_STD\", \"STATE\": \"MEAN_STD\", \"VISUAL\": \"IDENTITY\"}}"

# -------- Multi-GPU --------
# 우선순위: CLI 인자(--gpu, --num-gpus) > 환경변수 > 기본값.
# 기본값은 GPU 1번만 사용.
if [ -n "$CLI_CUDA_VISIBLE_DEVICES" ]; then
    export CUDA_VISIBLE_DEVICES="$CLI_CUDA_VISIBLE_DEVICES"
else
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
fi
if [ -n "$CLI_NUM_GPUS" ]; then
    NUM_GPUS="$CLI_NUM_GPUS"
else
    NUM_GPUS="${NUM_GPUS:-4}"
fi
MIXED_PRECISION="${MIXED_PRECISION:-no}"   # no | fp16 | bf16
MASTER_PORT="${MASTER_PORT:-0}"

# -------- 로깅 / 체크포인트 --------
SAVE_FREQ="${SAVE_FREQ:-14000}"
LOG_FREQ="${LOG_FREQ:-100}"
EVAL_FREQ="${EVAL_FREQ:-0}"

WANDB_ENABLE="${WANDB_ENABLE:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-lerobot-pi05}"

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
# pi05_base 는 base_0_rgb / left_wrist_0_rgb / right_wrist_0_rgb 를 기대.
# 데이터셋의 left_wrist, top 을 매핑한다.
CAMERA_RENAME_PAIRS=(
    "left_wrist:left_wrist_0_rgb"
    "top:base_0_rgb"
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
    IMG_AUG_SUMMARY="on [${_aug_list% }] (max=$IMG_AUG_MAX_NUM)"
    unset _aug_list
else
    IMG_AUG_SUMMARY="off"
fi
cat <<EOF
========= π0.5 Training =========
 env     : $CONDA_ENV ($(python --version 2>&1))
 policy  : type=$POLICY_TYPE  path=${POLICY_PATH:-<scratch>}  hub=${POLICY_REPO_ID:-off}
 model   : vlm=$PALIGEMMA_VARIANT  expert=$ACTION_EXPERT_VARIANT  dtype=$DTYPE
 freeze  : vision=$FREEZE_VISION_ENCODER  expert_only=$TRAIN_EXPERT_ONLY
 dataset : $DATASET_REPO_ID
 output  : $OUTPUT_DIR
 train   : steps=$STEPS  batch=$BATCH_SIZE (global=$EFFECTIVE_BS)  workers=$NUM_WORKERS
 device  : $DEVICE  gpus=$NUM_GPUS  visible=$CUDA_VISIBLE_DEVICES  precision=$MIXED_PRECISION
 memory  : grad_ckpt=$GRADIENT_CHECKPOINTING  compile=$COMPILE_MODEL
 wandb   : $WANDB_ENABLE (project=$WANDB_PROJECT)
 rename  : ${POLICY_RENAME_MAP:-<none>}
 img aug : $IMG_AUG_SUMMARY
 norm    : $NORM_MAP
==================================
EOF

# -------- 실행 --------
TRAIN_ARGS=(
    "${POLICY_CLI_ARGS[@]}"
    --policy.device="$DEVICE"
    --policy.paligemma_variant="$PALIGEMMA_VARIANT"
    --policy.action_expert_variant="$ACTION_EXPERT_VARIANT"
    --policy.dtype="$DTYPE"
    --policy.gradient_checkpointing="$GRADIENT_CHECKPOINTING"
    --policy.compile_model="$COMPILE_MODEL"
    --policy.freeze_vision_encoder="$FREEZE_VISION_ENCODER"
    --policy.train_expert_only="$TRAIN_EXPERT_ONLY"
    --policy.normalization_mapping="$NORM_MAP"
    --dataset.repo_id="$DATASET_REPO_ID"
    --output_dir="$OUTPUT_DIR"
    --job_name="$JOB_NAME"
    --batch_size="$BATCH_SIZE"
    --steps="$STEPS"
    --num_workers="$NUM_WORKERS"
    --seed="$SEED"
    --save_freq="$SAVE_FREQ"
    --log_freq="$LOG_FREQ"
    --eval_freq="$EVAL_FREQ"
    --wandb.enable="$WANDB_ENABLE"
    --wandb.project="$WANDB_PROJECT"
)
[ -n "$POLICY_RENAME_MAP" ] && TRAIN_ARGS+=(--rename_map="$POLICY_RENAME_MAP")

# 이미지 augmentation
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
        echo "WARN: IMG_AUG=true but all transforms off; augmentation disabled." >&2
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
