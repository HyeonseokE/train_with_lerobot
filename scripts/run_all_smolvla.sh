#!/usr/bin/env bash
# 두 SmolVLA 학습을 순차 실행하는 wrapper.
#
#   ./run_all_smolvla.sh                     # 둘 다 기본값으로 학습
#   NUM_GPUS=4 ./run_all_smolvla.sh          # 둘 다 4 GPU 로 override
#   ./run_all_smolvla.sh --optimizer.lr=2e-4 # 둘 다 같은 draccus 인자
#
# 각 스크립트는 별도 bash 프로세스로 실행되므로 변수 누수 없음.
# 한 쪽이 실패하면 set -e 로 즉시 중단.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[$(date '+%F %T')] >> Stage 1: sort_blocks"
"$SCRIPT_DIR/train_smolvla_sort_blocks.sh" "$@"

echo
echo "[$(date '+%F %T')] >> Stage 2: fold_towel (DualArm)"
"$SCRIPT_DIR/train_smolvla_fold_towel.sh" "$@"

echo
echo "[$(date '+%F %T')] All training jobs finished."
