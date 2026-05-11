#!/usr/bin/env bash
# 7개 π0.5 학습을 순차 실행하는 wrapper.
#
#   ./run_all_pi05.sh                    # 1→7 순차 학습 (모두 GPU 0,1,2,3 사용)
#   ./run_all_pi05.sh --gpu 0,1 -n 2     # GPU/DDP override (모든 stage 에 동일 적용)
#   ./run_all_pi05.sh --optimizer.lr=5e-5  # draccus 인자 (모든 stage)
#
# 각 스크립트는 별도 bash 프로세스로 실행되므로 변수 누수 없음.
# 한 stage 가 실패하면 set -e 로 즉시 중단.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

STAGES=(
    "close_pot_lid"
    "sort_blocks"
    "fold_towel"
    "distribute_chocolate_pie"
    "place_spoon"
    "arrange_RGBblock"
    "stack_RGBblock"
)

START_FROM="${START_FROM:-0}"   # 중간부터 재시작 (0=처음, 3=4번째부터)

i=0
for stage in "${STAGES[@]}"; do
    if (( i < START_FROM )); then
        echo "[$(date '+%F %T')] (skip) Stage $((i+1))/7: $stage"
        i=$((i+1))
        continue
    fi
    echo
    echo "================================================================"
    echo "[$(date '+%F %T')]  Stage $((i+1))/7: $stage"
    echo "================================================================"
    "$SCRIPT_DIR/train_pi05_${stage}.sh" "$@"
    i=$((i+1))
done

echo
echo "[$(date '+%F %T')] All 7 π0.5 training stages finished."
