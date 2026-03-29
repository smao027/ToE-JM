#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
PROJECT_ROOT="$(realpath "$SCRIPT_DIR/..")"
echo "PROJECT_ROOT = $PROJECT_ROOT"

# ===== Hyperparams =====
SEEDS=($(seq 1 10))
MODEL_LIST=("ToE")  

SOURCE="pbc"

D_BASE=3
D_LONG=1
D_MODEL=32
NHEAD=4
N_EXPERT=4
NUM_DECODER_LAYERS=1

PRED_STEPS=6
N_EPOCH=50
BATCH_SIZE=32
WEIGHT=0.1
CENSOR_RATE="0.59"
USE_CV=true
FOLD=10

# ✅ 新增：动态预测 start time 列表 (3.5 和 5)
START_TIMES=(3.5)

# ===== Train loop =====
for MODEL in "${MODEL_LIST[@]}"; do
  for SEED in "${SEEDS[@]}"; do
    for START in "${START_TIMES[@]}"; do

      echo "----------------------------------------------------"
      echo "SEED=$SEED | MODEL=$MODEL | START=$START | SOURCE=$SOURCE"
      echo "----------------------------------------------------"

      CV_FLAGS=()
      if [[ "$USE_CV" == true ]]; then
        CV_FLAGS+=(--use_cv --fold "$FOLD")
      fi
      
      pushd "$PROJECT_ROOT/main" >/dev/null

      conda run -n ToE_environment python pbc.py \
        --model "$MODEL" \
        --source "$SOURCE" \
        --d_base "$D_BASE" \
        --d_long "$D_LONG" \
        --d_model "$D_MODEL" \
        --nhead "$NHEAD" \
        --n_expert "$N_EXPERT" \
        --num_decoder_layers "$NUM_DECODER_LAYERS" \
        --pred_steps "$PRED_STEPS" \
        --n_epoch "$N_EPOCH" \
        --batch_size "$BATCH_SIZE" \
        --seed "$SEED" \
        --weight "$WEIGHT" \
        --censor_rate "$CENSOR_RATE" \
        --start "$START" \
        "${CV_FLAGS[@]}"

      popd >/dev/null

      echo "✅ Done: SEED=$SEED MODEL=$MODEL START=$START"
      echo

    done
  done
done

echo "🎉 All experiments finished!"
