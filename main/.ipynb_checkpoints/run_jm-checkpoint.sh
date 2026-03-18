#!/bin/bash
set -euo pipefail

# ==============================
#   自动化实验：JM vs ToE
# ==============================

# 当前脚本路径与项目根目录
SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
PROJECT_ROOT="$(realpath "$SCRIPT_DIR/..")"
echo "📂 PROJECT_ROOT = $PROJECT_ROOT"

# ==============================
#   可配置超参数
# ==============================
SEEDS=($(seq 17 30))

#MODEL_LIST=("Gate")    # 要测试的模型
MODEL_LIST=("ToE" "JM")    # 要测试的模型
#SOURCE_LIST=("JM" "ToE")   # 对应的数据来源，可与 MODEL 一致
SOURCE=("JM") 
I_IDS=1000
D_LONG=3                   # --d_long
D_BASE=2
D_MODEL=32                 # --d_model
NHEAD=4                    # --nhead
NUM_DECODER_LAYERS=7       # --num_decoder_layers
N_EPOCH=50                 # --n_epoch
BATCH_SIZE=32              # --batch_size
PRED_STEPS=2              # --pred_steps
CENSOR_RATE=0.4

# Conda 环境
CONDA_ENV="myenv3"

# ==============================
#   主循环
# ==============================
for MODEL in "${MODEL_LIST[@]}"; do
  for SEED in "${SEEDS[@]}"; do

    echo "----------------------------------------"
    echo "🎯 Running: MODEL=$MODEL | SOURCE=$SOURCE | SEED=$SEED"
    echo "----------------------------------------"
    pushd "$PROJECT_ROOT/main" >/dev/null

    conda run -n "$CONDA_ENV" python JM_main.py \
      --model "$MODEL" \
      --source "$SOURCE" \
      --d_base "$D_BASE" \
      --d_long "$D_LONG" \
      --d_model "$D_MODEL" \
      --nhead "$NHEAD" \
      --num_decoder_layers "$NUM_DECODER_LAYERS" \
      --n_epoch "$N_EPOCH" \
      --batch_size "$BATCH_SIZE" \
      --pred_steps "$PRED_STEPS" \
      --seed "$SEED" \
      --censor "$CENSOR_RATE"

    popd >/dev/null

    echo "✅ Done: MODEL=$MODEL | SEED=$SEED"
    echo
  done
done

echo "🎉 All JM & ToE experiments finished!"
