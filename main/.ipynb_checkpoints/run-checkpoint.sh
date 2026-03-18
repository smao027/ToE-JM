#!/bin/bash
set -euo pipefail


# 脚本自身所在目录
SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"

# 上一级目录（项目根）
PROJECT_ROOT="$(realpath "$SCRIPT_DIR/..")"  # 如果没有 realpath，可看下面替代
echo "PROJECT_ROOT = $PROJECT_ROOT"


# ========= 可配置超参 =========
SEEDS=($(seq 1 10))     # 或者：SEEDS=(23)

MODEL_LIST=("ToE" "JM" "LSR")     # --model
SOURCE="LSR"            # --source
I_IDS=1000              # --I  模拟受试者数量

D_BASE=2                # --d_base
D_LONG=3                # --d_long
D_MODEL=32              # --d_model
NHEAD=4                 # --nhead
N_EXPERT=4              # --n_expert
NUM_DECODER_LAYERS=7    # --num_decoder_layers

PRED_STEPS=6            # --pred_steps
N_EPOCH=50              # --n_epoch
BATCH_SIZE=32           # --batch_size
WEIGHT=0.1              # --weight

CENSOR_RATE="0.13"      # --censor_rate  （字符串类型，保持引号）
STEP=4                  # --step         （浮点）
LASTTIME=0.5            # --lasttime     （浮点）

USE_CV=true            # --use_cv（flag，无值）；需要交叉验证就设为 true
FOLD=10                 # --fold（仅在 USE_CV=true 时有用）

# ========= 主循环 =========
for SEED in "${SEEDS[@]}"; do

    # Step 1: Generate simulated data with the current seed
    DATA_DIR="${PROJECT_ROOT}/data"
    # 如果你的模拟脚本生成的文件名就是 sim_${SOURCE}_${I_IDS}_${SEED}.csv：
    DATA_FILE="${DATA_DIR}/sim_${SOURCE}_${I_IDS}_${SEED}.csv"

    if [[ -f "$DATA_FILE" ]]; then
        echo "➡️  Seed=$SEED 的模拟数据已存在：$DATA_FILE，跳过模拟步骤。"
    else
        echo "🔄  生成模拟数据（seed=$SEED）..."
        cd "$PROJECT_ROOT"   # 或者：cd "$SCRIPT_DIR/.."
        python Simulations/data_simulation_LSR.py --I $I_IDS --seed $SEED
    fi
  for MODEL in "${MODEL_LIST[@]}"; do
    echo "----------------------------------------"
    echo "Running: SEED=$SEED  MODEL=$MODEL  SOURCE=$SOURCE"
    echo "----------------------------------------"

    # # 组装可选 flag
    # CV_FLAGS=()
    # if [[ "$USE_CV" == true ]]; then
    #   CV_FLAGS+=(--use_cv --fold "$FOLD")
    # fi
    # pushd "$PROJECT_ROOT/main" >/dev/null
    # conda run -n myenv3 python main.py \
    #   --model "$MODEL" \
    #   --source "$SOURCE" \
    #   --I "$I_IDS" \
    #   --d_base "$D_BASE" \
    #   --d_long "$D_LONG" \
    #   --d_model "$D_MODEL" \
    #   --nhead "$NHEAD" \
    #   --n_expert "$N_EXPERT" \
    #   --num_decoder_layers "$NUM_DECODER_LAYERS" \
    #   --pred_steps "$PRED_STEPS" \
    #   --n_epoch "$N_EPOCH" \
    #   --batch_size "$BATCH_SIZE" \
    #   --seed "$SEED" \
    #   --weight "$WEIGHT" \
    #   --censor_rate "$CENSOR_RATE" \
    #   --step "$STEP" \
    #   --lasttime "$LASTTIME" \
    #   "${CV_FLAGS[@]}"
    # popd >/dev/null

    # echo "✅ Done: SEED=$SEED MODEL=$MODEL"
    # echo
  done  # closes inner model loop
done    # closes outer seed loop

echo "🎉 All experiments finished!"
