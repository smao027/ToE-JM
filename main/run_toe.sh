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
SEEDS=($(seq 1 2))

#MODEL_LIST=("Gate")    # 要测试的模型
MODEL_LIST=("ToE")    # 要测试的模型
#SOURCE_LIST=("JM" "ToE")   # 对应的数据来源，可与 MODEL 一致
SOURCE=("ToE") 
I_IDS=1000
D_LONG=3                   # --d_long
D_BASE=2
D_MODEL=32                 # --d_model
NHEAD=4                    # --nhead
NUM_DECODER_LAYERS=1       # --num_decoder_layers
N_EPOCH=50                 # --n_epoch
BATCH_SIZE=32              # --batch_size
PRED_STEPS=6              # --pred_steps
#OPT="none"
OPT="none"
#CENSOR_RATE=0.2
CENSOR_RATE_LIST=(0.4)
VISIT_TYPE_LIST=("all")
SAVE_ATTN=false

# VISIT_TYPE_LIST=("all")
# Conda 环境
CONDA_ENV="ToE_environment"

# ==============================
#   主循环
# ==============================
for CENSOR_RATE in "${CENSOR_RATE_LIST[@]}"; do
    for VISIT_TYPE in "${VISIT_TYPE_LIST[@]}"; do
      for MODEL in "${MODEL_LIST[@]}"; do
        for SEED in "${SEEDS[@]}"; do
          ATTN_FLAG=""
          if [ "$SAVE_ATTN" = true ]; then
              ATTN_FLAG="--save_attn"
          fi
          # 动态设置数据来源
          # Step 1: Generate simulated data with the current seed
          DATA_DIR="${PROJECT_ROOT}/data"
          # 如果你的模拟脚本生成的文件名就是 sim_${SOURCE}_${I_IDS}_${SEED}.csv：
          DATA_FILE="${DATA_DIR}/sim_${SOURCE}_${I_IDS}_${VISIT_TYPE}_${SEED}.csv"
    
            # if [[ -f "$DATA_FILE" ]]; then
            #     echo "➡️  Seed=$SEED 的模拟数据已存在：$DATA_FILE，跳过模拟步骤。"
            # else
          echo "🔄  生成模拟数据（seed=$SEED）..."
          cd "$PROJECT_ROOT"   # 或者：cd "$SCRIPT_DIR/.."
          python Simulations/data_simulation_toe.py \
              --I "$I_IDS" \
              --seed "$SEED" \
              --censor_rate "$CENSOR_RATE" \
              --visit_type "$VISIT_TYPE" \
              --opt "$OPT"
    
            # fi
          cd "$PROJECT_ROOT"  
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
            --opt "$OPT" \
            --censor "$CENSOR_RATE" \
            --visit_type "$VISIT_TYPE"
          popd >/dev/null
    
          echo "✅ Done: MODEL=$MODEL | SEED=$SEED"
          echo
          done
      done
    done
done
echo "🎉 All JM & ToE experiments finished!"
