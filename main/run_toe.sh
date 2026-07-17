#!/bin/bash
set -euo pipefail

# ==========================================
#   Automated Experiments: JM vs ToE
# ==========================================

# Resolve script directory and project root
SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
PROJECT_ROOT="$(realpath "$SCRIPT_DIR/..")"
echo "📂 PROJECT_ROOT = $PROJECT_ROOT"

# ==========================================
#   Global configuration
# ==========================================
# Random seeds used for repeated runs
SEEDS=($(seq 1 30))

# Model(s) to evaluate ToE and JM
MODEL_LIST=("JM")

# Data source used by JM_main.py
# Example: "ToE" means the simulated data are generated under the ToE setting ToE and JM
SOURCE="ToE"

# Number of simulated subjects
I_IDS=1000

# Number of longitudinal variables/features
D_LONG=3

# Number of baseline covariates/features
D_BASE=2

# Transformer hidden dimension
D_MODEL=32

# Number of attention heads
NHEAD=4

# Number of decoder layers For JM we change to 7
NUM_DECODER_LAYERS=7

# Number of training epochs
N_EPOCH=50

# Mini-batch size
BATCH_SIZE=32

# Number of prediction steps after landmark time
PRED_STEPS=6

# Data generation option / simulation setting
OPT="none"

# Censoring rates to evaluate 0.2, 0.4, 0.6
CENSOR_RATE_LIST=(0.2)

# Visit-time settings to evaluate, all, binomial, continuous
VISIT_TYPE_LIST=("all" "binomial" "continuous")

# Whether to save attention maps
SAVE_ATTN=false

# Conda environment name
CONDA_ENV="ToE_environment"

# ==========================================
#   Experiment loop
# ==========================================
for CENSOR_RATE in "${CENSOR_RATE_LIST[@]}"; do
    for VISIT_TYPE in "${VISIT_TYPE_LIST[@]}"; do
        for MODEL in "${MODEL_LIST[@]}"; do
            for SEED in "${SEEDS[@]}"; do

                ATTN_FLAG=""
                if [ "$SAVE_ATTN" = true ]; then
                    ATTN_FLAG="--save_attn"
                fi

                # Step 1: Generate simulated data for the current seed
                DATA_DIR="${PROJECT_ROOT}/data"
                DATA_FILE="${DATA_DIR}/sim_${SOURCE}_${I_IDS}_${VISIT_TYPE}_${SEED}.csv"

                # If you want to skip simulation when the file already exists,
                # uncomment the following block:
                #
                # if [[ -f "$DATA_FILE" ]]; then
                #     echo "➡️  Simulated data for seed=$SEED already exists: $DATA_FILE"
                #     echo "    Skipping data generation."
                # else

                echo "🔄  Generating simulated data (seed=$SEED)..."
                cd "$PROJECT_ROOT"
                python Simulations/data_simulation_toe.py \
                    --I "$I_IDS" \
                    --seed "$SEED" \
                    --censor_rate "$CENSOR_RATE" \
                    --visit_type "$VISIT_TYPE" \
                    --opt "$OPT"

                # fi

                # Step 2: Train/evaluate the model
                cd "$PROJECT_ROOT"
                echo "----------------------------------------"
                echo "🎯 Running experiment: MODEL=$MODEL | SOURCE=$SOURCE | SEED=$SEED"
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
                    --visit_type "$VISIT_TYPE" \
                    $ATTN_FLAG

                popd >/dev/null

                echo "✅ Finished: MODEL=$MODEL | SEED=$SEED"
                echo
            done
        done
    done
done

echo "🎉 All JM and ToE experiments have finished!"
