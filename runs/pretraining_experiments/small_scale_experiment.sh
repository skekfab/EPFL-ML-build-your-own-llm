#!/bin/bash
###########################################
# Logistical stuff (copied from baseline) #
###########################################
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-d12_baseline}"            # tag of the base checkpoint
SFT_TAG="${SFT_TAG:-$TAG}"             # tag of the SFT checkpoint
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"     # set to 1 to reuse an existing base checkpoint $TAG (data, tokenizer, pretraining skipped)
mkdir -p "$NANOCHAT_BASE_DIR"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi


################
# Our workflow #
################
# 1. Load all data
python -m scripts.prepare_data --config configs/data/all_available_data.json

# 2. Train tokenizer
python -m scripts.tok_train

# 3. Pretrain
# 3.48B tokens / 32 batch size = 108.750 iterations
$LAUNCH scripts.base_train $SEP \
    --depth=4 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/pretraining_experiments/baseline_50_25_25.json \
    --num-iterations=108750 \
    --device-batch-size=32 \
    --model-tag=$TAG --run=$WANDB_RUN

# 4. SFT
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:1,mbpp:2,tinygsm:0.25,smoltalk:0.25" \
    --device-batch-size=32 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

##############
# Evaluation #
##############
# Evaluate on validation suite
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json

# Package like submission
python -m scripts.make_submission --model sft:$SFT_TAG --runner runs/pretraining_experiments/small_scale_experiment.sh --out submission_baseline
