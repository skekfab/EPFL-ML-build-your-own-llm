#!/bin/bash
# =============================================================================
# CS-433 compute-limited LLM project: final experiment runner script
# To finetune script behaviour, set the following variables:
#   NPROC=2
#   TAG=submission
#   WANDB_RUN=submission
# =============================================================================

###########################################
# Logistical stuff (copied from baseline) #
###########################################
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
PRETRAIN_TAG="${TAG:-submission}"
SFT_TAG="${SFT_TAG:-${PRETRAIN_TAG}_sft}"
mkdir -p "$NANOCHAT_BASE_DIR"

# Python environment (uv)
command -v uv &> /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh && source "$HOME/.local/bin/env"; }
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

################
# Our workflow #
################
# 1. Build the tokenizer
# We build the tokenizer before building our data, as we filter the data and the tokenizer must be built on unfiltered data
if [ -d "$NANOCHAT_BASE_DIR/tokenizer" ]; then
  echo "Reusing existing tokenizer"
else
  python -m scripts.prepare_data --config configs/data/baseline.json --only fineweb
  python -m scripts.tok_train
fi

# 2. Prepare data (human 60:20:20)
python -m scripts.prepare_data --config "configs/data/submission_data.json"

# 3. Run pretraining (60% FLOPs)
$LAUNCH scripts.base_train $SEP \
    --depth=10 --max-seq-len=1024 --window-pattern=L \
    --mixture="configs/mixtures/submission_mixture.json" \
    --num-iterations=6874 \
    --device-batch-size=32 \
    --batch-size 512 \
    --model-tag=$PRETRAIN_TAG --run=$WANDB_RUN

# 4. Evaluate pretraining
$LAUNCH scripts.evaluate $SEP --model base:$PRETRAIN_TAG --output results/${PRETRAIN_TAG}.json

# 5. Run SFT (25:25:25:25 mixture of tokens, 0.4*0.9 = 36% FLOPs)
# python -m runs.sft_mixture.mixture_calculator --total-tokens=1200000000 --tinygsm-share=25 --metamathqa-share=25 --magicoder-share=25 --smoltalk-share=25
# Note that the mixture calculator multiplies each factor with 2 and real limiting is done via the number of iterations
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$PRETRAIN_TAG --output-tag=$SFT_TAG \
    --mixture="tinygsm:3.6430385,metamathqa:11.3527592,magicoder:23.2701115,smoltalk:1.8271600" \
    --num-iterations=4125 \
    --batch-size 512 \
    --device-batch-size=32 \
    --val-every=0 \
    --val-max-problems=0 \
    --run=$WANDB_RUN

# 6. Evaluate SFT
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json

# 7. Package as submission (remember to fill in submission/data_card.json afterwards)
python -m scripts.make_submission --model sft:$SFT_TAG --runner runs/experiment.sh --out $TAG
