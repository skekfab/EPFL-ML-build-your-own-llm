#!/bin/bash
# =============================================================================
# CS-433 compute-limited LLM project: final experiment runner script
# To finetune script behaviour, set the following variables:
#   NPROC=2
#   TAG=d12
#   WANDB_RUN=d12
# =============================================================================

###########################################
# Logistical stuff (copied from baseline) #
###########################################
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
PRETRAIN_TAG="${TAG:-d12}"
SFT_TAG="${SFT_TAG:-${PRETRAIN_TAG}_sft}"
RL_TAG="${RL_TAG:-${PRETRAIN_TAG}_rl}"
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

if [ -d "$NANOCHAT_BASE_DIR/base_checkpoints/$PRETRAIN_TAG" ]; then
  echo "Reusing pretraining checkpoint, not starting from scratch"
else
  # 3. Run pretraining (60% FLOPs)
  $LAUNCH scripts.base_train $SEP \
      --depth=12 --max-seq-len=1024 --window-pattern=L \
      --mixture="configs/mixtures/submission_mixture.json" \
      --num-iterations=4436 \
      --device-batch-size=32 \
      --batch-size 512 \
      --model-tag=$PRETRAIN_TAG --run=$WANDB_RUN

  # 4. Evaluate pretraining
  $LAUNCH scripts.evaluate $SEP --model base:$PRETRAIN_TAG --output results/${PRETRAIN_TAG}.json
fi

if [ -d "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$SFT_TAG" ]; then
  echo "Reusing SFT checkpoint, not starting from scratch"
else
  # 5. Run SFT (25:25:25:25 mixture of tokens, 0.4*0.9 = 36% FLOPs)
  $LAUNCH scripts.chat_sft $SEP \
      --model-tag=$PRETRAIN_TAG --output-tag=$SFT_TAG \
      --mixture="tinygsm:2.8997578,metamathqa:9.0364819,magicoder:18.5223643,smoltalk:1.4543687" \
      --num-iterations=2662 \
      --batch-size 512 \
      --device-batch-size=32 \
      --val-every=500 \
      --val-max-problems=0 \
      --run=$WANDB_RUN

  # 6. Evaluate SFT
  $LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json
fi

# 7. Run RL
python -m scripts.prepare_data --rl
$LAUNCH scripts.chat_rl $SEP \
    --model-tag=$SFT_TAG --output-tag=$RL_TAG \
    --math-tokens=34459654 \
    --code-tokens=80405861 \
    --save-every=0 \
    --run=$WANDB_RUN

# 8. Evaluate RL
$LAUNCH scripts.evaluate $SEP --model rl:$RL_TAG --output results/${RL_TAG}.json

# 9. Package as submission (remember to fill in submission/data_card.json afterwards)
python -m scripts.make_submission --model rl:$RL_TAG --runner runs/d12.sh --out submission_d12
