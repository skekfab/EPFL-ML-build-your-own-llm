#!/bin/bash

#################
# Configuration #
#################

# Expected arguments
: "${CODE_SHARE:?CODE_SHARE must be set}"
: "${MATH_SHARE:?MATH_SHARE must be set}"

# Ensure code and math share sum to 100
if [ $(( CODE_SHARE + MATH_SHARE )) -ne 100 ]; then
    echo "ERROR: CODE_SHARE ($CODE_SHARE) + MATH_SHARE ($MATH_SHARE) must equal 100" >&2
    exit 1
fi

PRETRAIN_SFT_TAG="pretrain_sft_base"
RL_TAG="rl_${CODE_SHARE}_${MATH_SHARE}"
WANDB_RUN="${WANDB_RUN:-rl_mixture-$RL_TAG}"

# Define directories
export NANOCHAT_DATA_DIR="/scratch/${USER}/data/rl"
export NANOCHAT_TOKENIZER_DIR="/scratch/${USER}/tokenizer"
export NANOCHAT_BASE_DIR="/scratch/${USER}/runs/rl_mixture"
mkdir -p "$NANOCHAT_BASE_DIR" "$NANOCHAT_DATA_DIR" "$NANOCHAT_TOKENIZER_DIR"

# Calculated via plan_budget.py
RL_TOKEN=178000000 # giving us ~0.3*10^18 FLOPs


###########################################
# Logistical stuff (copied from baseline) #
###########################################
set -e

export OMP_NUM_THREADS=1
NPROC="${NPROC:-1}"
NUM_WORKERS="${NUM_WORKERS:-$(nproc)}"
WANDB_RUN="${WANDB_RUN:-dummy}"
# All the results are kept in the home dir
HOME_RESULTS="$HOME/results/rl_mixture"
mkdir -p "$HOME_RESULTS"/{evaluation,logs}

# Returns a unique path by appending _1, _2, ... if the path already exists.
_unique() { local p="$1" n=1; while [ -e "$p" ]; do p="${1}_${n}"; n=$((n+1)); done; printf '%s' "$p"; }

# Python environment (uv)
command -v uv &> /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh && source "$HOME/.local/bin/env"; }
[ -d ".venv" ] || uv venv
if [[ "$(uname)" == "Darwin" ]]; then
    uv sync
else
    uv sync --extra gpu
fi
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi


################
# Our workflow #
################
# Verify the SFT checkpoint exists before proceeding
if [ ! -d "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$PRETRAIN_SFT_TAG" ]; then
    echo "ERROR: SFT checkpoint not found at $NANOCHAT_BASE_DIR/base_checkpoints/$PRETRAIN_SFT_TAG" >&2
    exit 1
fi

# Symlink tokenizer (already exists from pretraining experiment runs)
ln -sfn "$NANOCHAT_TOKENIZER_DIR/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"

# Ensure all RL data sources are built (idempotent: skips already-built sources)
_ORIG_BASE="$NANOCHAT_BASE_DIR"
export NANOCHAT_BASE_DIR="$NANOCHAT_DATA_DIR"
python -m scripts.prepare_data --rl
export NANOCHAT_BASE_DIR="$_ORIG_BASE"
ln -sfn "$NANOCHAT_DATA_DIR/data" "$NANOCHAT_BASE_DIR/data"


# Perform RL
rm -rf "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$RL_TAG"
CODE_TOKEN=$(( RL_TOKEN * CODE_SHARE / 100 ))
MATH_TOKEN=$(( RL_TOKEN * MATH_SHARE / 100 ))
$LAUNCH scripts.chat_rl $SEP \
    --model-tag=$PRETRAIN_SFT_TAG --output-tag=$RL_TAG \
    --code-tokens=$CODE_TOKEN \
    --math-tokens=$MATH_TOKEN \
    --save-every=500 \
    --run=$WANDB_RUN

# 4. Evaluate RL
$LAUNCH scripts.evaluate $SEP --model rl:$RL_TAG --output "$(_unique "$HOME_RESULTS/evaluation/${RL_TAG}.json")"
