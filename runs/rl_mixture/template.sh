#!/bin/bash

#################
# Configuration #
#################

# Expected arguments
: "${RL_TOKEN:?RL_TOKEN must be set}"
: "${CODE_SHARE:?CODE_SHARE must be set}"
: "${MATH_SHARE:?MATH_SHARE must be set}"

: "${PRETRAIN_SFT_TAG:?PRETRAIN_SFT_TAG must be set}"
: "${RL_TAG:?RL_TAG must be set}"

: "${NANOCHAT_DATA_DIR:?NANOCHAT_DATA_DIR must be set}"
: "${NANOCHAT_TOKENIZER_DIR:?NANOCHAT_TOKENIZER_DIR must be set}"
: "${NANOCHAT_BASE_DIR:?NANOCHAT_BASE_DIR must be set}"

WANDB_RUN="${WANDB_RUN:-rl_mixture-$RL_TAG}"
mkdir -p "$NANOCHAT_BASE_DIR" "$NANOCHAT_DATA_DIR" "$NANOCHAT_TOKENIZER_DIR"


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
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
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
# 1. Train tokenizer
# If the tokenizer does not yet exist, build locally and copy over
if [ -d "$NANOCHAT_TOKENIZER_DIR/tokenizer" ]; then
    echo "Tokenizer already built, reusing $NANOCHAT_TOKENIZER_DIR"
else
    _ORIG_BASE="$NANOCHAT_BASE_DIR"
    _TOK_LOCAL="/tmp/${SLURM_JOB_ID:-$$}/tok"
    export NANOCHAT_BASE_DIR="$_TOK_LOCAL"
    python -m scripts.prepare_data_parallel --config configs/data/baseline.json --only fineweb --num-workers "$NUM_WORKERS"
    python -m scripts.tok_train
    export NANOCHAT_BASE_DIR="$_ORIG_BASE"
    rsync -a "$_TOK_LOCAL/" "$NANOCHAT_TOKENIZER_DIR/"
fi

# Use symlink to include the tokenizer in the nanochat dir of the run
ln -sfn "$NANOCHAT_TOKENIZER_DIR/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"


# 2. Load all data
# If the data does not yet exist, build on local NVMe (/tmp) to avoid long access times and then copy over
if [ -d "$NANOCHAT_DATA_DIR/data/rl" ]; then
    echo "Data already built, reusing $NANOCHAT_DATA_DIR"
else
    _LOCAL_NANOCHAT="/tmp/${SLURM_JOB_ID:-$$}/nanochat"
    _ORIG_BASE="$NANOCHAT_BASE_DIR"
    export NANOCHAT_BASE_DIR="$_LOCAL_NANOCHAT"
    python -m scripts.prepare_data_parallel --rl
    export NANOCHAT_BASE_DIR="$_ORIG_BASE"
    rsync -a "$_LOCAL_NANOCHAT/" "$NANOCHAT_DATA_DIR/"
fi

# Use symlink to include the data in the nanochat dir of the run
ln -sfn "$NANOCHAT_DATA_DIR/data" "$NANOCHAT_BASE_DIR/data"


# 3. RL
if [ ! -d "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$PRETRAIN_SFT_TAG" ]; then
    echo "ERROR: SFT checkpoint not found at $NANOCHAT_BASE_DIR/chatsft_checkpoints/$PRETRAIN_SFT_TAG" >&2
    exit 1
fi
rm -rf "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$RL_TAG"
CODE_TOKEN=$(( RL_TOKEN * CODE_SHARE / 100 ))
MATH_TOKEN=$(( RL_TOKEN * MATH_SHARE / 100 ))
$LAUNCH scripts.chat_rl $SEP \
    --model-tag=$PRETRAIN_SFT_TAG --output-tag=$RL_TAG \
    --code-tokens=$CODE_TOKEN \
    --math-tokens=$MATH_TOKEN \
    --run=$WANDB_RUN

# 4. Evaluate RL
$LAUNCH scripts.evaluate $SEP --model rl:$RL_TAG --output "$(_unique "$HOME_RESULTS/evaluation/${RL_TAG}.json")"
