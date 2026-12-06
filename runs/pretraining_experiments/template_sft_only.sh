#!/bin/bash
# SFT-only template: starts from an existing pretraining checkpoint.
# Source this from an experiment script after setting:
#   SFT_MIXTURE      - mixture string for SFT
#   TAG              - tag of the existing pretraining checkpoint to start from
#
# Optional overrides (same defaults as template.sh):
#   SFT_TAG          - tag for the SFT output checkpoint (default: ${TAG}_sft)
#   NANOCHAT_BASE_DIR, NANOCHAT_DATA_DIR, NANOCHAT_TOKENIZER_DIR, NUM_WORKERS

###########################################
# Logistical stuff (copied from template) #
###########################################
set -e

: "${NANOCHAT_BASE_DIR:?NANOCHAT_BASE_DIR must be set}"
: "${NANOCHAT_DATA_DIR:?NANOCHAT_DATA_DIR must be set}"
: "${NANOCHAT_TOKENIZER_DIR:?NANOCHAT_TOKENIZER_DIR must be set}"
mkdir -p "$NANOCHAT_BASE_DIR" "$NANOCHAT_DATA_DIR" "$NANOCHAT_TOKENIZER_DIR"

export OMP_NUM_THREADS=1
NPROC="${NPROC:-1}"
NUM_WORKERS="${NUM_WORKERS:-$(nproc)}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:?TAG (pretraining checkpoint tag) must be set}"
SFT_TAG="${SFT_TAG:-${TAG}_sft}"
HOME_RESULTS="$HOME/results/pretraining_experiments"
mkdir -p "$HOME_RESULTS"/{base_checkpoints,chatsft_checkpoints,evaluation,logs,submissions}

_unique() { local p="$1" n=1; while [ -e "$p" ]; do p="${1}_${n}"; n=$((n+1)); done; printf '%s' "$p"; }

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
# 1. Symlink tokenizer and data so the run dir can find them (must already exist)
ln -sfn "$NANOCHAT_TOKENIZER_DIR/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"

# Ensure all SFT data sources in DATA_CONFIG are built (idempotent: skips already-built sources)
: "${DATA_CONFIG:?DATA_CONFIG (path to data config JSON) must be set}"
_ORIG_BASE="$NANOCHAT_BASE_DIR"
export NANOCHAT_BASE_DIR="$NANOCHAT_DATA_DIR"
python -m scripts.prepare_data_parallel --config "$DATA_CONFIG" --num-workers "$NUM_WORKERS"
export NANOCHAT_BASE_DIR="$_ORIG_BASE"

ln -sfn "$NANOCHAT_DATA_DIR/data" "$NANOCHAT_BASE_DIR/data"

# Verify the pretraining checkpoint exists before proceeding
if [ ! -d "$NANOCHAT_BASE_DIR/base_checkpoints/$TAG" ]; then
    echo "ERROR: pretraining checkpoint not found at $NANOCHAT_BASE_DIR/base_checkpoints/$TAG" >&2
    exit 1
fi


# 2. SFT
rm -rf "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$SFT_TAG"

$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:2.22,metamathqa:2.22,tinygsm:0.568,magicoder:1,mbpp:1,smoltalk:0.314" \
    --device-batch-size=32 \
    --val-every=0 \
    --run=$WANDB_RUN


# 3. Evaluate SFT
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output "$(_unique "$HOME_RESULTS/evaluation/${SFT_TAG}.json")"


# 4. Copy SFT checkpoint to home dir (/scratch only keeps data for 30 days)
rsync -a "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$SFT_TAG/" "$(_unique "$HOME_RESULTS/chatsft_checkpoints/$SFT_TAG")/"