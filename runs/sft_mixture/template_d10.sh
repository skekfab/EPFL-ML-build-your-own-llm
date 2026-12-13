#!/bin/bash
# SFT-only template: starts from an existing pretraining checkpoint.
# Source this from an experiment script after setting:
#   PRETRAIN_TAG         - tag of the existing pretraining checkpoint to start from
#   SFT_TAG              - tag for the SFT output checkpoint
#   WANDB_RUN            - wandb run name
#
# Either provide a precomputed mixture directly:
#   MIXTURE              - e.g. "tinygsm:4,metamathqa:2,magicoder:2,smoltalk:4"
#
# Or provide per-dataset shares (used to compute MIXTURE via mixture_calculator):
#   TINYGSM_SHARE        - share of tinygsm in percent (e.g. 25)
#   METAMATHQA_SHARE     - share of metamathqa in percent (e.g. 33.33)
#   MAGICODER_SHARE      - share of magicoder in percent
#   SMOLTALK_SHARE       - share of smoltalk in percent
#
# Optional overrides:
#   NANOCHAT_BASE_DIR, NANOCHAT_DATA_DIR, NANOCHAT_TOKENIZER_DIR, NUM_WORKERS

###########################################
# Logistical stuff (copied from template) #
###########################################
set -e

: "${PRETRAIN_TAG:?PRETRAIN_TAG must be set}"
: "${SFT_TAG:?SFT_TAG must be set}"
: "${WANDB_RUN:?WANDB_RUN must be set}"

if [ -z "${MIXTURE:-}" ]; then
    : "${TINYGSM_SHARE:?TINYGSM_SHARE must be set (or provide MIXTURE directly)}"
    : "${METAMATHQA_SHARE:?METAMATHQA_SHARE must be set (or provide MIXTURE directly)}"
    : "${MAGICODER_SHARE:?MAGICODER_SHARE must be set (or provide MIXTURE directly)}"
    : "${SMOLTALK_SHARE:?SMOLTALK_SHARE must be set (or provide MIXTURE directly)}"
fi

SFT_TOKEN=1000000000 # Just a rough estimate, FLOP limiting happens via the num-iterations parameter

# Define directories
DATA_CONFIG="configs/data/sft_mixture/sft_data.json"
_data_name="$(basename "${DATA_CONFIG%.json}")"
export NANOCHAT_DATA_DIR="/scratch/${USER}/data/${_data_name}"
export NANOCHAT_TOKENIZER_DIR="/scratch/${USER}/tokenizer"
export NANOCHAT_BASE_DIR="/scratch/${USER}/runs/sft_mixture"
mkdir -p "$NANOCHAT_BASE_DIR" "$NANOCHAT_DATA_DIR" "$NANOCHAT_TOKENIZER_DIR"

export OMP_NUM_THREADS=1
NPROC="${NPROC:-1}"
NUM_WORKERS="${NUM_WORKERS:-$(nproc)}"
WANDB_RUN="${WANDB_RUN:-dummy}"
HOME_RESULTS="$HOME/results/sft_mixture"
mkdir -p "$HOME_RESULTS"/{evaluation,logs}

_unique() { local p="$1" n=1; while [ -e "$p" ]; do p="${1}_${n}"; n=$((n+1)); done; printf '%s' "$p"; }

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
# Verify the pretraining checkpoint exists before proceeding
if [ ! -d "$NANOCHAT_BASE_DIR/base_checkpoints/$PRETRAIN_TAG" ]; then
    echo "ERROR: pretraining checkpoint not found at $NANOCHAT_BASE_DIR/base_checkpoints/$PRETRAIN_TAG" >&2
    exit 1
fi

# Symlink tokenizer (already exists from pretraining experiment runs)
ln -sfn "$NANOCHAT_TOKENIZER_DIR/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"

# Ensure all SFT data sources in DATA_CONFIG are built (idempotent: skips already-built sources)
_ORIG_BASE="$NANOCHAT_BASE_DIR"
export NANOCHAT_BASE_DIR="$NANOCHAT_DATA_DIR"
python -m scripts.prepare_data --config "$DATA_CONFIG"
export NANOCHAT_BASE_DIR="$_ORIG_BASE"

ln -sfn "$NANOCHAT_DATA_DIR/data" "$NANOCHAT_BASE_DIR/data"


# 2. SFT
rm -rf "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$SFT_TAG"
if [ -z "${MIXTURE:-}" ]; then
    MIXTURE=$(python3 -m runs.sft_mixture.mixture_calculator --total-tokens $SFT_TOKEN --tinygsm-share $TINYGSM_SHARE --metamathqa-share $METAMATHQA_SHARE --magicoder-share $MAGICODER_SHARE --smoltalk-share $SMOLTALK_SHARE)
fi
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$PRETRAIN_TAG --output-tag=$SFT_TAG \
    --mixture=$MIXTURE \
    --num-iterations=1833 \
    --batch-size 512 \
    --device-batch-size=32 \
    --val-every=0 \
    --val-max-problems= 0 \
    --run=$WANDB_RUN


# 3. Evaluate SFT
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output "$(_unique "$HOME_RESULTS/evaluation/${SFT_TAG}.json")"
