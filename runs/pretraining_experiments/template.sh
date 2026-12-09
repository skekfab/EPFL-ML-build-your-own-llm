#!/bin/bash
# Generic script for pretraining experiments
# Source this from an experiment script after setting:
#   DATA_CONFIG      - path to data preparation config JSON
#   PRETRAIN_MIXTURE - path to or string for pretraining mixture
#   SFT_MIXTURE      - mixture string for SFT
#   NUM_ITERATIONS   - number of pretraining iterations

###########################################
# Logistical stuff (copied from baseline) #
###########################################
set -e

# Asser the required directories are provided
: "${NANOCHAT_BASE_DIR:?NANOCHAT_BASE_DIR must be set}"
: "${NANOCHAT_DATA_DIR:?NANOCHAT_DATA_DIR must be set}"
: "${NANOCHAT_TOKENIZER_DIR:?NANOCHAT_TOKENIZER_DIR must be set}"
mkdir -p "$NANOCHAT_BASE_DIR" "$NANOCHAT_DATA_DIR" "$NANOCHAT_TOKENIZER_DIR"

export OMP_NUM_THREADS=1
NPROC="${NPROC:-1}"
NUM_WORKERS="${NUM_WORKERS:-$(nproc)}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-pretraining_experiments}"  # tag of the base checkpoint
SFT_TAG="${SFT_TAG:-${TAG}_sft}"       # tag of the SFT checkpoint
# All the results are kept in the home dir
HOME_RESULTS="$HOME/results/pretraining_experiments"
mkdir -p "$HOME_RESULTS"/{base_checkpoints,chatsft_checkpoints,evaluation,logs}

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
if [ -d "$NANOCHAT_DATA_DIR/data" ]; then
    echo "Data already built, reusing $NANOCHAT_DATA_DIR"
else
    _LOCAL_NANOCHAT="/tmp/${SLURM_JOB_ID:-$$}/nanochat"
    _ORIG_BASE="$NANOCHAT_BASE_DIR"
    export NANOCHAT_BASE_DIR="$_LOCAL_NANOCHAT"
    python -m scripts.prepare_data_parallel --config "$DATA_CONFIG" --num-workers "$NUM_WORKERS"
    export NANOCHAT_BASE_DIR="$_ORIG_BASE"
    rsync -a "$_LOCAL_NANOCHAT/" "$NANOCHAT_DATA_DIR/"
fi

# Use symlink to include the data in the nanochat dir of the run
ln -sfn "$NANOCHAT_DATA_DIR/data" "$NANOCHAT_BASE_DIR/data"


# 3. Pretrain
# 3.48B tokens / 256 sequences / 1024 tokens = 13275 iterations
rm -rf "$NANOCHAT_BASE_DIR/base_checkpoints/$TAG"
$LAUNCH scripts.base_train $SEP \
    --depth=4 --max-seq-len=1024 --window-pattern=L \
    --mixture="$PRETRAIN_MIXTURE" \
    --num-iterations=13275 \
    --device-batch-size=32 \
    --model-tag=$TAG --run=$WANDB_RUN


# 4. Evaluate pretrain
$LAUNCH scripts.evaluate $SEP --model base:$TAG --output "$(_unique "$HOME_RESULTS/evaluation/${TAG}.json")"


# 5. SFT
# Small scale
#   d4
#   11.458M parameter
#   2.94 * 10^16  FLOP (So we have a 90:10 split between pretrain and SFT)
#   0.361B token (2.94*10^16)/(6*(11.458*10^6 + 2*4*64*4*1024))

# Available SFT datasets SFT
#   gsm8k         1.3M tokens     math (validation)         RL
#   metamathqa   52.9M tokens     math
#   tinygsm     164.7M tokens     code (LLM-generated)      RL
#   magicoder    26.6M tokens     code
#   mbpp          0.1M tokens     code (validation)         RL
#   smoltalk    382.1M tokens     generic chat

# Distribution
#   33/33/33 of math/code/generic
#   -> 120M tokens per subject
#   Math: repeat gsm8k and metamathqa for the same number of epochs
#     -> 2.22 gsm8k, 2.22 metamathqa
#   Code: mbpp and magiccoder complete, fill with tinygsm
#     -> 1 mbpp, 1 magiccoder, 0.568 tinygsm
#   Generic chat: truncate
#     -> 0.314 epochs

rm -rf "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$SFT_TAG"
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:2.22,metamathqa:2.22,tinygsm:0.568,magicoder:1,mbpp:1,smoltalk:0.314" \
    --device-batch-size=32 \
    --val-every=0 \
    --run=$WANDB_RUN

# 6. Evaluate SFT
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output "$(_unique "$HOME_RESULTS/evaluation/${SFT_TAG}.json")"


# 7. Copy model checkpoints to home dir (/scratch only keeps data for 30 days)
rsync -a "$NANOCHAT_BASE_DIR/base_checkpoints/$TAG/" "$(_unique "$HOME_RESULTS/base_checkpoints/$TAG")/"
rsync -a "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$SFT_TAG/" "$(_unique "$HOME_RESULTS/chatsft_checkpoints/$SFT_TAG")/"
