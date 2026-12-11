#!/bin/bash
###########################################
# Logistical stuff (copied from baseline) #
###########################################
set -e

# Asser the required directories are provided
: "${PRETRAIN_TAG:?PRETRAIN_TAG must be set}"
: "${WANDB_RUN:?WANDB_RUN must be set}"
: "${DATA_CONFIG:?DATA_CONFIG must be set}"
: "${PRETRAIN_MIXTURE:?PRETRAIN_MIXTURE must be set}"

# Define directories
_data_name="$(basename "${DATA_CONFIG%.json}")"
export NANOCHAT_DATA_DIR="/scratch/$USER/data/${_data_name}"
export NANOCHAT_TOKENIZER_DIR="/scratch/$USER/tokenizer"
export NANOCHAT_BASE_DIR="/scratch/$USER/runs/pretraining_experiments/${PRETRAIN_TAG}/"
mkdir -p "$NANOCHAT_BASE_DIR" "$NANOCHAT_DATA_DIR" "$NANOCHAT_TOKENIZER_DIR"

export OMP_NUM_THREADS=1
NPROC="${NPROC:-1}"
NUM_WORKERS="${NUM_WORKERS:-$(nproc)}"
SFT_TAG="${SFT_TAG:-${PRETRAIN_TAG}_sft}"
SKIP_PRETRAIN="${SKIP_PRETRAIN:-true}"
# All the results are kept in the home dir
HOME_RESULTS="$HOME/results/pretraining_experiments"
mkdir -p "$HOME_RESULTS"/{,evaluation,logs,submissions}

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
    # Symlink tokenizer, as the SFT dataset filter needs it
    ln -sfn "$NANOCHAT_TOKENIZER_DIR/tokenizer" "$NANOCHAT_DATA_DIR/tokenizer"
    _LOCAL_NANOCHAT="/tmp/${SLURM_JOB_ID:-$$}/nanochat"
    _ORIG_BASE="$NANOCHAT_BASE_DIR"
    export NANOCHAT_BASE_DIR="$_LOCAL_NANOCHAT"
    python -m scripts.prepare_data --config "$DATA_CONFIG" --num-workers "$NUM_WORKERS"
    export NANOCHAT_BASE_DIR="$_ORIG_BASE"
    rsync -a "$_LOCAL_NANOCHAT/" "$NANOCHAT_DATA_DIR/"
fi

# Ensure data was acutally built in the newest version (e.g. SFT change)
_ORIG_BASE="$NANOCHAT_BASE_DIR"
export NANOCHAT_BASE_DIR="$NANOCHAT_DATA_DIR"
python -m scripts.prepare_data --config "$DATA_CONFIG" --num-workers "$NUM_WORKERS"
export NANOCHAT_BASE_DIR="$_ORIG_BASE"

# Use symlink to include the data in the nanochat dir of the run
ln -sfn "$NANOCHAT_DATA_DIR/data" "$NANOCHAT_BASE_DIR/data"


# 3. Pretrain
if [ "$SKIP_PRETRAIN" != "true" ]; then
    rm -rf "$NANOCHAT_BASE_DIR/base_checkpoints/$PRETRAIN_TAG"

    # python -m scripts.plan_budget --plan configs/plans/d10.json
    $LAUNCH scripts.base_train $SEP \
        --depth=10 --max-seq-len=1024 --window-pattern=L \
        --mixture="$PRETRAIN_MIXTURE" \
        --num-iterations=9166 \
        --device-batch-size=32 \
        --batch-size 512 \
        --model-tag=$PRETRAIN_TAG --run=$WANDB_RUN


    # 4. Evaluate pretrain
    $LAUNCH scripts.evaluate $SEP --model base:$PRETRAIN_TAG --output "$(_unique "$HOME_RESULTS/evaluation/${PRETRAIN_TAG}.json")"
fi

# 5. SFT
rm -rf "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$SFT_TAG"


# Available SFT datasets
#   For now, we decided to only consider the SFT datasets, which cannot / are not used in RL.
#   Note that for SFT, we decided to exclude examples larger than 1024 token, as the training truncates there.
#   This leaves us with metamathqa, magicoder, and smoltalk.
#   For now we want to have a 33:33:33 ratio for SFT

# Distribution
#    7.57764 epochs metamathqa   200246576/52851918 * 2
#   18.27644 epochs magicoder    200246576/21913080 * 2
#    3.08834 epochs smoltalk     200246576/129678710 * 2

# Distribution of 600,739,727 tokens
# tinygsm:   571,710,886   --> 600,739,727 / 571,710,886 =  1.0507753861  --> *2 =  2.10155
# metamathqa: 52,851,918   --> 600,739,727 /  52,850,588 = 11.3667557871  --> *2 = 22.73351
# magicoder:  21,913,080   --> 600,739,727 /  25,784,148 = 23.2988007593  --> *2 = 46.59760
# smoltalk:  129,678,710   --> 600,739,727 / 328,378,468 =  1.8294126611  --> *2 =  3.65882

$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$PRETRAIN_TAG --output-tag=$SFT_TAG \
    --mixture="tinygsm:3.65882,metamathqa:22.73351,magicoder:46.59760,smoltalk:3.65882" \
    --num-iterations=1146 \
    --batch-size 512 \
    --device-batch-size=32 \
    --val-every=0 \
    --run=$WANDB_RUN

# 6. Evaluate SFT
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output "$(_unique "$HOME_RESULTS/evaluation/${SFT_TAG}.json")"
