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
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-pretraining_experiments}"  # tag of the base checkpoint
SFT_TAG="${SFT_TAG:-${TAG}_sft}"       # tag of the SFT checkpoint
# All the results are kept in the home dir
HOME_RESULTS="$HOME/results/pretraining_experiments"
mkdir -p "$HOME_RESULTS"/{base_checkpoints,chatsft_checkpoints,evaluation,logs,submissions}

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
    python -m scripts.prepare_data --config configs/data/baseline.json --only fineweb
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
    python -m scripts.prepare_data --config "$DATA_CONFIG"
    export NANOCHAT_BASE_DIR="$_ORIG_BASE"
    rsync -a "$_LOCAL_NANOCHAT/" "$NANOCHAT_DATA_DIR/"
fi

# Use symlink to include the data in the nanochat dir of the run
ln -sfn "$NANOCHAT_DATA_DIR/data" "$NANOCHAT_BASE_DIR/data"


# 3. Pretrain
# 3.48B tokens / 256 sequences / 1024 tokens = 13275 iterations
$LAUNCH scripts.base_train $SEP \
    --depth=4 --max-seq-len=1024 --window-pattern=L \
    --mixture="$PRETRAIN_MIXTURE" \
    --num-iterations=13275 \
    --device-batch-size=32 \
    --model-tag=$TAG --run=$WANDB_RUN
rsync -a "$NANOCHAT_BASE_DIR/base_checkpoints/$TAG/" "$HOME_RESULTS/base_checkpoints/$TAG/"


# 4. Evaluate pretrain
$LAUNCH scripts.evaluate $SEP --model base:$TAG --output "$HOME_RESULTS/evaluation/${TAG}.json"


# 5. SFT
# Baseline
#   d12
#   110M parameters
#   3.45 * 10^16 FLOP
#   0.0446B token (3,45*10^16)/(6*(110*10^6 + 2*12*64*12*1024)

# Small scale
#   d4
#   11.458M parameter
#   0.90 * 10^16 FLOP
#   0.0495B token (0.90*10^16)/(6*(11.458*10^6 + 2*12*64*12*1024))
#   -> scale factors of datasets by 1.11
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:4.44,mbpp:8.88,tinygsm:1.11,smoltalk:1.11" \
    --device-batch-size=32 \
    --val-every=0 --save-every=250 \
    --run=$WANDB_RUN
# Only copy over the latest SFT checkpoint
_SFT_CKPT_DIR="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$SFT_TAG"
_LAST_STEP=$(ls "$_SFT_CKPT_DIR"/model_*.pt | sort | tail -1 | grep -o '[0-9]*' | tail -1)
mkdir -p "$HOME_RESULTS/chatsft_checkpoints/$SFT_TAG"
rsync -a "$_SFT_CKPT_DIR"/model_${_LAST_STEP}.pt "$_SFT_CKPT_DIR"/meta_${_LAST_STEP}.json "$_SFT_CKPT_DIR"/optim_${_LAST_STEP}_rank0.pt "$HOME_RESULTS/chatsft_checkpoints/$SFT_TAG/"


# 6. Evaluate SFT
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output "$HOME_RESULTS/evaluation/${SFT_TAG}.json"


# 7.  Package like submission
python -m scripts.make_submission --model sft:$SFT_TAG --runner "$EXPERIMENT_SCRIPT" --out "$HOME_RESULTS/submissions/${TAG}"
