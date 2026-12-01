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
# 1. Load all data
# Build the data on local NVMe (/tmp) to avoid long access times and then copy over to /scratch once finished
_PERSISTENT_NANOCHAT="$NANOCHAT_BASE_DIR"
if [ -d "$_PERSISTENT_NANOCHAT/data" ]; then
    echo "Data already built, reusing $NANOCHAT_BASE_DIR"
else
    _LOCAL_NANOCHAT="/tmp/${SLURM_JOB_ID:-$$}/nanochat"
    export NANOCHAT_BASE_DIR="$_LOCAL_NANOCHAT"
    python -m scripts.prepare_data --config "$DATA_CONFIG"
    rsync -a "$_LOCAL_NANOCHAT/" "$_PERSISTENT_NANOCHAT/"
    export NANOCHAT_BASE_DIR="$_PERSISTENT_NANOCHAT"
fi

# 2. Train tokenizer
# tok_train requires fineweb built with {"registry": "fineweb", "num_shards": 4}
# (configs/data/baseline.json), which may differ from the experiment's fineweb spec.
# Build it once in a shared sibling directory and copy the result to each experiment.
_TOK_NANOCHAT="${TOKENIZER_NANOCHAT:-$(dirname "$NANOCHAT_BASE_DIR")/tok}"
if [ ! -d "$NANOCHAT_BASE_DIR/tokenizer" ]; then
    if [ ! -d "$_TOK_NANOCHAT/tokenizer" ]; then
        _SAVE_NANOCHAT="$NANOCHAT_BASE_DIR"
        _TOK_LOCAL="/tmp/${SLURM_JOB_ID:-$$}/tok"
        export NANOCHAT_BASE_DIR="$_TOK_LOCAL"
        python -m scripts.prepare_data --config configs/data/baseline.json --only fineweb
        python -m scripts.tok_train
        rsync -a "$_TOK_LOCAL/" "$_TOK_NANOCHAT/"
        export NANOCHAT_BASE_DIR="$_SAVE_NANOCHAT"
    fi
    cp -r "$_TOK_NANOCHAT/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
fi

# 3. Pretrain
# 3.48B tokens / 256 sequences / 1024 tokens = 13275 iterations
$LAUNCH scripts.base_train $SEP \
    --depth=4 --max-seq-len=1024 --window-pattern=L \
    --mixture="$PRETRAIN_MIXTURE" \
    --num-iterations=13275 \
    --device-batch-size=32 \
    --model-tag=$TAG --run=$WANDB_RUN

# 4. SFT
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
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

##############
# Evaluation #
##############
# Evaluate on validation suite
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json

# Package like submission
python -m scripts.make_submission --model sft:$SFT_TAG --runner "$EXPERIMENT_SCRIPT" --out submission_${TAG}
