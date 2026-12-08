#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gres=gpu:2
#SBATCH --time=8:00:00
#SBATCH --account=cs-433
#SBATCH --output=/home/%u/results/sft_mixture/logs/train_base_%j.out
export NPROC=2 # Use two GPUs (match with sbatch argument)


#################
# Configuration #
#################
PRETRAIN_TAG="pretrain_base"
WANDB_RUN="${WANDB_RUN:-sft_mixture-$PRETRAIN_TAG}"

DATA_CONFIG="configs/data/pretraining_experiments/embedding_70_15_15.json"
PRETRAIN_MIXTURE="configs/mixtures/pretraining_experiments/70_15_15.json"

_data_name="$(basename "${DATA_CONFIG%.json}")"
_base="/scratch/izar/${USER}/pretraining_experiments"
export NANOCHAT_DATA_DIR="$_base/data/${_data_name}/nanochat"
export NANOCHAT_TOKENIZER_DIR="$_base/tokenizer/nanochat"
export NANOCHAT_BASE_DIR="$_base/runs/sft_mixture/nanochat"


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
# All the results are kept in the home dir
HOME_RESULTS="$HOME/results/sft_mixture"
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
# To have an overall 80:10:10 split, we get 2.4*10^17 FLOPs in pretraining
# C_pretrain = 6(N + 2ndT )D
# 2.950B token (2.4*10^17) / (6*(11.46*10^6 + 2*4*64*4*1024))
# 2.950B tokens / 256 sequences / 1024 tokens = 11253 iterations
rm -rf "$NANOCHAT_BASE_DIR/base_checkpoints/$PRETRAIN_TAG"
$LAUNCH scripts.base_train $SEP \
    --depth=4 --max-seq-len=1024 --window-pattern=L \
    --mixture="$PRETRAIN_MIXTURE" \
    --num-iterations=11253 \
    --device-batch-size=32 \
    --model-tag=$PRETRAIN_TAG --run=$WANDB_RUN


# 4. Evaluate pretrain
$LAUNCH scripts.evaluate $SEP --model base:$PRETRAIN_TAG --output "$(_unique "$HOME_RESULTS/evaluation/${PRETRAIN_TAG}.json")"

# 5. Base checkpoint to home
rsync -a "$NANOCHAT_BASE_DIR/base_checkpoints/$PRETRAIN_TAG/" "$(_unique "$HOME_RESULTS/base_checkpoints/$PRETRAIN_TAG")/"
