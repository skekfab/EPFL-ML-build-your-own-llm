#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gres=gpu:2
#SBATCH --time=10:00:00
#SBATCH --account=cs-433
#SBATCH --output=/home/%u/results/flop_allocation/logs/pretrain_${PRETRAIN_SHARE}_%j.out
export NPROC=2 # Use two GPUs (match with sbatch argument)

#################
# Configuration #
#################

# Expected arguments
: "${PRETRAIN_SHARE:?PRETRAIN_SHARE must be set}"

PRETRAIN_TAG="pretrain_${PRETRAIN_SHARE}"
WANDB_RUN="${WANDB_RUN:-flop_allocation-$PRETRAIN_TAG}"
TOTAL_FLOPS="3e18"

DATA_CONFIG="configs/data/pretraining_experiments/human_60_20_20.json"
PRETRAIN_MIXTURE="configs/mixtures/pretraining_experiments/60_20_20.json"

_data_name="$(basename "${DATA_CONFIG%.json}")"
export NANOCHAT_DATA_DIR="/scratch/${USER}/data/${_data_name}"
export NANOCHAT_TOKENIZER_DIR="/scratch/${USER}/tokenizer"
export NANOCHAT_BASE_DIR="/scratch/${USER}/runs/flop_allocation/${PRETRAIN_TAG}"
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
HOME_RESULTS="$HOME/results/flop_allocation"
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
# Symlink tokenizer (already exists from pretraining experiment runs)
ln -sfn "$NANOCHAT_TOKENIZER_DIR/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"

# Ensure all SFT data sources in DATA_CONFIG are built (idempotent: skips already-built sources)
_ORIG_BASE="$NANOCHAT_BASE_DIR"
export NANOCHAT_BASE_DIR="$NANOCHAT_DATA_DIR"
python -m scripts.prepare_data --config "$DATA_CONFIG"
export NANOCHAT_BASE_DIR="$_ORIG_BASE"

ln -sfn "$NANOCHAT_DATA_DIR/data" "$NANOCHAT_BASE_DIR/data"


# Pretrain
rm -rf "$NANOCHAT_BASE_DIR/base_checkpoints/$PRETRAIN_TAG"
NUM_ITERATIONS=$(python3 -m runs.flop_allocation.flop_calculator pretrain --total-flops $TOTAL_FLOPS --pretrain-share $PRETRAIN_SHARE)
$LAUNCH scripts.base_train $SEP \
    --depth=10 --max-seq-len=1024 --window-pattern=L \
    --mixture="$PRETRAIN_MIXTURE" \
    --num-iterations=$NUM_ITERATIONS \
    --batch-size=512 \
    --device-batch-size=32 \
    --model-tag=$PRETRAIN_TAG --run=$WANDB_RUN


# 4. Evaluate pretrain
$LAUNCH scripts.evaluate $SEP --model base:$PRETRAIN_TAG --output "$(_unique "$HOME_RESULTS/evaluation/${PRETRAIN_TAG}.json")"
