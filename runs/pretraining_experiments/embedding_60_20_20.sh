#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gres=gpu:2
#SBATCH --time=2:00:00
#SBATCH --account=cs-433
#SBATCH --output=/home/%u/results/pretraining_experiments/logs/embedding_60_20_20_%j.out
export NPROC=2 # Use two GPUs (match with sbatch argument)

TAG="embedding_60_20_20"
WANDB_RUN="${WANDB_RUN:-pretraining_experiments-$TAG}"

DATA_CONFIG="configs/data/pretraining_experiments/embedding_60_20_20.json"
PRETRAIN_MIXTURE="configs/mixtures/pretraining_experiments/60_20_20.json"

_data_name="$(basename "${DATA_CONFIG%.json}")"
_base="/scratch/izar/${USER}/pretraining_experiments"
export NANOCHAT_DATA_DIR="$_base/data/${_data_name}/nanochat"
export NANOCHAT_TOKENIZER_DIR="$_base/tokenizer/nanochat"
export NANOCHAT_BASE_DIR="$_base/runs/${TAG}/nanochat"

if [[ "$0" == *"/slurm_script" ]]; then _PROJ="$SLURM_SUBMIT_DIR"; else _PROJ="$(cd "$(dirname "$0")/../.." && pwd)"; fi
source "$_PROJ/runs/pretraining_experiments/template_sft_only.sh"
