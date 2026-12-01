#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --account=cs-433
#SBATCH --output=../runs/pretraining_experiments/plain_60_20_20_%j.out

EXPERIMENT_SCRIPT="$(realpath "$0")"
DATA_CONFIG="configs/data/pretraining_experiments/plain.json"
PRETRAIN_MIXTURE="configs/mixtures/pretraining_experiments/60_20_20.json"

WANDB_RUN="${WANDB_RUN:-pretraining_experiments-plain_60_20_20}"
# Use one directory for each data config to avoid re-building all the time
export NANOCHAT_BASE_DIR="/scratch/izar/${USER}/pretraining_experiments/plain/nanochat"

if [[ "$0" == *"/slurm_script" ]]; then _PROJ="$SLURM_SUBMIT_DIR"; else _PROJ="$(cd "$(dirname "$0")/../.." && pwd)"; fi
source "$_PROJ/runs/pretraining_experiments/template.sh"
