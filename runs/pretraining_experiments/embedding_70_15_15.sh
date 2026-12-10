#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gres=gpu:2
#SBATCH --time=6:00:00
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --output=/home/%u/results/pretraining_experiments/logs/embedding_70_15_15_%j.out
export NPROC=2 # Use two GPUs (match with sbatch argument)

PRETRAIN_TAG="embedding_70_15_15"
WANDB_RUN="${WANDB_RUN:-pretraining_experiments-$PRETRAIN_TAG}"

DATA_CONFIG="configs/data/pretraining_experiments/embedding_70_15_15.json"
PRETRAIN_MIXTURE="configs/mixtures/pretraining_experiments/70_15_15.json"

if [[ "$0" == *"/slurm_script" ]]; then _PROJ="$SLURM_SUBMIT_DIR"; else _PROJ="$(cd "$(dirname "$0")/../.." && pwd)"; fi
source "$_PROJ/runs/pretraining_experiments/template_d10.sh"
