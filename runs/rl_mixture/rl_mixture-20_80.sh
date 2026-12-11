#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gres=gpu:2
#SBATCH --time=10:00:00
#SBATCH --account=cs-433
#SBATCH --output=/home/%u/results/rl_mixture/logs/rl_20_80_%j.out
export NPROC=2 # Use two GPUs (match with sbatch argument)

CODE_SHARE=20
MATH_SHARE=80

PRETRAIN_SFT_TAG="pretrain_sft_base"
RL_TAG="rl_${CODE_SHARE}_${MATH_SHARE}"
WANDB_RUN="${WANDB_RUN:-rl_mixture-$RL_TAG}"

if [[ "$0" == *"/slurm_script" ]]; then _PROJ="$SLURM_SUBMIT_DIR"; else _PROJ="$(cd "$(dirname "$0")/../.." && pwd)"; fi
source "$_PROJ/runs/rl_mixture/template_d10.sh"
