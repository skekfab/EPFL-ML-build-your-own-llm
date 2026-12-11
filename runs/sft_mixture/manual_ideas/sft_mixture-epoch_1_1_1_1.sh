#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gres=gpu:2
#SBATCH --time=0:45:00
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --output=/home/%u/results/sft_mixture/overweight_one/logs/sft_20_20_20_40_%j.out
export NPROC=2 # Use two GPUs (match with sbatch argument)

MIXTURE="tinygsm:2,metamathqa:2,magicoder:2,smoltalk:2"

PRETRAIN_TAG="pretrain_base"
SFT_TAG="sft_epoch_1_1_1_1"
WANDB_RUN="${WANDB_RUN:-sft_mixture-$SFT_TAG}"

if [[ "$0" == *"/slurm_script" ]]; then _PROJ="$SLURM_SUBMIT_DIR"; else _PROJ="$(cd "$(dirname "$0")/../../.." && pwd)"; fi
source "$_PROJ/runs/sft_mixture/template_d10.sh"
