#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gres=gpu:2
#SBATCH --time=2:00:00
#SBATCH --account=cs-433
#SBATCH --output=/home/%u/results/sft_mixture/logs/sft_40_40_20_%j.out
export NPROC=2 # Use two GPUs (match with sbatch argument)

SFT_TOKEN=368809024 # giving us 0.3*10^17 FLOPs
METAMATHQA_SHARE=40
MAGICODER_SHARE=40
SMOLTALK_SHARE=20

PRETRAIN_TAG="pretrain_base"
SFT_TAG="sft_${METAMATHQA_SHARE}_${MAGICODER_SHARE}_${SMOLTALK_SHARE}"
WANDB_RUN="${WANDB_RUN:-sft_mixture-$SFT_TAG}"

DATA_CONFIG="configs/data/sft_mixture/all_sft_data.json"

_data_name="$(basename "${DATA_CONFIG%.json}")"
_base="/scratch/izar/${USER}/sft_mixture"
export NANOCHAT_DATA_DIR="$_base/data/${_data_name}/nanochat"
export NANOCHAT_TOKENIZER_DIR="$_base/tokenizer/nanochat"
export NANOCHAT_BASE_DIR="$_base/runs/sft_mixture/nanochat"

if [[ "$0" == *"/slurm_script" ]]; then _PROJ="$SLURM_SUBMIT_DIR"; else _PROJ="$(cd "$(dirname "$0")/../.." && pwd)"; fi
source "$_PROJ/runs/sft_mixture/template.sh"
