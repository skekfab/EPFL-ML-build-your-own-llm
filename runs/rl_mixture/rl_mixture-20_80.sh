#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gres=gpu:2
#SBATCH --time=10:00:00
#SBATCH --account=cs-433
#SBATCH --output=/home/%u/results/rl_mixture/logs/rl_20_80_%j.out
export NPROC=2 # Use two GPUs (match with sbatch argument)

# C_RL ≈ 1.35*F*T_RL
# (0.3*10^17)/(1.35 * 6*(11.46*10^6 + 2*4*64*4*1024))
RL_TOKEN=273000000 # giving us 0.3*10^17 FLOPs
CODE_SHARE=20
MATH_SHARE=80

PRETRAIN_SFT_TAG="pretrain_sft_base"
RL_TAG="rl_${CODE_SHARE}_${MATH_SHARE}"
WANDB_RUN="${WANDB_RUN:-rl_mixture-$RL_TAG}"

DATA_CONFIG="configs/data/pretraining_experiments/embedding_70_15_15.json"

_data_name="$(basename "${DATA_CONFIG%.json}")"
_base="/scratch/izar/${USER}/rl_mixture"
export NANOCHAT_DATA_DIR="$_base/data/${_data_name}/nanochat"
export NANOCHAT_TOKENIZER_DIR="$_base/tokenizer/nanochat"
export NANOCHAT_BASE_DIR="$_base/runs/rl_mixture/nanochat"

if [[ "$0" == *"/slurm_script" ]]; then _PROJ="$SLURM_SUBMIT_DIR"; else _PROJ="$(cd "$(dirname "$0")/../.." && pwd)"; fi
source "$_PROJ/runs/rl_mixture/template.sh"
