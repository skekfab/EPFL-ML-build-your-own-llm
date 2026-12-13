# RL mixture experiments

> [!NOTE]
> These scripts were built for the Kuma cluster, which is why there are many individual scripts with sbatch instructions.
> Nevertheless, they can also be run on the RCP cluster.

## Experiment

In RL we can only control the number of tokens spent on math and code. We therefore test different mixtures to see which one
brings the best performance. We decided to test further in the direction of a higher share of code tokens, as in total, we
have 1.26M math token and 12.21M code tokens. This gives us the opportunity to spend more FLOPs in RL whilst reducing the
risk of overfitting. We tested the mixtures below:

| Code share (in %) | Math share (in %) |
|-------------------|-------------------|
| 40                | 60                |
| 50                | 50                |
| 60                | 40                |
| 70                | 30                |
| 80                | 20                |
| 90                | 10                |

## Running the script

```zsh
# Use the EPFL people directory to find your username (often only the lastname)
ssh <username>@kuma.hpc.epfl.ch

# [Optional] If not yet done, set up tracking via WandB
source .venv/bin/activate
wandb login

# !Important! The scripts require you to be in the project root when submitting jobs
cd EPFL-ML-build-your-own-llm

# Before running the script for the first time, the checkpoint from the selected SFT mixture must be copied over
cp -r /scratch/<user>/sft_mixture/runs/sft_mixture/chatsft_checkpoints/<selected_checkpoint>/* /scratch/<user>/runs/rl_mixture/chatsft_checkpoints/pretrain_sft_base

# Only then you can test the different SFT mixtures
sbatch runs/rl_mixture/rl_mixture-20_80.sh
sbatch runs/rl_mixture/rl_mixture-30_70.sh
sbatch runs/rl_mixture/rl_mixture-40_60.sh
sbatch runs/rl_mixture/rl_mixture-50_50.sh
sbatch runs/rl_mixture/rl_mixture-60_40.sh
sbatch runs/rl_mixture/rl_mixture-70_30.sh
sbatch runs/rl_mixture/rl_mixture-80_20.sh
```

## RL over time plot

During our testing we noticed that RL levels the performance on code and math but decreases the overall performance, which
weights both scores equally. We therefore frequently saved model checkpoints and evaluated each one on the validation set to
get a feeling of how the score develops over time. It is recommended to run the evaluation of the RL checkpoints on the
cluster due to its availability of compute.

```zsh
# Point nanochat to the rl directory
export NANOCHAT_BASE_DIR="/scratch/${USER}/runs/rl_mixture"

# Evaluate the checkpoints, which were saved every 20 steps
python -m runs.rl_mixture.rl_over_time --model-tag=rl_70_30 --granularity=20 --output="/home/${USER}/results/rl_mixture/evaluation/rl_over_time.json" --resume

# [Optional] plot development
python -m runs.rl_mixture.plot_rl_over_time --output=student_results/rl_mixture/rl_over_time.pdf
```
