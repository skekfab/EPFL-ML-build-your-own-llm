# RL mixture experiments

## Experiment

In RL we can only control the number of tokens spent on math and code. We therefore perform a sweep over the possible
combinations in 10 percentage point increments.

We expect it to not be beneficial to test the extremes, meaning a significant dominance of one of the datasets. We therefore,
first test only mixtures closer to the middle and run additional experiments if required.

## Running the script

```zsh
# Connect to the cluster and clone the project
cd EPFL-ML-build-your-own-llm

# Before running the script for the first time, the checkpoint from the selected SFT mixture must be copied over
cp -r /scratch/izar/<user>/sft_mixture/runs/sft_mixture/nanochat/chatsft_checkpoints/<selected_checkpoint> /scratch/izar/<user>/rl_mixture/runs/rl_mixture/nanochat/chatsft_checkpoints/pretrain_sft_base

# Only then you can test the different SFT mixtures
sbatch runs/rl_mixture/rl_mixture-20_80.sh
sbatch runs/rl_mixture/rl_mixture-30_70.sh
sbatch runs/rl_mixture/rl_mixture-40_60.sh
sbatch runs/rl_mixture/rl_mixture-50_50.sh
sbatch runs/rl_mixture/rl_mixture-60_40.sh
sbatch runs/rl_mixture/rl_mixture-70_30.sh
sbatch runs/rl_mixture/rl_mixture-80_20.sh
```
