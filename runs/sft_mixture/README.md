# SFT mixture experiment

> [!IMPORTANT]
> These scripts were built for the kuma cluster. For running on another cluster, please check the filepaths.

## Experiment

We want to find a good configuration for the SFT mixture. In our experiment we exclude gsm8k and mbpp since they also belong
to RL and are very small. For the remaining ones we have two stages:

1. We give each one an equal share and then exclude each one individually. We then eliminiate the one with the worst
   performance to get three remaining datasets.
2. In the second step we overweight or underweight one of the remaining three to find the best combination

| TinyGSM     | MetamathQA  | Magicoder | Smoltalk    | Note                |
|-------------|-------------|-----------|-------------|---------------------|
| 25          | 25          | 25        | 25          | baseline            |
| 0           | 33          | 33        | 33          | Exclude one         |
| 33          | 0           | 33        | 33          |                     |
| 33          | 33          | 0         | 33          |                     |
| 33          | 33          | 33        | 0           |                     |
|             |             |           |             | Eliminate worst one |
| overweight  |             | -         |             | Overweigh one       |
|             | overweight  | -         |             |                     |
|             |             | -         | overweight  |                     |
| underweight |             | -         |             | Underweigh one      |
|             | underweight | -         |             |                     |
|             |             | -         | underweight |                     |

## Running the script

```zsh
# Connect to the cluster and clone the project
cd EPFL-ML-build-your-own-llm

# Before running the script for the first time, the checkpoint from the selected pretrain data must be copied over
cp -r /scratch/huber/runs/pretraining_experiments/human_60_20_20/base_checkpoints/human_60_20_20/ /scratch/huber/runs/sft_mixture/base_checkpoints
mv human_60_20_20 pretrain_base

# First stage
sbatch runs/sft_mixture/all/sft_mixture-0_33_33_33.sh
sbatch runs/sft_mixture/all/sft_mixture-33_0_33_33.sh
sbatch runs/sft_mixture/all/sft_mixture-33_33_0_33.sh
sbatch runs/sft_mixture/all/sft_mixture-33_33_33_0.sh

# Second stage
# TODO
sbatch runs/sft_mixture/sft_mixture-33_33_33.sh

sbatch runs/sft_mixture/sft_mixture-50_25_25.sh
sbatch runs/sft_mixture/sft_mixture-25_50_25.sh
sbatch runs/sft_mixture/sft_mixture-25_25_50.sh

sbatch runs/sft_mixture/sft_mixture-40_40_20.sh
sbatch runs/sft_mixture/sft_mixture-40_20_40.sh
sbatch runs/sft_mixture/sft_mixture-20_40_40.sh
```
