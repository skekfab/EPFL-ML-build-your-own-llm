# SFT mixture experiment

> [!NOTE]
> These scripts were built for the Kuma cluster, which is why there are many individual scripts with sbatch instructions.
> Nevertheless, they can also be run on the RCP cluster.

## Experiment

We want to find a good configuration for the SFT mixture. In our experiment we exclude gsm8k and mbpp since they also belong
to RL and are very small. Tinygsm belongs also to RL but since the dataset is big and RL only uses few tokens, we decided to
also use it for SFT.

In our experiment we first excluded each dataset once to measure its impact on model performance. We then identify the
"worst" dataset by looking for the minimal decrease in model performance compared to the baseline when leaving it out.
Subsequently, we overweight one, two, and three datasets whilst not considering the configurations, which include the "worst"
dataset in the set of overweight ones. This provides the following combinations:

| Tinygsm | MetamathQA | Magicoder | Smoltalk | Note                                                                                        |
|---------|------------|-----------|----------|---------------------------------------------------------------------------------------------|
| 25      | 25         | 25        | 25       | Baseline                                                                                    |
| 0       | 33         | 33        | 33       | Exclude each dataset once                                                                   |
| 33      | 0          | 33        | 33       |                                                                                             |
| 33      | 33         | 0         | 33       |                                                                                             |
| 33      | 33         | 33        | 0        |                                                                                             |
|         |            |           |          |                                                                                             |
| 40      | 20         | 20        | 20       | Overweight one, but not magicoder, as leaving it out only caused minor performance decrease |
| 20      | 40         | 20        | 20       |                                                                                             |
| 20      | 20         | 20        | 40       |                                                                                             |
|         |            |           |          |                                                                                             |
| 33      | 33         | 17        | 17       | Overweight two, but not magicoder                                                           |
| 33      | 17         | 17        | 33       |                                                                                             |
| 17      | 33         | 17        | 33       |                                                                                             |
|         |            |           |          |                                                                                             |
| 29      | 29         | 13        | 29       | Overweight three, but not magicoder                                                         |

## Running the script

For instructions on how to connect to the cluster, please refer to the [main README](../../README.md#cluster-usage).

```zsh
# Use the EPFL people directory to find your username (often only the lastname)
ssh <username>@kuma.hpc.epfl.ch

# [Optional] If not yet done, set up tracking via WandB
source .venv/bin/activate
wandb login

# Before running the script for the first time, the checkpoint from the selected pretraining config must be copied over
cp -r /scratch/<user>/runs/pretraining_experiments/human_60_20_20/base_checkpoints/human_60_20_20/* /scratch/huber/runs/sft_mixture/base_checkpoints/pretrain_base

# !Important! The scripts require you to be in the project root when submitting jobs
cd EPFL-ML-build-your-own-llm

# exclude one
sbatch runs/sft_mixture/exclude_one/sft_mixture-0_33_33_33.sh
sbatch runs/sft_mixture/exclude_one/sft_mixture-33_0_33_33.sh
sbatch runs/sft_mixture/exclude_one/sft_mixture-33_33_0_33.sh
sbatch runs/sft_mixture/exclude_one/sft_mixture-33_33_33_0.sh

# overweight one
sbatch runs/sft_mixture/overweight_one/sft_mixture-40_20_20_20.sh
sbatch runs/sft_mixture/overweight_one/sft_mixture-20_40_20_20.sh
sbatch runs/sft_mixture/overweight_one/sft_mixture-20_20_40_20.sh

# overweight two
sbatch runs/sft_mixture/overweight_two/sft_mixture-33_33_17_17.sh
sbatch runs/sft_mixture/overweight_two/sft_mixture-33_17_17_33.sh
sbatch runs/sft_mixture/overweight_two/sft_mixture-17_33_17_33.sh

# overweight three
sbatch runs/sft_mixture/overweight_three/sft_mixture-29_29_13_29.sh
sbatch runs/sft_mixture/overweight_three/sft_mixture-29_29_29_13.sh
```
