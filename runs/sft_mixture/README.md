# SFT mixture experiment

## Experiment

We want to find a good configuration for the SFT mixture. In our experiment we only consider the datasets, which do not
belong to RL to avoid any overlap. This leaves us with metamathqa, magicoder, and smoltalk. To limit the number of required
runs, we decided to take three general approaches to avoid a fine granular grid search. We consider:

| Setting       | Mixture in percentages |
|---------------|------------------------|
| Equal weights | 33:33:33               |
| Overweigh one | 50:25:25               |
| Overweigh two | 40:40:20               |

## Running the script

```zsh
# Connect to the cluster and clone the project
cd EPFL-ML-build-your-own-llm

# The first time you are running the script, you need to build the base model (=pretrain checkpoint)
sbatch runs/sft_mixture/train_base.sh

# Only then you can test the different SFT mixtures
sbatch --dependency=afterok:<base-job-id> runs/sft_mixture/sft_mixture-33_33_33.sh

sbatch --dependency=afterok:<base-job-id> runs/sft_mixture/sft_mixture-50_25_25.sh
sbatch --dependency=afterok:<base-job-id> runs/sft_mixture/sft_mixture-25_50_25.sh
sbatch --dependency=afterok:<base-job-id> runs/sft_mixture/sft_mixture-25_25_50.sh

sbatch --dependency=afterok:<base-job-id> runs/sft_mixture/sft_mixture-40_40_20.sh
sbatch --dependency=afterok:<base-job-id> runs/sft_mixture/sft_mixture-40_20_40.sh
sbatch --dependency=afterok:<base-job-id> runs/sft_mixture/sft_mixture-20_40_40.sh
```
