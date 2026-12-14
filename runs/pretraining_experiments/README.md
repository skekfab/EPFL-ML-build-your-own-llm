# Pretraining experiments

> [!NOTE]
> These scripts were built for the Kuma cluster, which is why there are many individual scripts with sbatch instructions.
> Nevertheless, they can also be run on the RCP cluster.

## Experiment

The goal of the pretraining experiments is to find a good data filter and mixture for our use case. We therefore test three
different filtering methods and three different mixtures. Additionally, we compare our results to the baseline provided,
which only uses fineweb. The data filtering is defined
via [configs/data/pretraining_experiments/](../../configs/data/pretraining_experiments) and the mixtures can be found
in [configs/mixtures/pretraining_experiments](../../configs/mixtures/pretraining_experiments).

| Data filter | Explanation                                                                                                                                                                                                                                                                                                                         |
|-------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Plain       | Uses all available data for pretraining with no filtering.                                                                                                                                                                                                                                                                          |
| Human       | Adds rule-based filtering with the rules being chosen by us. For reasoning on rule selection, please consult the appendix of our report.                                                                                                                                                                                            |
| Embedding   | Uses `minishlab/blink-8M` to embedd each training example and compare its similarity to our chosen gold examples. For the similarity we take the average of the best three scores. In the built pretraining data we only keep the most similar examples from each dataset to reach the required size for not repeating any example. |

| Mixture (fineweb:finemath:codeparrot) | Explanation                                                                                                                            |
|---------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------|
| 90:10:10                              | Equal weighting of code and math and successively increase their share until the small size of codeparrot becomes the limiting factor. |
| 80:20:20                              | see above                                                                                                                              |
| 70:25:25                              | see above                                                                                                                              |

Since the training for all cases is very similar, we decided to build a generic template and keep the scripts for each
individual setting minimalistic. The blueprint lives in `template_d10.sh` whereas the other files use it. From our initial
idea of using d4 and later d6 as a small scale experiment, we still decided to keep `template_d6.sh`. When going through the
templates it is helpful to keep the directory structure on the cluster in mind, which is explained in
the [main README](../../README.md#cluster-usage).

Starting from the template we created an individual script for each of our `<filter>_<mixture>` combinations. Those
individual scripts contain our sbatch directives for the Kuma cluster and select the correct filter and mixture before
calling the template.

## Instructions to run on Kuma

```zsh
# Use the EPFL people directory to find your username (often only the lastname)
ssh <username>@kuma.hpc.epfl.ch

# [Optional] If not yet done, set up tracking via WandB
source .venv/bin/activate
wandb login

# !Important! The scripts require you to be in the project root when submitting jobs
cd EPFL-ML-build-your-own-llm

# Submit background job (define whether to start from zero or reuse pretraining checkpoint)
SKIP_PRETRAIN=false sbatch runs/pretraining_experiments/plain_100_0_0.sh
SKIP_PRETRAIN=false sbatch runs/pretraining_experiments/plain_70_15_15.sh
SKIP_PRETRAIN=false sbatch runs/pretraining_experiments/plain_60_20_20.sh
SKIP_PRETRAIN=false sbatch runs/pretraining_experiments/plain_50_25_25.sh

SKIP_PRETRAIN=false sbatch runs/pretraining_experiments/human_70_15_15.sh
SKIP_PRETRAIN=false sbatch runs/pretraining_experiments/human_60_20_20.sh
SKIP_PRETRAIN=false sbatch runs/pretraining_experiments/human_50_25_25.sh

SKIP_PRETRAIN=false sbatch runs/pretraining_experiments/embedding_70_15_15.sh
SKIP_PRETRAIN=false sbatch runs/pretraining_experiments/embedding_60_20_20.sh
SKIP_PRETRAIN=false sbatch runs/pretraining_experiments/embedding_50_25_25.sh

# Download results to your local machine
rsync -avz --progress <username>@kuma.hpc.epfl.ch:/home/<username>/results/pretraining_experiments student_results/cluster_dump
```
