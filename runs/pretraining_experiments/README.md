# Pretraining experiments

> [!IMPORTANT]
> These scripts were built for the kuma cluster. For running on another cluster, please check the filepaths.

## Script structure

Since the training for all cases is very similar, we decided to build a generic template and keep the scripts for each
individual setting minimalistic. The blueprint lives in `template.sh` whereas the other files use it.

> [!NOTE]
> We decided to change the SFT mixture used during our pretraining experiments. We therefore wrote another template script
> `template_sft_only.sh`, which can be used just like the normal template but starting from an existing base checkpoint. This
> is also the reason, why we have two different log files in `student_results/pretraining_experiments/logs`.

## Explanation of directory usage

The scripts use multiple different storage locations to optimize for speed and avoid rebuilding the same data. The used
directories are listed below. To keep the disk usage low, symlinks are used for the tokenizer and data.

| Directory                    | Usage                                                                                                                                         |
|------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|
| `/tmp`                       | Building the dataset requires a lot of I/O, which for performance reasons should be locally. '/tmp' is the local storage of the compute node. |
| `/scratch`                   | Persistent storage across runs                                                                                                                |
| `/scratch/.../tokenizer`     | Store the tokenizer                                                                                                                           |
| `/scratch/.../data/<config>` | Store the built dataset of a config                                                                                                           |
| `/scratch/.../runs/<tag>`    | Store the results of an individual run. The tokenizer and dataset is copied over                                                              |
| `/home`                      | Persistent storage of the run results                                                                                                         |

## Instructions to run on scitas (izar)

**Initial setup**

```zsh
# Use the EPFL people directory to find your username (often only the lastname)
# Note: this requires you to be in EPFL VPN
ssh <username>@kuma.hpc.epfl.ch

# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Requires you to have a token
# https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens#creating-a-personal-access-token-classic
git clone https://github.com/skekfab/EPFL-ML-build-your-own-llm.git

# Create venv
uv sync

# [Optional] Tracking (Usually runs via Jonas Huber)
# Note: the first training with wandb enabled will require your to confirm the account
#       -> run in interactive mode (srun)
wandb login
```

**Adjacent usage**

```zsh
# Use the EPFL people directory to find your username (often only the lastname)
ssh <username>@kuma.hpc.epfl.ch

# [Optional] Tracking (Usually runs via Jonas Huber)
wandb login

# !Important! The scripts require you to be in the project root when submitting jobs
cd EPFL-ML-build-your-own-llm

# Submit background job (define whether to start from zero or reuse pretraining checkpoint)
SKIP_PRETRAIN=true sbatch runs/pretraining_experiments/plain_100_0_0.sh
SKIP_PRETRAIN=true sbatch runs/pretraining_experiments/plain_70_15_15.sh
SKIP_PRETRAIN=true sbatch runs/pretraining_experiments/plain_60_20_20.sh
SKIP_PRETRAIN=true sbatch runs/pretraining_experiments/plain_50_25_25.sh

SKIP_PRETRAIN=true sbatch runs/pretraining_experiments/human_70_15_15.sh
SKIP_PRETRAIN=true sbatch runs/pretraining_experiments/human_60_20_20.sh
SKIP_PRETRAIN=true sbatch runs/pretraining_experiments/human_50_25_25.sh

SKIP_PRETRAIN=true sbatch runs/pretraining_experiments/embedding_70_15_15.sh
SKIP_PRETRAIN=true sbatch runs/pretraining_experiments/embedding_60_20_20.sh
SKIP_PRETRAIN=true sbatch runs/pretraining_experiments/embedding_50_25_25.sh

# Get an interactive shell
srun --ntasks=1 --cpus-per-task=32 --mem=32G --gres=gpu:1 --time=2:00:00 --account=cs-433 --pty bash
bash runs/pretraining_experiments/plain_100_0_0.sh

# Get information about the job(s)
squeue -u $USER --start
sacct -u $USER --format=JobID,JobName,State,Start,End,Elapsed
scancel 3271201

# View ressource usage of job
squeue -j <job-id> -o "%N"
ssh <node-id>
htop
nvidia-smi

# Download results to your local machine
rsync -avz --progress <username>@izar.hpc.epfl.ch:/home/<username>/results/pretraining_experiments student_results/pretraining_experiments/cluster_dump
```
