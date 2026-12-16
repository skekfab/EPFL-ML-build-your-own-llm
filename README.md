# Maximizing LLM Performance Within Limited Compute

[![Overleaf Report](https://img.shields.io/badge/Overleaf_Paper-Open-green)](https://www.overleaf.com/project/6b0315b85fd79bc4bcea7102)
[![HotCRP Submission Site](https://img.shields.io/badge/HotCRP_Submission_Site-Open-ff7f7f)](https://mlcourse.epfl.ch/)

> [!NOTE]
> This is a readme file from us, the students. The original one of the template has not been modified and can be found
> under [README-original.md](README-original.md).
> This readme focuses on the technical realization and how to replicate our experiments. For our findings and the
> methodology, please refer to our [written report](submission/report.pdf).

This repository contains the code of the EPFL CS-433 fall class for the project 2, where we chose to maximize LLM performance
within limited compute. For the general structure of our approach, notably a detailed description of our methodology and the
individual experiments, please refer to the written report. The documentation inside the repository focuses on the code and
assumes a basic familiarity with the goal of each experiment.

## Project Structure

The repository is based on the [provided template](https://github.com/epfml/CS433-project-build-your-own-llm) and our
additions to it are structured according to our experiments. This means, e.g. that `runs` contains one folder for each
experiment with all necessary scripts inside. Furthermore, we created the following folders:

| Directory         | Usage                                                                                                                                                                                                                                                                                                                        |
|-------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `student_code`    | Custom coding like exploratory data analysis or our filters for pretraining data selection.                                                                                                                                                                                                                                  |
| `student_data`    | Data storage to avoid re-computation each time. This folder was only used for the pretraining experiments and is not relevant for the final submission.                                                                                                                                                                      |
| `student_results` | This directory contains the evaluations via `scripts.evaluate` for all of our numbers used in our written report. They are sorted by each experiment. Note that whenever possible, we avoid to recompute numbers and therefore sometimes numbers, which appear to be missing were already obtained in the experiment before. |

Whilst familiarizing ourselves with the project, we noted down the structure of the nanochat output directory. Although, we
do not expect this to be helpful for the TAs, it was definitely helpful for us.

| Directory             | Usage                                         |
|-----------------------|-----------------------------------------------|
| `raw`                 | Raw data download from huggingface            |
| `data`                | Proecessed data via the `prepare_data` script |
| `tokenizer`           | Trained tokenizer                             |
| `base_checkpoints`    | Pretraining checkpoints                       |
| `chatsft_checkpoints` | SFT checkpoints                               |
| `chatrl_checkpoints`  | RL checkpoints                                |

In our project we use various different external libraries. To attribute them and keep the list up to date, they are all
declared in our [pyproject.toml](pyproject.toml), which can be directly read by uv, our package manager.

## Usage

### Local Setup

To get hands-on experience and enable development, it is best to set up the project locally via the workflow below.

```zsh
# Clone repo and set up git LFS if not yet configured (https://git-lfs.com/)
git clone https://github.com/skekfab/EPFL-ML-build-your-own-llm.git
cd EPFL-ML-build-your-own-llm

# [Optional] If you use pyenv, locally select 3.13
pyenv local 3.13

# Create uv virtual environment with suitable python version (ideally 3.13) and install dependencies
uv venv --python $(pyenv which python)
uv sync --dev

# Nanochat folder setup
mkdir nanochat_output
# Insert the correct path in the NANOCHAT_BASE_DIR both in .env and the command
cp .env.example .env
export NANOCHAT_BASE_DIR=<Path-to-your-project>/nanochat_output

# From here take a look at the experiments or familiarize yourself with the codebase
```

### Cluster usage

Since actual model training on our local laptops is not feasible, we used the provided clusters. Throughout the project, the
availability thereof changed and hence, we migrated from Izar to Kuma and lastly to RCP. Both Izar and Kuma are Slurm-based,
whereas RCP uses runai for its organization. The migration is the reason why some scripts contain sbatch directives, which
are not applicable to RCP.

The scripts use multiple different storage locations to optimize for speed and avoid rebuilding the same data or overwriting
built data from previous configurations. The used directories are listed below. To keep the disk usage low, symlinks are used
for the tokenizer and data.

| Cluster directory                           | Usage                                                                                                                                         |
|---------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|
| `/tmp`                                      | Building the dataset requires a lot of I/O, which for performance reasons should be locally. '/tmp' is the local storage of the compute node. |
| `/scratch`                                  | Persistent storage across runs                                                                                                                |
| `/scratch/.../tokenizer`                    | Store the tokenizer                                                                                                                           |
| `/scratch/.../data/<config>`                | Store the built dataset of a config                                                                                                           |
| `/scratch/.../runs/<experiment_name>/<tag>` | Store the results of an individual run. The tokenizer and dataset are linked                                                                  |
| `/home/<user>/results`                      | Persistent storage of the run results                                                                                                         |

To connect to the cluster and execute the scripts, use the commands below:

<details>
<summary>Izar / Kuma</summary>

**Initial setup**

```zsh
# Use the EPFL people directory to find your username (often only the lastname)
# Note: this requires you to be in EPFL VPN
ssh <username>@kuma.hpc.epfl.ch

# Requires you to have a token
# https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens#creating-a-personal-access-token-classic
git clone https://github.com/skekfab/EPFL-ML-build-your-own-llm.git

# [Optional] Set up tracking via WandB
# Install uv and create venv
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
source .venv/bin/activate
wandb login
```

**Adjacent usage**

```zsh
# Use the EPFL people directory to find your username (often only the lastname)
ssh <username>@kuma.hpc.epfl.ch

# !Important! The scripts require you to be in the project root when submitting jobs
cd EPFL-ML-build-your-own-llm

# Submit background job
sbatch runs/pretraining_experiments/plain_100_0_0.sh

# Get an interactive shell and subsequently run a script
srun --ntasks=1 --cpus-per-task=32 --mem=32G --gres=gpu:1 --time=2:00:00 --account=cs-433 --pty bash
bash runs/pretraining_experiments/plain_100_0_0.sh

# Get information about the job(s)
squeue -u $USER --start
sacct -u $USER --format=JobID,JobName,State,Start,End,Elapsed
scancel <job-id>

# View ressource usage of job
squeue -j <job-id> -o "%N"
ssh <node-id>
htop
nvidia-smi

# Download results to your local machine
rsync -avz --progress <username>@kuma.hpc.epfl.ch:/home/<username>/results student_results/cluster_dump
```

</details>

<details>
<summary>RCP</summary>

**Initial setup**
To get a better understanding of the cluster, we highly recommend the official
EPFL [onboarding fast track](https://wiki.rcp.epfl.ch/home/CaaS/Onboarding_Fast_Track) and
the [data journey](https://wiki.rcp.epfl.ch/en/home/CaaS/storage-data-journey). To connect to the cluster, clone the project,
and set up tracking via WandB, following the description below.

```zsh
# Use the EPFL people directory to find your username (often only the lastname)
# Note: this requires you to be in EPFL VPN
ssh <username>@jumphost.rcp.epfl.ch

# Requires you to have a token
# https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens#creating-a-personal-access-token-classic
git clone https://github.com/skekfab/EPFL-ML-build-your-own-llm.git

# [Optional] Set up tracking via WandB
# Install uv and create venv
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
source .venv/bin/activate
wandb login
```

**Adjacent usage**

```zsh
export RCP_CAAS_GASPAR=<username>
# Get uid and gid via `echo -e "-> uid: $(id -u)\n-> gid: $(id -g)\n-> groups $(id)"` on jumphost
export RCP_CAAS_UID=<uid>
export RCP_CAAS_GID=<gid>
export RCP_CAAS_LABSCRATCH="course-cs-433-scratch-g15"
export RCP_CAAS_IMAGE=nvcr.io/nvidia/pytorch:25.03-py3
export RCP_CAAS_GPU=2
# Node pool options: v100, a100-40g, h100, h200, b300
export RCP_CAAS_NODE_POOL="a100-40g"

runai submit \
  --image ${RCP_CAAS_IMAGE}  \
  --gpu ${RCP_CAAS_GPU} \
  --node-pools ${RCP_CAAS_NODE_POOL} \
  --preemptible \
  --environment USER=${RCP_CAAS_GASPAR} \
  --environment HOME="/home/${RCP_CAAS_GASPAR}" \
  --run-as-uid ${RCP_CAAS_UID} \
  --run-as-gid ${RCP_CAAS_GID} \
  --existing-pvc claimname=${RCP_CAAS_LABSCRATCH},path=/scratch/${RCP_CAAS_GASPAR} \
  --existing-pvc claimname=home,path=/home/${RCP_CAAS_GASPAR} \
  --command \
  -- /bin/bash -c "cd ~/EPFL-ML-build-your-own-llm/ && bash runs/<path_to_your script>.sh"

# Or use the below options for an interactive job
  --interactive \
  --command \
  -- /bin/bash -ic "sleep 7200"

# Some useful commands to interact with the cluster
runai list jobs
runai exec -it <job-id> -- /bin/bash
runai logs <job-id>
runai delete job <job-id>
```

</details>

### (Re)building the submission

> [!NOTE]
> We had issues with runai terminating our jobs early during the data building stage. To circumvent this, we first submitted
> a job without GPUs to build the data and then re-submit with GPUs once the data has been built.

```zsh
# Train the model on the cluster...
NPROC=2 TAG=submission WANDB_RUN=submission NANOCHAT_BASE_DIR=/scratch/<username>/runs/submission bash runs/experiment.sh

# ... and then download the generated submission folder to your local machine (run command locally)
rsync --avz --progress <user>@jumphost.rcp.epfl.ch:/home/<user>/EPFL-ML-build-your-own-llm/submission .
```

### Chatting with a trained model

```zsh
export NANOCHAT_BASE_DIR=<Path-to-your-project>/nanochat_output
# Download model checkpoint
rsync -avz --progress <username>@jumphost.rcp.epfl.ch:/scratch/<username>/runs/<path_to_your_checkpoint> nanochat_output/chatsft_checkpoints
python -m scripts.chat_cli --model d10
```

## Experiments

We conducted several experiments throughout our paper. For their individual purpose it is best to check the written report.
From the code perspective, each experiment is composed of the scripts used to run it on the cluster as well as potential
custom coding. The order in the table reflects the order in which we executed the experiments.

| Experiment              | Cluster scripts                                                 | Additional code                                                      |
|-------------------------|-----------------------------------------------------------------|----------------------------------------------------------------------|
| Pretraining experiments | [Scripts documentation](runs/pretraining_experiments/README.md) | [Code documentation](student_code/pretraining_experiments/README.md) |
| SFT mixture             | [Scripts documentation](runs/sft_mixture/README.md)             | -                                                                    |
| RL mixture              | [Scripts documentation](runs/rl_mixture/README.md)              | -                                                                    |
| FLOP allocation         | [Scripts documentation](runs/flop_allocation/README.md)         | -                                                                    |

Since the training of our final model is compute bound, our experiments help us find the best configurations. Nevertheless,
they also require some computational effort. We initially tried using a smaller model, namely d4 and then d6 but
unfortunately both were not big enough for our task and we were not able to derive meaningful results. For a more in detail
analysis and examples of generated model responses, please refer to the written report. Below we summarize all compute needed
for the experiments in multiples of our compute budget B=3e18 FLOPs, which comes out to a total of 17.85B. Of course, we have
to acknowledge that this number is a lower bound estimate. We initially tried smaller models before switching to full scale
d10 experiments, made mistakes requiring us to rerun some experiments, and sometimes we also conducted experiments which did
not make it in the final report. We do not have exact numbers for this, but we estimate this to be a non-negligible amount of
compute giving us a final estimate of **40B = 12e19 FLOPs** for our total compute requirements to the best of our knowledge.

| Experiment         | Used compute                                                                                              | Explanation                                                                                                                                                                                                  |
|--------------------|-----------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Pretraining        | 10 * 0.9B                                                                                                 | We have 10 different <filter>-<mixture> combinations and train each for 80% pretraining and 10% SFT.                                                                                                         |
| SFT mixture        | 11 * 0.1B                                                                                                 | We test 11 different SFT data mixtures. Note that the 25:25:25:25 scores were already obtained during our pretraining experiments.                                                                           |
| RL mixture         | 6 * 0.1B                                                                                                  | For RL, we have 6 different mixtures of code and math tokens, which were all trained for 10% of the budget each.                                                                                             |
| FLOP allocation    | 0.6B + 4 * 0.4B <br/> 0.7B + 4 * 0.3B <br/> 0.0B + 3 * 0.2B <br/> 0.9B + 4 * 0.1B <br/> 0.95B + 4 * 0.05B | During FLOP allocation we first run the pretraining and starting from this checkpoint we then distribute the remaining FLOPs amongst SFT and RL. Additionally we reuse checkpoints from previous runs twice. |
| Total (idealistic) | 9B + 1.1B + 0.6B + 7.15B = 17.85B                                                                         | This number is idealistic, as it does not include failed attempts or similar. Refer to the text above for a better estimate.                                                                                 |
