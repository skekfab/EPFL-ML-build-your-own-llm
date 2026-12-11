# Student notes

[![Overleaf Report](https://img.shields.io/badge/Overleaf_Paper-Open-green)](https://www.overleaf.com/project/6b0315b85fd79bc4bcea7102)

> [!NOTE]
> This is a readme file from us, the students. The original one has not been modified and can be found
> under [README-original.md](README-original.md).

## Setup

```zsh
# Install uv and select suitable python version (ideally 3.13)
uv venv --python $(pyenv which python)
uv sync --dev

# Nanochat folder setup
mkdir nanochat_output
cp .env.example .env
# Insert the correct path in the NANOCHAT_BASE_DIR
export NANOCHAT_BASE_DIR=<Path-to-your-project>/nanochat_output

# From here take a look at the experiments or familiarize yourself with the codebase
```

## Experiments

We conducted several experiments throughout our paper. For their individual purpose it is best to check the written report.
From the code perspective, each experiment has is composed of the scripts used to run it on the cluster as well as potential
custom coding.

| Experiment              | Cluster scripts                                                 | Code                                                          |
|-------------------------|-----------------------------------------------------------------|---------------------------------------------------------------|
| Pretraining experiments | [Scripts documentation](runs/pretraining_experiments/README.md) | [Code documentation](student_code/data_pretraining/README.md) |
| SFT mixture             | [Scripts documentation](runs/sft_mixture/README.md)             | -                                                             |
| RL mixture              | [Scripts documentation](runs/rl_mixture/README.md)              | -                                                             |
| FLOP allocation         | [Scripts documentation](runs/flop_allocation/README.md)         | -                                                             |

## Chatting with your model

```zsh
export NANOCHAT_BASE_DIR=<Path-to-your-project>/nanochat_output
rsync -avz --progress <username>@kuma.hpc.epfl.ch:/scratch/<username>/runs/<your_checkpoint> nanochat_output/chatsft_checkpoints
python -m scripts.chat_cli --model d10
```

## Nanochat directory

When getting started with familiarizing with the project, it can be helpful to take a closer look at the structure of the
nanochat output directory.

| Directory                      | Usage                                                 |
|--------------------------------|-------------------------------------------------------|
| `raw`                          | Raw pretraining data download from huggingface        |
| `task_data`                    | Raw SFT and RL data download from huggingface         |
| `data`                         | Proecessed data via the `prepare_data` script         |
| `tokenizer`                    | Trained tokenizer                                     |
| `base_checkpoints`             | Pretraining checkpoints                               |
| `chatsft_checkpoints`          | SFT checkpoints                                       |
| `chatrl_checkpoints`           | RL checkpoints                                        |
| `submission_<sumbission_name>` | Output of submission via the `make_submission` script |
