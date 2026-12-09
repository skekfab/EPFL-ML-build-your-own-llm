# Student notes

> [!NOTE]
> This is a readme file from us, the students. We do not want to modify the original one and hence, keep our notes in here.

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
```

## Experiments

### Pretraining experiments

To find a better distribution of the three datasets during pretraining, we decided to test different shares of fineweb,
finemath, and codeparrot. Furthermore, we also tried out two different filtering techniques. The documentation of the code
and how to use the scripts can be found in the respective directories:

- [Code documentation](student_code/data_pretraining/README.md)
- [Scripts documentation](runs/pretraining_experiments/README.md)

## Nanochat directory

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

## Chatting with your model

```zsh
export NANOCHAT_BASE_DIR=/Users/I569112/Desktop/Studium/EPFL-ML-build-your-own-llm/nanochat_output
rsync -avz --progress huber@kuma.hpc.epfl.ch:/scratch/huber/runs/sft_mixture/chatsft_checkpoints/sft_33_33_33 nanochat_output/chatsft_checkpoints
python -m scripts.chat_cli --model sft:sft_33_33_33
```
