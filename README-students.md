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
NANOCHAT_BASE_DIR=<Path-to-your-project>/nanochat_output
```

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
