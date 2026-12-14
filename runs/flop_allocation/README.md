# FLOP allocation experiment

> [!NOTE]
> These scripts were built for the RCP cluster. For running on Kuma, add sbatch arguments if wanted.

## Experiments

To find a suitable FLOP allocation across the different stages, we decided to compute the performance of multiple
distributions. We test the following configurations:

| Stage    | FLOP share                                              |
|----------|---------------------------------------------------------|
| Pretrain | 60, 70, 80, 90, 95                                      |
| SFT      | 80, 90, 95, 100  (percent of FLOPs left after pretrain) |
| RL       | 20, 10, 5, 0     (percent of FLOPs left after pretrain) |

## Structure

1. Pretraining<br/>
   We have one template script for pretraining, which takes in the wanted `PRETRAIN_SHARE`. Due to a LR schedule, we cannot
   train one model to 95% and use intermediate checkpoints for the other percentages. Since the warmdown phase starts quite
   early (provided defaults), checkpoint reusing only offers a very limited reduction in compute and hence we decided not to
   implement it.<br/>
   -> 8 Pretrain runs
2. SFT<br/>
   Starting from each pretraining checkpoint, we then run our SFT script. Again, we do not reuse model checkpoints due to a
   LR schedule.<br/>
   -> 32 SFT runs
3. RL<br/>
   We finally fill all remaining FLOPs with RL compute. Since we have<br/>
   -> 32 RL runs

```mermaid
flowchart TD
    Pretrain_60 --> SFT_60_80 --> RL_60_80_20
    Pretrain_60 --> SFT_60_90 --> RL_60_90_10
    Pretrain_60 --> SFT_60_95 --> RL_60_95_5
    Pretrain_60 --> SFT_60_100
    Pretrain_70 --> SFT_70_80 --> RL_70_80_20
    Pretrain_70 --> SFT_70_90 --> RL_70_90_10
    Pretrain_70 --> __[...]
```

## Running the experiment

```zsh
# Use the EPFL people directory to find your username (often only the lastname)
ssh <username>@kuma.hpc.epfl.ch

# [Optional] If not yet done, set up tracking via WandB
source .venv/bin/activate
wandb login

# Pretrain
PRETRAIN_SHARE=60 bash runs/flop_allocation/pretrain.sh
PRETRAIN_SHARE=70 bash runs/flop_allocation/pretrain.sh
# Copy over 80 checkpoint instead of retraining
PRETRAIN_SHARE=90 bash runs/flop_allocation/pretrain.sh
PRETRAIN_SHARE=95 bash runs/flop_allocation/pretrain.sh

# SFT
PRETRAIN_SHARE=60 SFT_SHARE=80 bash --dependency=afterok:<pretrain-job-id> runs/flop_allocation/sft.sh
PRETRAIN_SHARE=60 SFT_SHARE=90 bash --dependency=afterok:<pretrain-job-id> runs/flop_allocation/sft.sh
PRETRAIN_SHARE=60 SFT_SHARE=95 bash --dependency=afterok:<pretrain-job-id> runs/flop_allocation/sft.sh
PRETRAIN_SHARE=60 SFT_SHARE=100 bash --dependency=afterok:<pretrain-job-id> runs/flop_allocation/sft.sh
# ... and so on for the other pretraining shares

# RL
PRETRAIN_SHARE=60 SFT_SHARE=80 RL_SHARE=80 MATH_SHARE=30 bash --dependency=afterok:<sft-job-id> runs/flop_allocation/rl.sh
PRETRAIN_SHARE=60 SFT_SHARE=90 RL_SHARE=60 MATH_SHARE=30 bash --dependency=afterok:<sft-job-id> runs/flop_allocation/rl.sh
PRETRAIN_SHARE=60 SFT_SHARE=95 RL_SHARE=40 MATH_SHARE=30 bash --dependency=afterok:<sft-job-id> runs/flop_allocation/rl.sh
# ... and so on for the other pretraining shares
```
