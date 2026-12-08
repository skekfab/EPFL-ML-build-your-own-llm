# FLOP allocation experiment

## Experiments

To find a suitable FLOP allocation across the different stages, we decided to compute the performance of multiple
distributions using our small scale experiment of d4. We want to consider the following splits:

| Stage    | FLOP share                                             |
|----------|--------------------------------------------------------|
| Pretrain | 60, 65, 70, 75, 80, 85, 90, 95                         |
| SFT      | 20, 40, 60, 80  (percent of FLOPs left after pretrain) |
| RL       | 80, 60, 40, 20  (percent of FLOPs left after pretrain) |

For our small scale experiment we take 10% of the total compute budged, i.e. 3*10^17 FLOPs. For justification thereof, please
refer to the written report.

## Structure

1. Pretraining<br/>
   We have separate scripts for each pretraining percentage. Doe to a LR schedule, reusing checkpoints is very limited and
   only results in very limited reduction of compute.<br/>
   -> 8 Pretrain runs
2. SFT<br/>
   Starting from each pretraining checkpoint, we then run our SFT script. Again, we do not reuse model checkpoints due to a
   LR schedule. This means we need to run 4 SFT scripts for each of the 8 pretraining checkpoints.<br/>
   -> 32 SFT runs
3. RL<br/>
   We finally fill all remaining FLOPs with RL compute.<br/>
   -> 32 RL runs

```mermaid
flowchart TD
    Pretrain_60 --> SFT_60_20 --> RL_60_20_80
    Pretrain_60 --> SFT_60_40 --> RL_60_40_60
    Pretrain_60 --> _[...]
    Pretrain_65 --> SFT_65_20 --> RL_65_20_80
    Pretrain_65 --> SFT_65_40 --> RL_65_40_60
    Pretrain_65 --> __[...]
```

## Running the experiment

```zsh
# Connect to the cluster and clone the project
cd EPFL-ML-build-your-own-llm

PRETRAIN_SHARE=60 sbatch runs/flop_allocation/pretrain.sh
PRETRAIN_SHARE=65 sbatch runs/flop_allocation/pretrain.sh
PRETRAIN_SHARE=70 sbatch runs/flop_allocation/pretrain.sh
PRETRAIN_SHARE=75 sbatch runs/flop_allocation/pretrain.sh
PRETRAIN_SHARE=80 sbatch runs/flop_allocation/pretrain.sh
PRETRAIN_SHARE=85 sbatch runs/flop_allocation/pretrain.sh
PRETRAIN_SHARE=90 sbatch runs/flop_allocation/pretrain.sh
PRETRAIN_SHARE=95 sbatch runs/flop_allocation/pretrain.sh

export MIXTURE="gsm8k:2.22,metamathqa:2.22,tinygsm:0.568,magicoder:1,mbpp:1,smoltalk:0.314"
PRETRAIN_SHARE=60 SFT_SHARE=20 sbatch --dependency=afterok:<pretrain-job-id> runs/flop_allocation/sft.sh
PRETRAIN_SHARE=60 SFT_SHARE=40 sbatch --dependency=afterok:<pretrain-job-id> runs/flop_allocation/sft.sh
PRETRAIN_SHARE=60 SFT_SHARE=60 sbatch --dependency=afterok:<pretrain-job-id> runs/flop_allocation/sft.sh
PRETRAIN_SHARE=60 SFT_SHARE=80 sbatch --dependency=afterok:<pretrain-job-id> runs/flop_allocation/sft.sh
# ... and so on for the other pretraining shares

export MATH_TOKENS=100
export CODE_TOKENS=100
PRETRAIN_SHARE=60 SFT_SHARE=20 RL_SHARE=80 sbatch --dependency=afterok:<sft-job-id> runs/flop_allocation/rl.sh
PRETRAIN_SHARE=60 SFT_SHARE=40 RL_SHARE=60 sbatch --dependency=afterok:<sft-job-id> runs/flop_allocation/rl.sh
PRETRAIN_SHARE=60 SFT_SHARE=60 RL_SHARE=40 sbatch --dependency=afterok:<sft-job-id> runs/flop_allocation/rl.sh
PRETRAIN_SHARE=60 SFT_SHARE=80 RL_SHARE=20 sbatch --dependency=afterok:<sft-job-id> runs/flop_allocation/rl.sh
# ... and so on for the other pretraining shares
```
