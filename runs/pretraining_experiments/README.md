# Instructions to run on gnoto

```zsh
# Use the EPFL people directory to find your username (often only the lastname)
ssh <username>@izar.hpc.epfl.ch

# [Optional] Tracking (Usually runs via Jonas Huber)
wandb login

# Submit background job
sbatch runs/pretraining_experiments/plain_50_25_25.sh
squeue -u $USER
scancel 3271201

# Get an interactive shell
srun --ntasks=1 --cpus-per-task=4 --mem=32G --gres=gpu:1 --time=3:00:00 --account=cs-433 --pty bash
bash runs/pretraining_experiments/baseline_50_25_25.sh
```
