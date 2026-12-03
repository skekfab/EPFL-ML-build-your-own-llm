# Pretraining experiments

## Instructions to run on scitas (izar)

```zsh
# Use the EPFL people directory to find your username (often only the lastname)
ssh <username>@izar.hpc.epfl.ch

# [Optional] Tracking (Usually runs via Jonas Huber)
wandb login

# !Important! The scripts require you to be in the project root when submitting jobs
cd EPFL-ML-build-your-own-llm

# Submit background job
sbatch runs/pretraining_experiments/plain_100_0_0.sh
sbatch runs/pretraining_experiments/plain_70_15_15.sh
sbatch runs/pretraining_experiments/plain_60_20_20.sh
sbatch runs/pretraining_experiments/plain_50_25_25.sh

# Get an interactive shell
srun --ntasks=1 --cpus-per-task=16 --mem=32G --gres=gpu:2 --time=2:00:00 --account=cs-433 --pty bash
bash runs/pretraining_experiments/plain_100_0_0.sh

# Get information about the job(s)
squeue -u $USER --start
squeue --job 3271292 --Format="JobID:10,Partition:10,Name:30,UserName:10,State:10,TimeUsed:10,TimeLimit:12,Reason:30"
scancel 3271201
```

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
