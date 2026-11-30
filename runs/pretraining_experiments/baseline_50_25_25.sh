#!/bin/bash
# Baseline: 50% FineWeb + 25% FineWeb-edu + 25% CodeParrot
# 3.48B tokens / 32 batch size = 108,750 iterations

EXPERIMENT_SCRIPT="$(realpath "$0")"
DATA_CONFIG="configs/data/pretraining_experiments/baseline.json"
PRETRAIN_MIXTURE="configs/mixtures/pretraining_experiments/baseline_50_25_25.json"
SFT_MIXTURE="gsm8k:4.44,mbpp:8.88,tinygsm:1.11,smoltalk:1.11"
NUM_ITERATIONS=108750

source "$(dirname "$0")/template.sh"
