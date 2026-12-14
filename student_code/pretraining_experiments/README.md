# Pretraining experiments

The directory contains some scripts used for the analysis of which pretraining data to select. Since some of them require the
output from others, it is recommended to stick to the suggested order below.

```zsh
export NANOCHAT_BASE_DIR=<your-path>

# Download all data
python -m scripts.prepare_data --config configs/data/all_available_data.json

# [Optional] take a look at the datasets in an interactive manner
python -m student_code.pretraining_experiments.exploratory_data_analysis --path nanochat_output

# [Optional] count the tokens of the pretraining datasets in `<nanochat-dir>/data`
python -m student_code.pretraining_experiments.token_counter --path nanochat_output

# Gold example selection
python -m student_code.pretraining_experiments.gold_example_selection --source fineweb

# Build embeddings
python -m student_code.pretraining_experiments.embed_training_data \
    --source codeparrot \
    --output student_data/embeddings/codeparrot_embeddings.parquet

# Calculate embedding distribution
python -m student_code.pretraining_experiments.calculate_embedding_distribution \
    --embeddings student_data/embeddings/codeparrot_embeddings.parquet \
    --gold student_data/gold_examples/gold_examples__codeparrot.json

# [Optional] plot embedding distribution
python -m student_code.pretraining_experiments.plot_embedding_distribution \
    --sim-dir student_data/similarities \
    --lower-bound 0 \
    --output student_data/similarities/similarity_distribution.pdf

# Calculate required similarity thresholds for each dataset
python -m student_code.pretraining_experiments.calculate_embedding_thresholds \
    --total-tokens 5.72B \
    --fineweb 70 --finemath 15 --codeparrot 15
```
