## Checks
- [ ] Check compute budget within limits -> `scripts/evaluate.py`
- [ ] Must dataset creation be deterministic? (-> 2.1 vs. using open-weight LLM)
- [ ] Calculator tool (-> 5.3.6)


## ToDos

- [ ] Declare cost of data processing (must be present in `scripts/evaluate.py` -> "data_flops")
- [ ] Ensure model uses the correct output format required for scoring (-> 2.1)
- [ ] Ensure reproducibility (-> 2.1)


## Training

Each step should be one command. At the end they are combined in the experiment runner

### 1. Data for Pre-Training
Hyperparameters:
- Which datasets to select (how much of each)
- Selection filter via python functions (e.g. via open-weight model)
=> Only deleting data, no new

### 2. Tokenizer
Is fixed

### 3. Pretraining
Hyperparameters:
- Endless list of parameters for model, e.g. depth, width, etc.
- Endless list of parameters for optimization, e.g. learning rate, weight decay, etc.

### 4. Supervised Fine-Tuning
Hyperparameters:
- Data selection
- Endless list of parameters for optimization, e.g. learning rate, weight decay, etc.

### 5. Reinforcement Learning
Hyperparameters:
- How many tokens of *math* & *code* to train on

### 6. Evaluation and inference
Is fixed


1. Define FLOP distribution via papers (-> J & Nikl)
2. Define Epochs per stage via papers (-> J & Nikl)
3. PARALLEL
   - Data pretraining (-> J & Nikl)
   - Data ratio SFT and RL (-> Nikola)
4. Model architecture (-> J & Nikl)
5. Train final model (-> J & Nikl)


Data
    Pretraining
    SFT
    RL
Model Architecture vs Dataset size

FLOP Distribution
Epoch vs Dataset size
