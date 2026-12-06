import json
import statistics
from pathlib import Path

from nanochat.common import get_base_dir
from nanochat.tokenizer import get_tokenizer

DATASETS = {
    "gsm8k": 4,
    "mbpp": 8,
    "tinygsm": 1,
    "smoltalk": 1,
}

# Utiliser la valeur "Inherited max_seq_len=..." affichée par chat_sft.py.
max_seq_len = int(input("Valeur max_seq_len du checkpoint : "))
row_capacity = max_seq_len + 1

data_root = Path(get_base_dir()) / "data" / "sft"
tokenizer = get_tokenizer()

results = {}

for name, epochs in DATASETS.items():
    path = data_root / name / "train.jsonl"

    if not path.exists():
        raise FileNotFoundError(f"Dataset introuvable : {path}")

    conversations = 0
    total_tokens = 0
    target_tokens = 0
    supervised_tokens = 0
    lengths = []

    print(f"Analyse de {name}...")

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            row = json.loads(line)

            if "messages" not in row:
                conversation = [
                    {"role": "user", "content": row["question"]},
                    {"role": "assistant", "content": row["answer"]},
                ]
            else:
                conversation = row

            ids, mask = tokenizer.render_conversation(
                conversation,
                max_tokens=row_capacity,
            )

            n_tokens = len(ids)
            n_targets = max(0, n_tokens - 1)

            # Même décalage que dans chat_sft.py : mask[1:] correspond aux targets.
            n_supervised = sum(mask[1:])

            conversations += 1
            total_tokens += n_tokens
            target_tokens += n_targets
            supervised_tokens += n_supervised
            lengths.append(n_tokens)

    results[name] = {
        "epochs": epochs,
        "conversations": conversations,
        "tokens": total_tokens,
        "targets": target_tokens,
        "supervised": supervised_tokens,
        "mean": statistics.mean(lengths),
        "median": statistics.median(lengths),
    }

print("\n========== STATISTIQUES PAR DATASET ==========")
print(
    f"{'Dataset':<12} {'Conversations':>13} {'Tokens':>12} "
    f"{'Supervisés':>12} {'Moyenne':>10} {'Médiane':>10}"
)

for name, r in results.items():
    print(
        f"{name:<12} {r['conversations']:>13,} {r['tokens']:>12,} "
        f"{r['supervised']:>12,} {r['mean']:>10.1f} {r['median']:>10.1f}"
    )

weighted_tokens = sum(r["tokens"] * r["epochs"] for r in results.values())
weighted_targets = sum(r["targets"] * r["epochs"] for r in results.values())
weighted_supervised = sum(r["supervised"] * r["epochs"] for r in results.values())
weighted_conversations = sum(r["conversations"] * r["epochs"] for r in results.values())

print("\n========== MÉLANGE SFT ACTUEL ==========")
print(f"Conversations pondérées : {weighted_conversations:,}")
print(f"Tokens rendus pondérés  : {weighted_tokens:,}")
print(f"Targets pondérés        : {weighted_targets:,}")
print(f"Tokens supervisés       : {weighted_supervised:,}")

print("\nParts dans les tokens supervisés :")
for name, r in results.items():
    share = 100 * r["supervised"] * r["epochs"] / weighted_supervised
    print(f"{name:<12} {share:6.2f} %")

print("\nParts dans les conversations :")
for name, r in results.items():
    share = 100 * r["conversations"] * r["epochs"] / weighted_conversations
    print(f"{name:<12} {share:6.2f} %")
