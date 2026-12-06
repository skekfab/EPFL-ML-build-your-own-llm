import json
from pathlib import Path

RESULTS_DIR = Path("results")

experiments = [
    "baseline",
    "math_focused",
    "code_focused",
    "balanced"
]

for name in experiments:
    path = RESULTS_DIR / f"d12_sft_{name}.json"

    if not path.exists():
        print(f"{name}: results not available yet")
        continue

    with open(path, encoding="utf-8") as f:
        result = json.load(f)

    print(f"\n{name}")
    print(json.dumps(result, indent=2))
