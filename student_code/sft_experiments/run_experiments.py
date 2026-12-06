import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
CONFIG = EXPERIMENT_DIR / "mixtures.json"
LOG_DIR = EXPERIMENT_DIR / "logs"
RESULTS_DIR = ROOT / "results"

LOG_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Override in PowerShell with $env:MODEL_TAG = "your_checkpoint_tag"
MODEL_TAG = os.environ.get("MODEL_TAG", "d4")

with open(CONFIG, encoding="utf-8") as f:
    experiments = json.load(f)


def run_and_log(command, log_path):
    print(f"Running: {' '.join(command)}")
    with open(log_path, "w", encoding="utf-8") as log:
        subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


for name, experiment in experiments.items():
    print(f"\n===== Experiment: {name} =====")

    output_tag = f"{MODEL_TAG}_sft_{name}"

    sft_command = [
        "uv", "run", "python", "-m", "scripts.chat_sft",
        f"--model-tag={MODEL_TAG}",
        f"--output-tag={output_tag}",
        f"--mixture={experiment['mixture']}",
        "--device-batch-size=32",
        "--val-every=0",
        "--save-every=25",
    ]

    run_and_log(sft_command, LOG_DIR / f"{name}.log")

    eval_command = [
        "uv", "run", "python", "-m", "scripts.evaluate",
        "--model", f"sft:{output_tag}",
        "--output", str(RESULTS_DIR / f"{output_tag}.json"),
    ]

    run_and_log(eval_command, LOG_DIR / f"{name}_eval.log")

    print(f"Finished: {name}")

print("\nAll SFT experiments and evaluations completed.")
