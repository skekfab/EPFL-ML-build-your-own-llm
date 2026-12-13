"""
Evaluate every N-th RL checkpoint and accumulate scores into a JSON file.

Usage:
    python runs/rl_mixture/rl_plot_over_time.py --model-tag rl_90_10 --granularity 20
    python runs/rl_mixture/rl_plot_over_time.py --model-tag rl_90_10 --granularity 20 --output results/rl_over_time.json
    python runs/rl_mixture/rl_plot_over_time.py --model-tag rl_90_10 --granularity 20 --max-step 200
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def find_checkpoint_steps(checkpoint_dir: str) -> list[int]:
    """Return sorted list of steps that have a checkpoint file."""
    files = os.listdir(checkpoint_dir)
    steps = []
    for f in files:
        m = re.match(r"model_(\d+)\.pt$", f)
        if m:
            steps.append(int(m.group(1)))
    return sorted(steps)


def run_evaluate(model_spec: str, tmp_output: str) -> dict | None:
    """Run scripts.evaluate for one checkpoint and return parsed summary, or None on failure."""
    cmd = [
        sys.executable, "-m", "scripts.evaluate",
        "--model", model_spec,
        "--output", tmp_output,
    ]
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"  [warn] evaluate failed for {model_spec} (exit {result.returncode})", file=sys.stderr)
        return None
    with open(tmp_output, "r", encoding="utf-8") as f:
        data = json.load(f)
    summary = data["summary"]
    return {
        "code": summary["families"].get("code", 0.0),
        "math": summary["families"].get("math", 0.0),
        "final_score": summary["final_score"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RL checkpoints over training time")
    parser.add_argument("--model-tag", required=True, help="RL model tag, e.g. rl_90_10")
    parser.add_argument("--granularity", type=int, required=True,
                        help="Evaluate every N steps (must divide the available checkpoint steps evenly)")
    parser.add_argument("--max-step", type=int, default=None,
                        help="Stop after this step (inclusive). Default: all available checkpoints.")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to the output JSON file (default: student_results/rl_mixture/rl_over_time.json)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip steps already present in the output file")
    args = parser.parse_args()

    base_dir = os.environ.get("NANOCHAT_BASE_DIR")
    if base_dir is None:
        sys.exit("Error: NANOCHAT_BASE_DIR environment variable is not set")
    checkpoint_dir = os.path.join(base_dir, "chatrl_checkpoints", args.model_tag)

    if not os.path.isdir(checkpoint_dir):
        sys.exit(f"Checkpoint directory not found: {checkpoint_dir}")

    all_steps = find_checkpoint_steps(checkpoint_dir)
    if not all_steps:
        sys.exit(f"No checkpoints found in {checkpoint_dir}")

    target_steps = [s for s in all_steps if s % args.granularity == 0]
    if args.max_step is not None:
        target_steps = [s for s in target_steps if s <= args.max_step]

    if not target_steps:
        sys.exit(f"No checkpoints at multiples of {args.granularity} found in {checkpoint_dir}")

    output_path = args.output or os.path.join(
        Path(__file__).resolve().parents[2], "student_results", "rl_mixture", "rl_over_time.json"
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    results: dict[str, dict] = {}
    if args.resume and os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        print(f"Resuming: {len(results)} steps already in {output_path}")

    already_done = {int(k) for k in results}
    pending = [s for s in target_steps if s not in already_done]
    print(f"Steps to evaluate: {pending}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_out = os.path.join(tmp, "eval_result.json")
        for step in pending:
            model_spec = f"rl:{args.model_tag}:{step}"
            print(f"\n--- Step {step} ({model_spec}) ---")
            scores = run_evaluate(model_spec, tmp_out)
            if scores is not None:
                results[str(step)] = scores
                # Write incrementally so a crash doesn't lose progress
                with open(output_path, "w", encoding="utf-8") as f:
                    ordered = {k: results[k] for k in sorted(results, key=int)}
                    json.dump(ordered, f, indent=2)
                print(f"  code={scores['code']:.4f}  math={scores['math']:.4f}  final={scores['final_score']:.4f}")

    print(f"\nDone. Results written to {output_path}")


if __name__ == "__main__":
    main()