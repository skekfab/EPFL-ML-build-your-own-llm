"""
Load a checkpoint-evaluation JSON and plot code / math / final scores over training steps.

Usage:
    python runs/rl_mixture/plot_rl_over_time.py
    python runs/rl_mixture/plot_rl_over_time.py --input student_results/rl_mixture/rl_over_time.json
    python runs/rl_mixture/plot_rl_over_time.py --input results.json --output fig.pdf
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import scienceplots  # noqa: F401 – registers the 'science' style

plt.style.use(["ieee"])
plt.rcParams["text.usetex"] = True

_LABELS = {
    "final_score": "Total",
    "code":        "Code",
    "math":        "Math",
}

DEFAULT_INPUT = Path(__file__).resolve().parents[2] / "student_results" / "rl_mixture" / "rl_over_time.json"


def load_data(path: Path) -> tuple[list[int], dict[str, list[float]]]:
    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, dict[str, float]] = json.load(f)
    steps = sorted(raw.keys(), key=int)
    keys = list(_LABELS.keys())
    series: dict[str, list[float]] = {k: [] for k in keys}
    for s in steps:
        for k in keys:
            series[k].append(raw[s][k])
    return [int(s) for s in steps], series


def plot(
    steps: list[int],
    series: dict[str, list[float]],
    output: Path | None,
    grid: bool = True,
) -> None:
    fig, ax = plt.subplots()

    for key, values in series.items():
        ax.plot(steps, [v * 100 for v in values], label=_LABELS[key])

    ax.set_xlabel("Training Step")
    ax.set_ylabel(r"Accuracy (\%)")
    ymin, ymax = 10, 50
    ax.set_ylim(ymin, ymax)
    ax.yaxis.set_major_locator(plt.MultipleLocator(10))
    ax.set_xlim(0, 1000)
    ax.grid(grid)
    ax.legend()

    fig.tight_layout(pad=0.05)

    if output is None:
        plt.show()
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=300)
        print(f"Saved to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot RL checkpoint scores over training time")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="Path to the evaluation JSON (default: student_results/rl_mixture/rl_over_time.json)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output file path, e.g. fig.pdf or fig.png (default: show interactively)")
    parser.add_argument("--no-grid", dest="grid", action="store_false",
                        help="Disable grid (default: on)")
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Input file not found: {args.input}")

    steps, series = load_data(args.input)
    plot(steps, series, args.output, grid=args.grid)


if __name__ == "__main__":
    main()