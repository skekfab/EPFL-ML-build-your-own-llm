"""Plot cumulative embedding similarity distributions per dataset.

Usage:
    python plot_embedding_distribution.py [--sim-dir PATH] [--lower-bound FLOAT] [--upper-bound FLOAT] [--output PATH]

The script reads *_embeddings_histogram.csv files from --sim-dir, each with
columns bin_start, bin_end, doc_count, token_count. It produces one line per
dataset showing the cumulative percentage of tokens with similarity >= x (x on
the x-axis, descending from upper_bound to lower_bound).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401 – registers the 'science' style

plt.style.use(["ieee"])
plt.rcParams["text.usetex"] = True


def load_histogram(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["bin_mid"] = (df["bin_start"] + df["bin_end"]) / 2
    return df


def cumulative_from_right(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (bin_mid, cumulative_pct) sorted descending (1 → -1)."""
    df = df.sort_values("bin_mid", ascending=False).reset_index(drop=True)
    total = df["token_count"].sum()
    cum_pct = df["token_count"].cumsum() / total * 100
    return df["bin_mid"].to_numpy(), cum_pct.to_numpy()


def dataset_label(stem: str) -> str:
    """'codeparrot_embeddings_histogram' → 'codeparrot'."""
    return stem.replace("_embeddings_histogram", "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sim-dir",
        type=Path,
        default=Path("student_data/similarities"),
        help="Directory containing *_embeddings_histogram.csv files",
    )
    parser.add_argument(
        "--lower-bound",
        type=float,
        default=0.0,
        metavar="FLOAT",
        help="Lower bound for the x-axis (default: 0.0)",
    )
    parser.add_argument(
        "--upper-bound",
        type=float,
        default=1.0,
        metavar="FLOAT",
        help="Upper bound for the x-axis (default: 1.0)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Save figure to this path instead of showing it",
    )
    args = parser.parse_args()

    csv_files = sorted(args.sim_dir.glob("*_embeddings_histogram.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No histogram CSVs found in {args.sim_dir}")

    fig, ax = plt.subplots()

    for csv_path in csv_files:
        df = load_histogram(csv_path)
        x, y = cumulative_from_right(df)

        mask = (x >= args.lower_bound) & (x <= args.upper_bound)
        ax.plot(x[mask], y[mask], label=dataset_label(csv_path.stem))

    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel(r"Cumulative Percentage of Tokens")
    ax.set_xlim(left=args.upper_bound, right=args.lower_bound)
    ax.set_ylim(0, 100)
    ax.legend()

    fig.tight_layout()

    if args.output:
        fig.savefig(args.output, dpi=300)
        print(f"Saved to {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
