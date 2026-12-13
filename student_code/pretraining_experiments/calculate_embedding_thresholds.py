"""
Calculate the similarity threshold needed to reach a target token count per dataset.

Reads the pre-computed similarity histogram CSVs and finds the lowest threshold
such that the cumulative tokens from [threshold, 1.0] >= target. When the bin
resolution prevents an exact match, the threshold is rounded down to the bin_start
(i.e. the full bin is included), so the real dataset will have >= target tokens.

Usage:
    python student_code/pretraining_experiments/calculate_embedding_thresholds.py \
        --total-tokens 10_000_000_000 \
        --fineweb 60 --finemath 20 --codeparrot 20
"""

import argparse
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).parent / ".." / ".."
_SIMILARITIES_DIR = _ROOT / "student_data" / "similarities"

_HISTOGRAMS = {
    "fineweb":    _SIMILARITIES_DIR / "fineweb_embeddings_histogram.csv",
    "finemath":   _SIMILARITIES_DIR / "finemath_embeddings_histogram.csv",
    "codeparrot": _SIMILARITIES_DIR / "codeparrot_embeddings_histogram.csv",
}


def find_threshold(csv_path: Path, target_tokens: int) -> tuple[float, int, int, str | None]:
    """Return (threshold, approx_tokens_kept, total_available, warning_or_None)."""
    data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
    bin_starts   = data[:, 0]
    token_counts = data[:, 3].astype(np.int64)
    total_available = int(token_counts.sum())

    # Accumulate from the high-similarity end downward
    cumulative = np.cumsum(token_counts[::-1])[::-1]  # tokens from bin_start[i] to 1.0

    # First bin where cumulative tokens >= target — use its bin_start as threshold
    indices = np.where(cumulative >= target_tokens)[0]
    if len(indices) == 0:
        warning = f"target {target_tokens:,} exceeds total available tokens {total_available:,} — using threshold -1.0"
        return -1.0, total_available, total_available, warning

    idx = indices[-1]  # lowest bin_start that still gives >= target
    return float(bin_starts[idx]), int(cumulative[idx]), total_available, None


def _parse_tokens(value: str) -> float:
    suffixes = {"k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12}
    value = value.replace("_", "")
    if value[-1].lower() in suffixes:
        return float(value[:-1]) * suffixes[value[-1].lower()]
    return float(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Find similarity thresholds for target token counts.")
    parser.add_argument("--total-tokens", type=_parse_tokens, required=True, metavar="N",
                        help="Total token budget (e.g. 5.72B, 10_000_000_000)")
    parser.add_argument("--fineweb",    type=float, required=True, metavar="PCT",
                        help="Percentage of tokens from FineWeb (0-100)")
    parser.add_argument("--finemath",   type=float, required=True, metavar="PCT",
                        help="Percentage of tokens from FineMath (0-100)")
    parser.add_argument("--codeparrot", type=float, required=True, metavar="PCT",
                        help="Percentage of tokens from CodeParrot (0-100)")
    args = parser.parse_args()

    total = int(args.total_tokens)
    pcts = {"fineweb": args.fineweb, "finemath": args.finemath, "codeparrot": args.codeparrot}

    if abs(sum(pcts.values()) - 100.0) > 1e-6:
        raise ValueError(f"Percentages must sum to 100, got {sum(pcts.values())}")

    print(f"Total token budget: {total:,}\n")
    print(f"{'Dataset':<12} {'Available tokens':>18} {'Target tokens':>16} {'Threshold':>10} {'Approx tokens kept':>20} {'% used':>7}")
    print("-" * 87)
    warnings = []
    for name, pct in pcts.items():
        target = int(total * pct / 100)
        threshold, kept, available, warning = find_threshold(_HISTOGRAMS[name], target)
        if warning:
            warnings.append(f"WARNING ({name}): {warning}")
        print(f"{name:<12} {available:>18,} {target:>16,} {threshold:>10.3f} {kept:>20,} {kept / available * 100:>6.1f}%")

    if warnings:
        print()
        for w in warnings:
            print(w)


if __name__ == "__main__":
    main()