"""
Calculate the distribution of cosine similarities between dataset documents
and gold examples, then save a histogram with document and token counts per bin.

For each document in the dataset, the script computes the average cosine
similarity to the top-5 most similar gold example embeddings. The resulting
distribution is saved as a CSV with columns: bin_start, bin_end, doc_count, token_count.

Usage:
    python student_code/pretraining_experiments/calculate_embedding_distribution.py \
        --embeddings student_data/embeddings/fineweb_embeddings.parquet \
        --gold student_data/gold_examples/gold_examples__fineweb.json
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from model2vec import StaticModel
from tqdm import tqdm

from nanochat.tokenizer import get_tokenizer

MODEL_ID = "minishlab/blink-8M"

_ROOT = Path(__file__).parent / ".." / ".."
SIMILARITIES_DIR = _ROOT / "student_data" / "similarities"
BINS = np.linspace(-1.0, 1.0, 2001)  # 2000 buckets, 0.001 resolution


def load_gold_texts(gold_path: str) -> list[str]:
    with open(gold_path, encoding="utf-8") as f:
        examples = json.load(f)
    return [ex["text"] for ex in examples]


def _normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vecs / norms


def compute_similarities_and_tokens(
    embeddings_path: str,
    gold_embeddings: np.ndarray,
    tokenizer,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (per-doc avg cosine similarity, per-doc token count)."""
    gold_norm = _normalize(gold_embeddings)

    pf = pq.ParquetFile(embeddings_path)
    total_rows = pf.metadata.num_rows

    all_sims: list[np.ndarray] = []
    all_token_counts: list[np.ndarray] = []

    with tqdm(total=total_rows, unit="doc", desc=Path(embeddings_path).name) as bar:
        for batch in pf.iter_batches(columns=["text", "embedding"]):
            texts = batch.column("text").to_pylist()
            docs = np.array(batch.column("embedding").to_pylist(), dtype=np.float32)
            doc_norm = _normalize(docs)

            # Calculate the cosine similarity (since all vectors are normalized, this is just the dot product)
            # The similiarity to the gold examples is taken as the average similarity to the top 5 examples
            k = 5
            sims = doc_norm @ gold_norm.T
            top_k = np.sort(sims, axis=1)[:, -k:]
            all_sims.append(top_k.mean(axis=1))

            token_ids = tokenizer.encode(texts)
            all_token_counts.append(
                np.array([len(ids) for ids in token_ids], dtype=np.int64)
            )
            bar.update(len(docs))

    return np.concatenate(all_sims), np.concatenate(all_token_counts)


def save_histogram(
    embeddings_path: str,
    similarities: np.ndarray,
    token_counts: np.ndarray,
    output: str | None = None,
) -> Path:
    if output is not None:
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
    else:
        SIMILARITIES_DIR.mkdir(parents=True, exist_ok=True)
        stem = Path(embeddings_path).stem
        out = SIMILARITIES_DIR / f"{stem}_histogram.csv"

    counts, _ = np.histogram(similarities, bins=BINS)

    bin_indices = np.clip(np.digitize(similarities, BINS) - 1, 0, len(BINS) - 2)
    token_count_per_bin = np.bincount(
        bin_indices, weights=token_counts.astype(np.float64), minlength=len(BINS) - 1
    ).astype(np.int64)

    rows = np.column_stack([BINS[:-1], BINS[1:], counts, token_count_per_bin])
    np.savetxt(
        out, rows,
        delimiter=",",
        fmt=["%.3f", "%.3f", "%d", "%d"],
        header="bin_start,bin_end,doc_count,token_count",
        comments="",
    )
    return out


def plot_histogram(similarities: np.ndarray, label: str) -> None:
    _, ax = plt.subplots(figsize=(10, 5))
    ax.hist(similarities, bins=BINS.tolist(), edgecolor="black", alpha=0.75)
    ax.set_xlabel("Average cosine similarity to gold examples")
    ax.set_ylabel("Document count")
    ax.set_title(f"Similarity distribution — {label}  (n={len(similarities):,})")
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute per-document cosine similarity to gold examples and save the distribution."
    )
    parser.add_argument("--embeddings", required=True, help="path to the embeddings parquet file")
    parser.add_argument("--gold", required=True, help="path to the gold examples JSON file")
    parser.add_argument("--output", default=None, metavar="PATH", help="output path for the histogram CSV (default: student_data/similarities/<dataset>_histogram.csv)")
    args = parser.parse_args()

    print(f"Loading gold examples from '{args.gold}'...")
    gold_texts = load_gold_texts(args.gold)
    print(f"  {len(gold_texts)} gold examples found.")

    print("Loading embedding model...")
    model = StaticModel.from_pretrained(MODEL_ID)

    print("Embedding gold examples...")
    gold_embeddings = np.array(
        model.encode(gold_texts, show_progress_bar=False),
        dtype=np.float32,
    )

    print("Loading tokenizer...")
    tokenizer = get_tokenizer()

    similarities, token_counts = compute_similarities_and_tokens(
        args.embeddings, gold_embeddings, tokenizer
    )

    label = Path(args.embeddings).stem
    print(f"\nSimilarity stats for '{label}':")
    print(f"  n={len(similarities):,}  min={similarities.min():.4f}  max={similarities.max():.4f}"
          f"  mean={similarities.mean():.4f}  std={similarities.std():.4f}")
    print(f"  total tokens: {token_counts.sum():,}")

    saved = save_histogram(args.embeddings, similarities, token_counts, args.output)
    print(f"  Saved to {saved}")

    plot_histogram(similarities, label)


if __name__ == "__main__":
    main()