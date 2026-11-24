"""
Count the total number of tokens in pretraining datasets using the project tokenizer.

Work is distributed at row-group granularity (finer than file-level) for a smooth
progress bar. MPS/GPU is not used — BPE tokenization is CPU-only.

Usage:
    python student_code/1-data-pretraining/token_counter.py
    python student_code/1-data-pretraining/token_counter.py --sources finemath,codeparrot --workers 8
"""

import argparse
import sys
from dataclasses import dataclass
from multiprocessing import Pool, cpu_count

import pyarrow.parquet as pq
import questionary
from tqdm import tqdm

from nanochat.dataset import list_sources, list_parquet_files


@dataclass
class RowGroupTask:
    source: str
    file: str
    row_group: int
    n_rows: int  # from metadata, used for progress accounting


def _build_tasks(sources: list[str]) -> list[RowGroupTask]:
    tasks = []
    for source in sources:
        for path in list_parquet_files(source, "train"):
            pf = pq.ParquetFile(path)
            for rg in range(pf.num_row_groups):
                tasks.append(RowGroupTask(
                    source=source,
                    file=path,
                    row_group=rg,
                    n_rows=pf.metadata.row_group(rg).num_rows,
                ))
    return tasks


_tokenizer = None  # one instance per worker process, loaded by the pool initializer


def _init_worker() -> None:
    global _tokenizer
    from nanochat.tokenizer import get_tokenizer
    _tokenizer = get_tokenizer()


def _count_batch(args: tuple[list[tuple[str, int]], int]) -> dict[str, list[int]]:
    """Worker: tokenize a batch of (file, row_group) pairs. Returns {source: [tokens, docs]}."""
    assert _tokenizer is not None
    rg_list, tiktoken_threads = args
    result: dict[str, list[int]] = {}
    for path, rg_idx in rg_list:
        source = path.split("/data/")[1].split("/")[0]
        texts = pq.ParquetFile(path).read_row_group(rg_idx, columns=["text"]).column("text").to_pylist()
        ids = _tokenizer.encode(texts, num_threads=tiktoken_threads)
        entry = result.setdefault(source, [0, 0])
        entry[0] += sum(len(t) for t in ids)
        entry[1] += len(texts)
    return result


def count_tokens(sources: list[str], workers: int, progress_steps: int = 100) -> None:
    tasks = _build_tasks(sources)
    if not tasks:
        print("No parquet files found. Did you run prepare_data?")
        sys.exit(1)

    total_docs = sum(t.n_rows for t in tasks)
    tiktoken_threads = max(1, cpu_count() // workers)

    print()
    for src in sources:
        src_tasks = [t for t in tasks if t.source == src]
        src_docs = sum(t.n_rows for t in src_tasks)
        print(f"  {src:20s}  {len({t.file for t in src_tasks})} files  "
              f"{len(src_tasks)} row groups  {src_docs:>10,} docs")
    print(f"\n  Workers : {workers}  ×  {tiktoken_threads} tiktoken threads\n")

    # batch row groups into ~progress_steps chunks to bound overhead and progress-bar resolution
    rg_pairs = [(t.file, t.row_group) for t in tasks]
    n_batches = max(workers, min(progress_steps, len(rg_pairs)))
    batch_size = max(1, len(rg_pairs) // n_batches)
    batches = [rg_pairs[i:i + batch_size] for i in range(0, len(rg_pairs), batch_size)]

    work = [(b, tiktoken_threads) for b in batches]
    totals: dict[str, list[int]] = {s: [0, 0] for s in sources}  # [tokens, docs]

    with Pool(processes=workers, initializer=_init_worker) as pool:
        bar_fmt = "{l_bar}{bar}| {n_fmt}/{total_fmt} docs [{elapsed}<{remaining}, {rate_fmt}]{postfix}"
        with tqdm(total=total_docs, unit="doc", bar_format=bar_fmt, dynamic_ncols=True) as bar:
            for batch_result in pool.imap_unordered(_count_batch, work):
                batch_docs = 0
                for src, (tokens, docs) in batch_result.items():
                    totals[src][0] += tokens
                    totals[src][1] += docs
                    batch_docs += docs
                bar.update(batch_docs)
                bar.set_postfix({s: f"{totals[s][0] / 1e9:.3f}B" for s in sources})

    print()
    grand_tokens, grand_docs = 0, 0
    for src in sources:
        t, d = totals[src]
        grand_tokens += t
        grand_docs += d
        print(f"  {src:20s}  {t:>15,} tokens  ({t / 1e9:.3f}B)  avg {t / max(d, 1):,.0f} tok/doc")
    if len(sources) > 1:
        print(f"  {'TOTAL':20s}  {grand_tokens:>15,} tokens  ({grand_tokens / 1e9:.3f}B)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Count tokens in pretraining datasets.")
    parser.add_argument("--sources", type=str, default=None,
                        help="comma-separated source names (skips interactive selection)")
    parser.add_argument("--workers", type=int, default=min(cpu_count(), 8),
                        help="worker processes (default: min(cpu_count, 8))")
    args = parser.parse_args()

    available = list_sources()
    if not available:
        print("No built sources found. Run: python -m scripts.prepare_data --config <config>")
        sys.exit(1)

    if args.sources:
        selected = [s.strip() for s in args.sources.split(",")]
    else:
        selected = questionary.checkbox(
            "Select pretraining sources to count:",
            choices=available,
        ).ask()
        if not selected:
            sys.exit(0)

    unknown = [s for s in selected if s not in available]
    if unknown:
        print(f"Unknown sources: {', '.join(unknown)}. Available: {', '.join(available)}")
        sys.exit(1)

    count_tokens(selected, args.workers)


if __name__ == "__main__":
    main()
