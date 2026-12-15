"""
Count the total number of tokens in pretraining, SFT, and RL datasets using the project tokenizer.

Pretraining work is distributed at row-group granularity; SFT/RL at line-chunk granularity.
MPS/GPU is not used — BPE tokenization is CPU-only.

Usage:
    python -m student_code.pretraining_experiments.token_counter
    python -m student_code.pretraining_experiments.token_counter --path nanochat_output --workers 8
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from multiprocessing import Pool, cpu_count

import pyarrow.parquet as pq
import questionary
from tqdm import tqdm

from nanochat.dataset import list_sources, list_parquet_files, data_dir


def _sft_data_dir() -> str:
    return os.path.join(data_dir(), "sft")


def _rl_data_dir() -> str:
    return os.path.join(data_dir(), "rl")


def _list_sources_in(directory: str) -> list[str]:
    if not os.path.exists(directory):
        return []
    return sorted(n for n in os.listdir(directory) if os.path.exists(os.path.join(directory, n, "manifest.json")))


def list_sft_sources() -> list[str]:
    return _list_sources_in(_sft_data_dir())


def list_rl_sources() -> list[str]:
    return _list_sources_in(_rl_data_dir())


def list_jsonl_files(name: str, split: str, base_dir: str | None = None) -> list[str]:
    assert split in ("train", "val"), "split must be 'train' or 'val'"
    d = base_dir if base_dir is not None else _sft_data_dir()
    path = os.path.join(d, name, f"{split}.jsonl")
    return [path] if os.path.exists(path) else []


@dataclass
class RowGroupTask:
    source: str
    file: str
    row_group: int
    n_rows: int


@dataclass
class JsonlTask:
    source: str
    file: str
    byte_offset: int
    n_rows: int


def _build_pretrain_tasks(sources: list[str]) -> list[RowGroupTask]:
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


def _build_jsonl_tasks(sources: list[str], base_dir: str, chunk_size: int = 5000) -> list[JsonlTask]:
    tasks = []
    for source in sources:
        for path in list_jsonl_files(source, "train", base_dir=base_dir):
            with open(path, "rb") as f:
                chunk_start = 0
                count = 0
                while True:
                    line = f.readline()
                    if not line:
                        if count > 0:
                            tasks.append(JsonlTask(source=source, file=path,
                                                   byte_offset=chunk_start, n_rows=count))
                        break
                    count += 1
                    if count == chunk_size:
                        tasks.append(JsonlTask(source=source, file=path,
                                               byte_offset=chunk_start, n_rows=count))
                        chunk_start = f.tell()
                        count = 0
    return tasks


_tokenizer = None  # one instance per worker process, loaded by the pool initializer


def _init_worker() -> None:
    global _tokenizer
    from nanochat.tokenizer import get_tokenizer
    _tokenizer = get_tokenizer()


def _count_pretrain_batch(args: tuple[list[tuple[str, int]], int]) -> dict[str, list[int]]:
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


def _count_jsonl_batch(args: tuple[list[tuple[str, int, int]], int, int]) -> dict[str, list[int]]:
    assert _tokenizer is not None
    task_list, _, max_tokens = args
    result: dict[str, list[int]] = {}
    for path, byte_offset, n_rows in task_list:
        source = os.path.basename(os.path.dirname(path))
        with open(path, "rb") as f:
            f.seek(byte_offset)
            convs = [json.loads(f.readline()) for _ in range(n_rows)]
        tokens = sum(len(_tokenizer.render_conversation(c, max_tokens=max_tokens)[0]) for c in convs)
        entry = result.setdefault(source, [0, 0])
        entry[0] += tokens
        entry[1] += n_rows
    return result


def _run_pool(
    tasks: list,
    worker_fn,
    workers: int,
    tiktoken_threads: int,
    desc: str,
    sources: list[str],
    progress_steps: int = 100,
    work_extra: tuple = (),
) -> dict[str, list[int]]:
    total_docs = sum(t.n_rows for t in tasks)

    if isinstance(tasks[0], RowGroupTask):
        items = [(t.file, t.row_group) for t in tasks]
    else:
        items = [(t.file, t.byte_offset, t.n_rows) for t in tasks]

    n_batches = max(workers, min(progress_steps, len(items)))
    batch_size = max(1, len(items) // n_batches)
    batches = [items[i:i + batch_size] for i in range(0, len(items), batch_size)]
    work = [(b, tiktoken_threads, *work_extra) for b in batches]

    totals: dict[str, list[int]] = {s: [0, 0] for s in sources}
    bar_fmt = "{l_bar}{bar}| {n_fmt}/{total_fmt} docs [{elapsed}<{remaining}, {rate_fmt}]{postfix}"

    with Pool(processes=workers, initializer=_init_worker) as pool:
        with tqdm(total=total_docs, unit="doc", bar_format=bar_fmt,
                  dynamic_ncols=True, desc=desc) as bar:
            for batch_result in pool.imap_unordered(worker_fn, work):
                batch_docs = 0
                for src, (tokens, docs) in batch_result.items():
                    if src in totals:
                        totals[src][0] += tokens
                        totals[src][1] += docs
                    batch_docs += docs
                bar.update(batch_docs)
                bar.set_postfix({s: f"{totals[s][0] / 1e9:.3f}B" for s in sources})

    return totals


def count_tokens(pretrain_sources: list[str], sft_sources: list[str], rl_sources: list[str], workers: int, max_tokens: int = 1024) -> None:
    tiktoken_threads = max(1, cpu_count() // workers)
    all_totals: dict[str, dict[str, list[int]]] = {}

    if pretrain_sources:
        tasks = _build_pretrain_tasks(pretrain_sources)
        if not tasks:
            print("No parquet files found for selected pretraining sources.")
        else:
            print("\nPretraining:")
            for src in pretrain_sources:
                src_tasks = [t for t in tasks if t.source == src]
                print(f"  {src:20s}  {len({t.file for t in src_tasks})} files  "
                      f"{len(src_tasks)} row groups  {sum(t.n_rows for t in src_tasks):>10,} docs")
            print(f"\n  Workers: {workers}  ×  {tiktoken_threads} tokenizer threads\n")
            all_totals["Pretraining"] = _run_pool(
                tasks, _count_pretrain_batch, workers, tiktoken_threads, "Pretraining", pretrain_sources,
            )

    if sft_sources:
        tasks = _build_jsonl_tasks(sft_sources, _sft_data_dir())
        if not tasks:
            print("No JSONL files found for selected SFT sources.")
        else:
            print("\nSFT:")
            for src in sft_sources:
                src_tasks = [t for t in tasks if t.source == src]
                print(f"  {src:20s}  {len(src_tasks)} chunks  "
                      f"{sum(t.n_rows for t in src_tasks):>10,} docs")
            print(f"\n  Workers: {workers}  ×  {tiktoken_threads} tokenizer threads\n")
            all_totals["SFT"] = _run_pool(
                tasks, _count_jsonl_batch, workers, tiktoken_threads, "SFT", sft_sources,
                work_extra=(max_tokens,),
            )

    if rl_sources:
        tasks = _build_jsonl_tasks(rl_sources, _rl_data_dir())
        if not tasks:
            print("No JSONL files found for selected RL sources.")
        else:
            print("\nRL:")
            for src in rl_sources:
                src_tasks = [t for t in tasks if t.source == src]
                print(f"  {src:20s}  {len(src_tasks)} chunks  "
                      f"{sum(t.n_rows for t in src_tasks):>10,} docs")
            print(f"\n  Workers: {workers}  ×  {tiktoken_threads} tokenizer threads\n")
            all_totals["RL"] = _run_pool(
                tasks, _count_jsonl_batch, workers, tiktoken_threads, "RL", rl_sources,
                work_extra=(max_tokens,),
            )

    print()
    grand_tokens = 0
    for kind, totals in all_totals.items():
        kind_tokens = sum(v[0] for v in totals.values())
        grand_tokens += kind_tokens
        print(f"  ── {kind} ──")
        for src, (t, d) in totals.items():
            print(f"  {src:20s}  {t:>15,} tokens  ({t / 1e9:.3f}B)  avg {t / max(d, 1):,.0f} tok/doc")
        if len(totals) > 1:
            print(f"  {'subtotal':20s}  {kind_tokens:>15,} tokens  ({kind_tokens / 1e9:.3f}B)")
        print()

    if len(all_totals) > 1:
        print(f"  {'TOTAL':20s}  {grand_tokens:>15,} tokens  ({grand_tokens / 1e9:.3f}B)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Count tokens in pretraining, SFT, and RL datasets.")
    parser.add_argument("--workers", type=int, default=min(cpu_count(), 8),
                        help="worker processes (default: min(cpu_count, 8))")
    parser.add_argument("--path", type=str, default=None,
                        help="path to the data directory (overrides NANOCHAT_BASE_DIR)")
    args = parser.parse_args()

    if args.path is not None:
        os.environ["NANOCHAT_BASE_DIR"] = os.path.abspath(args.path)

    pretrain_available = list_sources()
    sft_available = list_sft_sources()
    rl_available = list_rl_sources()

    if not pretrain_available and not sft_available and not rl_available:
        print("No built sources found. Run: python -m scripts.prepare_data --config <config>")
        sys.exit(1)

    choices: list = []
    if pretrain_available:
        choices.append(questionary.Separator("── Pretraining ──"))
        choices.extend(questionary.Choice(title=s, value=("pretrain", s)) for s in pretrain_available)
    if sft_available:
        choices.append(questionary.Separator("── SFT ──"))
        choices.extend(questionary.Choice(title=s, value=("sft", s)) for s in sft_available)
    if rl_available:
        choices.append(questionary.Separator("── RL ──"))
        choices.extend(questionary.Choice(title=s, value=("rl", s)) for s in rl_available)

    selected = questionary.checkbox("Select sources to count:", choices=choices).ask()
    if not selected:
        sys.exit(0)

    selected_pretrain = [name for kind, name in selected if kind == "pretrain"]
    selected_sft = [name for kind, name in selected if kind == "sft"]
    selected_rl = [name for kind, name in selected if kind == "rl"]

    max_tokens = 1024
    if selected_sft:
        answer = questionary.text(
            "Tokenizer max token limit:",
            default="1024",
            validate=lambda v: v.isdigit() and int(v) > 0 or "Enter a positive integer",
        ).ask()
        if answer is None:
            sys.exit(0)
        max_tokens = int(answer)

    count_tokens(selected_pretrain, selected_sft, selected_rl, args.workers, max_tokens)


if __name__ == "__main__":
    main()
