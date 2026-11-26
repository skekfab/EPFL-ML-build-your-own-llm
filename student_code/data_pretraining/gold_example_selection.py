"""
Gold example selection tool for pretraining datasets.

Browse random samples and pick examples to save as JSON or parquet.
Select a dataset, choose an output format and path, then accept or reject
each sample. When you quit, all accepted examples are written to the file.

Usage:
    python student_code/1-data-pretraining/similarity/gold_example_selection.py
    python student_code/1-data-pretraining/similarity/gold_example_selection.py --source fineweb
"""

import argparse
import json
import os
import random
import shutil
import sys
import textwrap
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.parquet as pq
import questionary
from nanochat.dataset import list_sources, list_parquet_files  # noqa: E402

PREVIEW_CHARS = 3000


# -----------------------------------------------------------------------------
# Pretraining index (parquet)

@dataclass
class DocIndex:
    """Points to one document inside a parquet file."""
    file: str
    row_group: int
    row: int


def build_pretrain_index(source: str) -> list[DocIndex]:
    files = list_parquet_files(source, "train")
    if not files:
        print(f"No parquet files found for '{source}'. Did you run prepare_data?")
        sys.exit(1)
    index = []
    for path in files:
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            n_rows = pf.metadata.row_group(rg).num_rows
            for row in range(n_rows):
                index.append(DocIndex(path, rg, row))
    return index


def fetch_full_doc(doc: DocIndex) -> dict:
    """Fetch all columns for a document, plus source location identifiers."""
    pf = pq.ParquetFile(doc.file)
    table = pf.read_row_group(doc.row_group)
    row_data = {col: table.column(col)[doc.row].as_py() for col in table.schema.names}
    return {
        "_source_file": os.path.relpath(doc.file),
        "_row_group": doc.row_group,
        "_row": doc.row,
        **row_data,
    }


# -----------------------------------------------------------------------------
# Display

def show_sample(text: str, i: int, total: int, accepted: int) -> None:
    width = shutil.get_terminal_size().columns
    sep = "─" * width
    print(f"\n{sep}")
    print(f"  Sample {i:,} / {total:,}   |   {len(text):,} chars   |   ~{len(text) // 5:,} words   |   Accepted: {accepted}")
    print(sep)
    preview = text[:PREVIEW_CHARS]
    paragraphs = preview.split("\n")
    rendered = "\n".join(
        textwrap.fill(p, width=width) if p.strip() else ""
        for p in paragraphs
    )
    print(rendered)
    if len(text) > PREVIEW_CHARS:
        print(f"\n  ... [{len(text) - PREVIEW_CHARS:,} more chars not shown]")


# -----------------------------------------------------------------------------
# Selection

def _browse_select(name: str, seed: int) -> list[dict]:
    """Browse samples in selection mode. Returns all accepted examples with full data."""
    print(f"\nIndexing '{name}' (reading metadata only, no text loaded)...")
    index = build_pretrain_index(name)
    random.seed(seed)
    random.shuffle(index)
    total = len(index)
    print(f"Found {total:,} documents.")
    accepted: list[dict] = []
    for i, doc in enumerate(index, 1):
        full_doc = fetch_full_doc(doc)
        show_sample(full_doc.get("text", ""), i, total, len(accepted))
        action = questionary.select(
            f"Sample {i:,} / {total:,}  [accepted: {len(accepted)}]",
            choices=["Reject", "Accept", "Quit"],
        ).ask()
        if action is None or action == "Quit":
            break
        if action == "Accept":
            accepted.append(full_doc)
    return accepted


# -----------------------------------------------------------------------------
# Main

def main() -> None:
    parser = argparse.ArgumentParser(description="Browse pretraining datasets and pick gold examples.")
    parser.add_argument("--source", type=str, default=None, help="source name (skips interactive selection)")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    args = parser.parse_args()

    sources = list_sources()
    if not sources:
        print("No built sources found. Run: python -m scripts.prepare_data --config <config>")
        sys.exit(1)

    if args.source:
        if args.source not in sources:
            print(f"Source '{args.source}' not found. Available: {', '.join(sources)}")
            sys.exit(1)
        name = args.source
    else:
        choices = [questionary.Choice(title=s, value=s) for s in sources]
        name = questionary.select("Select a pretraining dataset:", choices=choices).ask()
        if name is None:
            print("\nDone.")
            return

    fmt = questionary.select(
        "Output format:",
        choices=["JSON", "Parquet"],
    ).ask()
    if fmt is None:
        print("\nDone.")
        return

    ext = ".json" if fmt == "JSON" else ".parquet"
    output_path = questionary.text(
        "Output file path:",
        default=f"gold_examples__{name}{ext}",
    ).ask()
    if output_path is None:
        print("\nDone.")
        return

    accepted = _browse_select(name, args.seed)

    if accepted:
        if fmt == "JSON":
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(accepted, f, indent=2, ensure_ascii=False)
        else:
            table = pa.Table.from_pylist(accepted)
            pq.write_table(table, output_path)
        print(f"\nSaved {len(accepted)} gold example(s) to '{output_path}'.")
    else:
        print("\nNo examples accepted.")

    print("\nDone.")


if __name__ == "__main__":
    main()
