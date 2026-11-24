"""
Exploratory data analysis for pretraining, SFT, and RL datasets.

Streams random samples across the whole dataset without loading it all into RAM.

Usage:
    python student_code/1-data-pretraining/exploratory_data_analysis.py
"""

import argparse
import json
import os
import random
import sys
import textwrap
from dataclasses import dataclass

import pyarrow.parquet as pq
import questionary
from nanochat.common import get_base_dir
from nanochat.dataset import list_sources, list_parquet_files  # noqa: E402

WIDTH = 100
PREVIEW_CHARS = 3000

ROLE_LABELS = {"system": "SYSTEM", "user": "USER", "assistant": "ASSISTANT"}


# -----------------------------------------------------------------------------
# Source discovery

def _kind_dir(kind: str) -> str:
    base_dir: str = get_base_dir()  # type: ignore[assignment]
    base = os.path.join(base_dir, "data")
    return base if kind == "pretrain" else os.path.join(base, kind)


def list_sft_sources() -> list[str]:
    d = _kind_dir("sft")
    if not os.path.exists(d):
        return []
    return sorted(
        n for n in os.listdir(d)
        if os.path.exists(os.path.join(d, n, "manifest.json"))
    )


def list_rl_sources() -> list[str]:
    d = _kind_dir("rl")
    if not os.path.exists(d):
        return []
    return sorted(
        n for n in os.listdir(d)
        if os.path.exists(os.path.join(d, n, "manifest.json"))
    )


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


def fetch_text(doc: DocIndex) -> str:
    pf = pq.ParquetFile(doc.file)
    table = pf.read_row_group(doc.row_group, columns=["text"])
    return table.column("text")[doc.row].as_py()


# -----------------------------------------------------------------------------
# SFT / RL index (JSONL)

@dataclass
class ConvIndex:
    """Points to one conversation inside a JSONL file by byte offset."""
    file: str
    offset: int


def build_jsonl_index(path: str) -> list[ConvIndex]:
    index = []
    with open(path, "rb") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            if line.strip():
                index.append(ConvIndex(path, offset))
    return index


def _jsonl_train_path(name: str, kind: str) -> str:
    return os.path.join(_kind_dir(kind), name, "train.jsonl")


def build_conv_index(name: str, kind: str) -> list[ConvIndex]:
    path = _jsonl_train_path(name, kind)
    if not os.path.exists(path):
        print(f"No train.jsonl found for '{name}' ({kind}). Did you run prepare_data?")
        sys.exit(1)
    return build_jsonl_index(path)


def fetch_conversation(doc: ConvIndex) -> dict:
    with open(doc.file, "rb") as f:
        f.seek(doc.offset)
        line = f.readline()
    return json.loads(line)


# -----------------------------------------------------------------------------
# Display

def show_pretrain_sample(text: str, i: int, total: int) -> None:
    sep = "─" * WIDTH
    print(f"\n{sep}")
    print(f"  Sample {i:,} / {total:,}   |   {len(text):,} chars   |   ~{len(text) // 5:,} words")
    print(sep)
    wrapped = textwrap.fill(text[:PREVIEW_CHARS], width=WIDTH)
    print(wrapped)
    if len(text) > PREVIEW_CHARS:
        print(f"\n  ... [{len(text) - PREVIEW_CHARS:,} more chars not shown]")


def show_conversation_sample(conv: dict, i: int, total: int) -> None:
    sep = "─" * WIDTH
    messages = conv.get("messages", [])
    total_chars = sum(len(m.get("content", "") if isinstance(m.get("content"), str) else "") for m in messages)
    print(f"\n{sep}")
    print(f"  Sample {i:,} / {total:,}   |   {len(messages)} messages   |   {total_chars:,} chars")
    print(sep)
    chars_shown = 0
    for msg in messages:
        role = msg.get("role", "?")
        content = msg.get("content", "")
        if not isinstance(content, str):
            content = " ".join(p.get("text", "") for p in content)
        label = ROLE_LABELS.get(role, role.upper())
        print(f"\n  [{label}]")
        remaining = max(0, PREVIEW_CHARS - chars_shown)
        if remaining == 0:
            print(f"  ... [truncated]")
            break
        snippet = content[:remaining]
        wrapped = textwrap.fill(snippet, width=WIDTH, initial_indent="  ", subsequent_indent="  ")
        print(wrapped)
        if len(content) > remaining:
            print(f"  ... [{len(content) - remaining:,} more chars not shown]")
        chars_shown += len(snippet)


# -----------------------------------------------------------------------------
# Main

def _browse(name: str, kind: str, seed: int, interactive: bool) -> str:
    """Browse samples from one dataset. Returns 'back' or 'quit'."""
    print(f"\nIndexing '{name}' [{kind}] (reading metadata only, no text loaded)...")

    if kind == "pretrain":
        pretrain_index = build_pretrain_index(name)
        random.seed(seed)
        random.shuffle(pretrain_index)
        total = len(pretrain_index)
        print(f"Found {total:,} documents.")
        for i, doc in enumerate(pretrain_index, 1):
            show_pretrain_sample(fetch_text(doc), i, total)
            choices = ["Next sample"]
            if interactive:
                choices.append("Back to selection")
            choices.append("Quit")
            action = questionary.select(f"Sample {i:,} / {total:,}", choices=choices).ask()
            if action is None or action == "Quit":
                return "quit"
            if action == "Back to selection":
                return "back"
    else:
        conv_index = build_conv_index(name, kind)
        random.seed(seed)
        random.shuffle(conv_index)
        total = len(conv_index)
        print(f"Found {total:,} conversations.")
        for i, doc in enumerate(conv_index, 1):
            show_conversation_sample(fetch_conversation(doc), i, total)
            choices = ["Next sample"]
            if interactive:
                choices.append("Back to selection")
            choices.append("Quit")
            action = questionary.select(f"Sample {i:,} / {total:,}", choices=choices).ask()
            if action is None or action == "Quit":
                return "quit"
            if action == "Back to selection":
                return "back"

    return "quit"


def _build_choices(pretrain_sources, sft_sources, rl_sources) -> list:
    choices: list = []
    if pretrain_sources:
        choices.append(questionary.Separator("── Pretraining ──"))
        choices.extend(questionary.Choice(title=s, value=(s, "pretrain")) for s in pretrain_sources)
    if sft_sources:
        choices.append(questionary.Separator("── SFT ──"))
        choices.extend(questionary.Choice(title=s, value=(s, "sft")) for s in sft_sources)
    if rl_sources:
        choices.append(questionary.Separator("── RL ──"))
        choices.extend(questionary.Choice(title=s, value=(s, "rl")) for s in rl_sources)
    return choices


def main() -> None:
    parser = argparse.ArgumentParser(description="Browse random samples from any dataset.")
    parser.add_argument("--source", type=str, default=None, help="source name (skips interactive selection)")
    parser.add_argument("--kind", type=str, default=None, choices=["pretrain", "sft", "rl"],
                        help="dataset kind (required when --source is set)")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    args = parser.parse_args()

    pretrain_sources = list_sources()
    sft_sources = list_sft_sources()
    rl_sources = list_rl_sources()

    if not pretrain_sources and not sft_sources and not rl_sources:
        print("No built sources found. Run: python -m scripts.prepare_data --config <config>")
        sys.exit(1)

    if args.source:
        name = args.source
        kind = args.kind
        if kind is None:
            if name in pretrain_sources:
                kind = "pretrain"
            elif name in sft_sources:
                kind = "sft"
            elif name in rl_sources:
                kind = "rl"
            else:
                print(f"Source '{name}' not found. Use --kind to specify pretrain/sft/rl.")
                sys.exit(1)
        valid = {"pretrain": pretrain_sources, "sft": sft_sources, "rl": rl_sources}
        if name not in valid[kind]:
            print(f"Source '{name}' ({kind}) not found.")
            sys.exit(1)
        _browse(name, kind, args.seed, interactive=False)
    else:
        choices = _build_choices(pretrain_sources, sft_sources, rl_sources)
        while True:
            result = questionary.select("Select a dataset:", choices=choices).ask()
            if result is None:
                break
            name, kind = result
            outcome = _browse(name, kind, args.seed, interactive=True)
            if outcome == "quit":
                break

    print("\nDone.")


if __name__ == "__main__":
    main()
