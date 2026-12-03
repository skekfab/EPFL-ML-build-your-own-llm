"""
Embed all pretraining data with minishlab/blink-8M and save to parquet.

Usage:
    python student_code/1-data-pretraining/embed_training_data.py
    python student_code/1-data-pretraining/embed_training_data.py --source finemath
    python student_code/1-data-pretraining/embed_training_data.py --batch-size 512

Requires:
    uv add model2vec tqdm
"""

import argparse
import os

import pyarrow as pa
import pyarrow.parquet as pq
from model2vec import StaticModel
from tqdm import tqdm

MODEL_ID = "minishlab/blink-8M"
DATA_BASE = os.path.join(os.environ.get("NANOCHAT_BASE_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "nanochat_output")), "data")
SOURCES = ["codeparrot", "finemath", "fineweb"]


def parquet_files(source: str) -> list[str]:
    train_dir = os.path.join(DATA_BASE, source, "train")
    return sorted(
        os.path.join(train_dir, f)
        for f in os.listdir(train_dir)
        if f.endswith(".parquet")
    )


def count_rows(files: list[str]) -> int:
    return sum(pq.ParquetFile(f).metadata.num_rows for f in files)


def embed_source(source: str, model: StaticModel, batch_size: int, bar: tqdm, output_path: str | None = None) -> None:
    files = parquet_files(source)
    if output_path is None:
        output_path = os.path.join(DATA_BASE, source, "embeddings.parquet")
    writer = None

    for path in files:
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            table = pf.read_row_group(rg, columns=["text"])
            texts = table.column("text").to_pylist()
            embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=False)
            out = pa.table({
                "text": texts,
                "embedding": pa.array(embeddings.tolist(), type=pa.list_(pa.float32())),
            })
            if writer is None:
                writer = pq.ParquetWriter(output_path, out.schema)
            writer.write_table(out)
            bar.update(len(texts))

    if writer:
        writer.close()
    print(f"{source}: saved to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=SOURCES, default=None, help="embed one source (default: all)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=str, default=None, help="output parquet path (single source only)")
    args = parser.parse_args()

    model = StaticModel.from_pretrained(MODEL_ID)
    sources = [args.source] if args.source else SOURCES
    total = sum(count_rows(parquet_files(s)) for s in sources)
    with tqdm(total=total, unit="doc", mininterval=2, desc="embedding") as bar:
        for source in sources:
            output = args.output if args.output and len(sources) == 1 else None
            embed_source(source, model, args.batch_size, bar, output)


if __name__ == "__main__":
    main()
