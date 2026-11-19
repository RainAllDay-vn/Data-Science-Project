"""
Step 7: Dataset Quality & Negative Filter.
Filters dense-retrieved / mined instances from Step 6:
1. Discards ambiguous instances where ground-truth positive function failed
   to rank in top 10 (positive_code_rank in [0, 10]).
2. Trims negative candidates to retain only confirmed hard negatives (rank in [3, 25]),
   avoiding easy negatives (rank > 25) and potential false negatives (ranks 1-2).
3. Discards instances with fewer than min_negatives qualifying hard negatives (default >= 1).

Optimized for memory efficiency:
- Chunked streaming Parquet iteration (batch_size=64) ensuring < 300MB RAM usage.
- Dual format support: Apache Parquet (zstd compressed) and legacy JSONL fallback.
"""

import glob
import json
import os
import sys
import fire
import pyarrow as pa
import pyarrow.parquet as pq
import ujson
from tqdm import tqdm

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DEFAULT_MINED_DIR = os.path.join(DEFAULT_DATA_DIR, "step6_output_mined")
DEFAULT_FILTERED_DIR = os.path.join(DEFAULT_DATA_DIR, "step7_output_filtered")

FILTERED_SCHEMA = pa.schema([
    ("instance_id", pa.large_string()),
    ("repo", pa.large_string()),
    ("base_commit", pa.large_string()),
    ("query", pa.large_string()),
    ("positive_id", pa.large_string()),
    ("positive_code", pa.large_string()),
    ("positive_code_score", pa.float32()),
    ("positive_code_rank", pa.int32()),
    ("negative_ids", pa.large_list(pa.large_string())),
    ("negative_codes", pa.large_list(pa.large_string())),
    ("negative_code_scores", pa.large_list(pa.float32())),
    ("negative_code_rank", pa.large_list(pa.int32())),
])


def filter_single_record(
    item: dict,
    min_rank: int = 3,
    max_rank: int = 25,
    min_negatives: int = 1
) -> dict | None:
    """
    Applies quality criteria to a single instance dictionary:
    - positive_code_rank in [0, 10]
    - negative candidates with rank in [min_rank, max_rank]
    - retains at least min_negatives qualifying negative samples
    """
    pos_rank = item.get("positive_code_rank", -1)
    if pos_rank is None or pos_rank > 10 or pos_rank < 0:
        return None

    neg_ranks = item.get("negative_code_rank", []) or []
    pass_idx = [i for i, r in enumerate(neg_ranks) if min_rank <= r <= max_rank]
    if min_negatives > 0 and len(pass_idx) < min_negatives:
        return None

    filtered = dict(item)
    for k in ["negative_ids", "negative_codes", "negative_code_scores", "negative_code_rank"]:
        val = item.get(k, []) or []
        filtered[k] = [val[i] for i in pass_idx if i < len(val)]

    return filtered


def filter_parquet_file(
    in_file: str,
    out_file: str,
    min_rank: int = 3,
    max_rank: int = 25,
    min_negatives: int = 1
) -> int:
    """
    Reads a single Step 6 mined Parquet file, filters instances using chunked streaming,
    and writes the filtered Parquet. Returns the count of retained instances.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    pf = pq.ParquetFile(in_file)
    writer = pq.ParquetWriter(out_file, schema=FILTERED_SCHEMA, compression="zstd")

    total_filtered = 0
    try:
        chunk_buffer = []
        for batch in pf.iter_batches(batch_size=64):
            for inst in batch.to_pylist():
                res = filter_single_record(
                    inst,
                    min_rank=min_rank,
                    max_rank=max_rank,
                    min_negatives=min_negatives,
                )
                if res is not None:
                    chunk_buffer.append(res)
                    total_filtered += 1

                if len(chunk_buffer) >= 64:
                    chunk_table = pa.Table.from_pylist(chunk_buffer, schema=FILTERED_SCHEMA)
                    writer.write_table(chunk_table)
                    chunk_buffer.clear()

        if chunk_buffer:
            chunk_table = pa.Table.from_pylist(chunk_buffer, schema=FILTERED_SCHEMA)
            writer.write_table(chunk_table)
            chunk_buffer.clear()
    finally:
        writer.close()

    return total_filtered


def filter_dataset(
    dataset: list[dict],
    min_rank: int = 3,
    max_rank: int = 25,
    min_negatives: int = 1
) -> list[dict]:
    ret = []
    for item in tqdm(dataset, desc="Filtering dataset"):
        res = filter_single_record(
            item,
            min_rank=min_rank,
            max_rank=max_rank,
            min_negatives=min_negatives,
        )
        if res is not None:
            ret.append(res)
    return ret


def load_jsonl(file_path: str) -> list[dict]:
    return [ujson.loads(line) for line in open(file_path, "r", encoding="utf-8")]


def save_jsonl(data: list[dict], file_path: str):
    os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        for item in tqdm(data, desc="Saving JSONL"):
            ujson.dump(item, f)
            f.write("\n")


def main(
    data_path: str = DEFAULT_MINED_DIR,
    output_path: str = DEFAULT_FILTERED_DIR,
    min_rank: int = 3,
    max_rank: int = 25,
    min_negatives: int = 1,
    file_prefix: str = "repo_contrastive_mined",
    overwrite: bool = False
):
    """
    Main entry point for filtering Step 6 outputs.
    Can accept a single parquet file, a parquet directory, or legacy jsonl files.
    """
    # 1. Single Parquet file mode
    if os.path.isfile(data_path) and data_path.endswith(".parquet"):
        if not output_path.endswith(".parquet"):
            base = os.path.basename(data_path)
            out_name = base.replace("-mined.parquet", "-filtered.parquet") if "-mined.parquet" in base else base.replace(".parquet", "-filtered.parquet")
            out_file = os.path.join(output_path, out_name)
        else:
            out_file = output_path

        if not overwrite and os.path.exists(out_file) and os.path.getsize(out_file) > 0:
            print(f"⏩ Skipping already existing: {out_file}")
            return

        cnt = filter_parquet_file(
            data_path,
            out_file,
            min_rank=min_rank,
            max_rank=max_rank,
            min_negatives=min_negatives,
        )
        print(f"✅ Filtered {os.path.basename(data_path)}: retained {cnt} instances -> {out_file}")
        return

    # 2. Directory of Parquet files mode
    if os.path.isdir(data_path):
        parquet_files = sorted(glob.glob(os.path.join(data_path, "*.parquet")))
        if parquet_files:
            os.makedirs(output_path, exist_ok=True)
            print(f"📁 Filtering {len(parquet_files)} parquet files from '{data_path}' to '{output_path}'...")
            total_retained = 0
            for in_f in tqdm(parquet_files, desc="Step 7 Filtering"):
                base = os.path.basename(in_f)
                out_name = base.replace("-mined.parquet", "-filtered.parquet") if "-mined.parquet" in base else base.replace(".parquet", "-filtered.parquet")
                out_f = os.path.join(output_path, out_name)

                if not overwrite and os.path.exists(out_f) and os.path.getsize(out_f) > 0:
                    continue

                total_retained += filter_parquet_file(
                    in_f,
                    out_f,
                    min_rank=min_rank,
                    max_rank=max_rank,
                    min_negatives=min_negatives,
                )
            print(f"🎉 Filtering complete! Total retained instances across files: {total_retained}")
            return

    # 3. Fallback to legacy JSONL mode
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Path does not exist: {data_path}")

    ret = []
    for shard_name in os.listdir(data_path):
        if shard_name.startswith(file_prefix) and shard_name.endswith(".jsonl") and "filtered" not in shard_name:
            print(f"Loading shard: {shard_name}")
            dataset = load_jsonl(os.path.join(data_path, shard_name))
            ret += filter_dataset(
                dataset,
                min_rank=min_rank,
                max_rank=max_rank,
                min_negatives=min_negatives,
            )
            print(f"Current filtered size: {len(ret)}")

    save_file_name = "repo_contrastive_mined_filtered.jsonl"
    save_full_path = os.path.join(output_path if os.path.isdir(output_path) else os.path.dirname(output_path), save_file_name)
    print(f"Finished filtering all shards. Saving to {save_full_path}")
    save_jsonl(ret, save_full_path)


if __name__ == "__main__":
    fire.Fire(main)
