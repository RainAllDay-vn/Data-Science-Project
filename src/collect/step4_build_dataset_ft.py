#!/usr/bin/env python3

import argparse
from collections import defaultdict
import glob
import json
import os
import random
import sys

import pyarrow.parquet as pq
from tqdm import tqdm

_CONVERSION_DIR = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "conversion"))
sys.path.insert(0, _CONVERSION_DIR)

from task_instances_spec import row_to_record as tasks_row_to_record


def main(instances_path: str, output_dir: str, seed: int):
    """
    Combine all non-eval task instances into a single fine tuning dataset,
    grouped and sorted by repository.

    Args:
        instances_path (str): Path to directory containing all candidate task instances
        output_dir (str): Path to save output fine tuning dataset to
        seed (int): Random seed
    """
    random.seed(seed)
    SWE_PRS_FT_DATASET = "SWE_PRS_FT_DATASET.jsonl"
    os.makedirs(output_dir, exist_ok=True)
    destination = os.path.join(output_dir, SWE_PRS_FT_DATASET)
    temp_destination = destination + ".tmp"

    repo_to_instances = defaultdict(list)
    parquet_paths = set(glob.glob(os.path.join(instances_path, "*-task-instances.parquet")))
    jsonl_paths = set(glob.glob(os.path.join(instances_path, "*-task-instances.jsonl.all")))
    # Skip legacy JSONLs whose repo already has a verified parquet file
    dataset_paths = sorted(
        parquet_paths
        | {p for p in jsonl_paths if p[:-len(".jsonl.all")] + ".parquet" not in parquet_paths}
    )
    print(f"Reading {len(dataset_paths)} repo task files from {instances_path}...")

    for dataset_path in tqdm(dataset_paths, desc="Loading task instances"):
        if dataset_path.endswith(".parquet"):
            with pq.ParquetFile(dataset_path) as pf:
                for batch in pf.iter_batches(batch_size=1024):
                    for row in batch.to_pylist():
                        item = tasks_row_to_record(row)
                        item.pop("test_patch", None)
                        repo = item.get("repo", "unknown")
                        repo_to_instances[repo].append(item)
        else:
            with open(dataset_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "test_patch" in item:
                        del item["test_patch"]
                    repo = item.get("repo", "unknown")
                    repo_to_instances[repo].append(item)

    total_insts = 0
    sorted_repos = sorted(repo_to_instances.keys())
    print(f"Writing instances grouped and sorted across {len(sorted_repos)} repositories...")

    with open(temp_destination, "w", encoding="utf-8") as f_out:
        for repo in tqdm(sorted_repos, desc="Writing sorted dataset"):
            instances = repo_to_instances[repo]
            random.shuffle(instances)  # Shuffle order within the repository
            for item in instances:
                f_out.write(json.dumps(item) + "\n")
                total_insts += 1

    os.replace(temp_destination, destination)
    print(
        f"✅ Fine tuning dataset saved to {destination} ({total_insts} instances from {len(sorted_repos)} repos, sorted by repo)"
    )


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--instances_path",
        type=str,
        help="Path to directory containing all candidate task instances",
        default=os.path.join(DEFAULT_DATA_DIR, "tasks"),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        help="Path to output directory",
        default=DEFAULT_DATA_DIR,
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    main(**vars(args))
