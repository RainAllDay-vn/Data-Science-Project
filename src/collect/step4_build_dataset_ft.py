#!/usr/bin/env python3

import argparse
import contextlib
import glob
import heapq
import json
import os
import random
import shutil
import sys
import tempfile

import pyarrow.parquet as pq
from tqdm import tqdm

_CONVERSION_DIR = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "conversion"))
sys.path.insert(0, _CONVERSION_DIR)

from task_instances_spec import row_to_record as tasks_row_to_record

# Spill line format (one record per line, fixed-width prefix, no parsing of
# the potentially large payload needed to sort):
#   <16-hex random key> <10-digit repo length> <repo> <payload json>\n
# Sorting by (repo, key) groups instances by repository and, because the key
# is random, yields a uniformly shuffled order within each repository.
_KEY_WIDTH = 16
_REPOLEN_START = _KEY_WIDTH + 1                     # 17
_REPOLEN_WIDTH = 10
_REPO_START = _REPOLEN_START + _REPOLEN_WIDTH + 1   # 28
_BUFFER_BYTES = 4 * 1024 * 1024


def _record_sort_key(line: str):
    repo_len = int(line[_REPOLEN_START:_REPO_START])
    return (line[_REPO_START:_REPO_START + repo_len], int(line[:_KEY_WIDTH], 16))


def _write_spill_record(f_out, repo: str, key: int, payload: str):
    f_out.write(f"{key:0{_KEY_WIDTH}x} {len(repo):0{_REPOLEN_WIDTH}d} {repo} {payload}\n")


def _chunked_lines(f_in, max_bytes: int):
    """Yield lists of lines whose total (approximate) size stays below max_bytes."""
    chunk = []
    size = 0
    for line in f_in:
        chunk.append(line)
        size += sys.getsizeof(line)
        if size >= max_bytes:
            yield chunk
            chunk = []
            size = 0
    if chunk:
        yield chunk


def _build_sorted_runs(spill_path: str, run_dir: str, max_bytes: int):
    """External sort, phase 1: spill the file into bounded sorted runs."""
    run_paths = []
    with open(spill_path, "r", encoding="utf-8") as f_in:
        for chunk in tqdm(_chunked_lines(f_in, max_bytes), desc="Building sorted runs", unit="run"):
            chunk.sort(key=_record_sort_key)
            run_path = os.path.join(run_dir, f"run_{len(run_paths):06d}")
            with open(run_path, "w", encoding="utf-8", buffering=_BUFFER_BYTES) as f_out:
                f_out.writelines(chunk)
            run_paths.append(run_path)
    return run_paths


def _merge_runs_in_waves(run_paths, run_dir: str, max_open: int):
    """External sort, phase 2: pre-merge runs in waves if there are too many
    to open simultaneously, deleting consumed files as we go."""
    wave = 0
    runs = list(run_paths)
    while len(runs) > max_open:
        merged = []
        for start in range(0, len(runs), max_open):
            group = runs[start:start + max_open]
            out_path = os.path.join(run_dir, f"wave{wave:02d}_{len(merged):06d}")
            with contextlib.ExitStack() as stack:
                f_out = stack.enter_context(
                    open(out_path, "w", encoding="utf-8", buffering=_BUFFER_BYTES))
                handles = [
                    stack.enter_context(open(p, "r", encoding="utf-8"))
                    for p in group
                ]
                f_out.writelines(heapq.merge(*handles, key=_record_sort_key))
            merged.append(out_path)
        for old in runs:
            os.remove(old)
        runs = merged
        wave += 1
    return runs


def _k_way_merge(run_paths, key):
    """Lazily stream the k-way merge of sorted run files, closing handles after."""
    handles = [open(p, "r", encoding="utf-8") for p in run_paths]
    try:
        yield from heapq.merge(*handles, key=key)
    finally:
        for h in handles:
            h.close()


def main(instances_path: str, output_dir: str, seed: int, sort_mem_mb: int = 256):
    """
    Combine all non-eval task instances into a single fine tuning dataset,
    grouped and sorted by repository.

    Records are appended to an on-disk spill file as they are read and the
    final ordering is produced with an external sort, so RAM usage stays
    bounded regardless of dataset size.

    Args:
        instances_path (str): Path to directory containing all candidate task instances
        output_dir (str): Path to save output fine tuning dataset to
        seed (int): Random seed
        sort_mem_mb (int): Approximate memory budget (MB) for each external sort chunk
    """
    random.seed(seed)
    SWE_PRS_FT_DATASET = "SWE_PRS_FT_DATASET.jsonl"
    os.makedirs(output_dir, exist_ok=True)
    destination = os.path.join(output_dir, SWE_PRS_FT_DATASET)
    temp_destination = destination + ".tmp"

    parquet_paths = set(glob.glob(os.path.join(instances_path, "*-task-instances.parquet")))
    jsonl_paths = set(glob.glob(os.path.join(instances_path, "*-task-instances.jsonl.all")))
    # Skip legacy JSONLs whose repo already has a verified parquet file
    dataset_paths = sorted(
        parquet_paths
        | {p for p in jsonl_paths if p[:-len(".jsonl.all")] + ".parquet" not in parquet_paths}
    )
    print(f"Reading {len(dataset_paths)} repo task files from {instances_path}...")

    work_dir = tempfile.mkdtemp(prefix=".ft_sort_", dir=output_dir)
    try:
        # Phase 1: lightweight append - stream every instance to a single
        # spill file instead of accumulating dicts in memory.
        spill_path = os.path.join(work_dir, "spill.jsonl")
        repos_seen = set()
        total_insts = 0
        with open(spill_path, "w", encoding="utf-8", buffering=_BUFFER_BYTES) as spill:
            for dataset_path in tqdm(dataset_paths, desc="Loading task instances"):
                if dataset_path.endswith(".parquet"):
                    with pq.ParquetFile(dataset_path) as pf:
                        for batch in pf.iter_batches(batch_size=1024):
                            for row in batch.to_pylist():
                                item = tasks_row_to_record(row)
                                item.pop("test_patch", None)
                                repo = item.get("repo", "unknown")
                                payload = json.dumps(item)
                                _write_spill_record(
                                    spill, repo, random.getrandbits(64), payload)
                                repos_seen.add(repo)
                                total_insts += 1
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
                            payload = json.dumps(item)
                            _write_spill_record(
                                spill, repo, random.getrandbits(64), payload)
                            repos_seen.add(repo)
                            total_insts += 1

        # Phase 2: external sort by (repo, random key), then stream the
        # payloads out grouped by repo and shuffled within each repo.
        sorted_repos = sorted(repos_seen)
        print(f"Writing instances grouped and sorted across {len(sorted_repos)} repositories...")
        run_dir = os.path.join(work_dir, "runs")
        os.makedirs(run_dir, exist_ok=True)
        run_paths = _build_sorted_runs(spill_path, run_dir, sort_mem_mb * 1024 * 1024)
        os.remove(spill_path)
        run_paths = _merge_runs_in_waves(run_paths, run_dir, max_open=64)

        with open(temp_destination, "w", encoding="utf-8", buffering=_BUFFER_BYTES) as f_out:
            merged = _k_way_merge(run_paths, key=_record_sort_key)
            for line in tqdm(merged, total=total_insts, desc="Writing sorted dataset", unit="inst"):
                repo_len = int(line[_REPOLEN_START:_REPO_START])
                f_out.write(line[_REPO_START + repo_len + 1:])

        os.replace(temp_destination, destination)
        print(
            f"✅ Fine tuning dataset saved to {destination} ({total_insts} instances from {len(sorted_repos)} repos, sorted by repo)"
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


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
    parser.add_argument(
        "--sort_mem_mb",
        type=int,
        default=256,
        help="Approximate memory budget (MB) per external sort chunk",
    )
    args = parser.parse_args()
    main(**vars(args))
