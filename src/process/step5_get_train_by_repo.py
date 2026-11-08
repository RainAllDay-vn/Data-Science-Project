import argparse
from collections import defaultdict
import json
import multiprocessing
import os
import shutil
import stat
import subprocess
import sys
import time
from tqdm import tqdm

# Ensure helpers can be imported regardless of execution directory
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data")

if _CURRENT_DIR not in sys.path:
    sys.path.insert(0, _CURRENT_DIR)

from helpers.get_repo_structure import (
    create_structure,
    repo_to_top_folder,
    ensure_repo_cache,
    prefetch_repo_commits,
    _get_cache_dir,
    _safe_rmtree,
)
from helpers.get_patch_info import (
    find_py_or_non_dict_with_path,
    parse_patch_full,
)

# Optional dependencies
try:
    from datasets import Dataset
    _HAS_DATASETS = True
except ImportError:
    _HAS_DATASETS = False

try:
    import srsly
    _HAS_SRSLY = True
except ImportError:
    _HAS_SRSLY = False


def _read_jsonl(path):
    """Read a JSONL file yielding parsed dictionaries."""
    if _HAS_SRSLY:
        yield from srsly.read_jsonl(path)
    else:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)


def _write_jsonl(path, records):
    """Write an iterable of dictionaries to a JSONL file."""
    out_dir = os.path.dirname(os.path.abspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if _HAS_SRSLY:
        srsly.write_jsonl(path, records)
    else:
        with open(path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _read_tasks(data_path, repo_filter=None):
    """Stream task dictionaries from a JSONL file or directory of shards/parquet files."""
    if os.path.isdir(data_path):
        found_any = False
        for root, _, files in os.walk(data_path):
            for file in files:
                file_path = os.path.join(root, file)
                if file.endswith(".jsonl"):
                    found_any = True
                    for item in _read_jsonl(file_path):
                        if repo_filter is None or item.get("repo") == repo_filter:
                            yield item
                elif file.endswith(".parquet"):
                    found_any = True
                    try:
                        import pyarrow.parquet as pq

                        table = pq.read_table(file_path)
                        for row in table.to_pylist():
                            payload = row.get("payload_json")
                            if payload:
                                item = json.loads(payload) if isinstance(payload, str) else payload
                            else:
                                item = row
                            if repo_filter is None or item.get("repo") == repo_filter:
                                yield item
                    except Exception as exc:
                        print(f"Error reading parquet file {file_path}: {exc}")
        if not found_any:
            print(f"No .jsonl or .parquet files found in directory {data_path}")
    else:
        for item in _read_jsonl(data_path):
            if repo_filter is None or item.get("repo") == repo_filter:
                yield item


def get_repo_dir(output_dir, repo):
    """Return directory path for repo, creating parent directories (<output_dir>/<owner>/<repo>)."""
    parts = repo.split("/")
    repo_dir = os.path.join(output_dir, *parts)
    os.makedirs(repo_dir, exist_ok=True)
    return repo_dir


# Global worker state for multiprocessing
_WORKER_ID = None
_PLAYGROUND_DIR = None
_CACHE_DIR = None
_WORKERS_DIR = None
_CURRENT_REPO = None
_CURRENT_COMMIT = None
_WORKTREE_DIR = None


def init_worker(worker_id_queue, playground_dir):
    """Initializer for each worker process to set up an isolated local checkout identity."""
    global _WORKER_ID, _PLAYGROUND_DIR, _CACHE_DIR, _WORKERS_DIR, _CURRENT_REPO, _CURRENT_COMMIT, _WORKTREE_DIR
    _WORKER_ID = worker_id_queue.get()
    _PLAYGROUND_DIR = playground_dir
    _CACHE_DIR = os.path.join(playground_dir, "cache")
    _WORKERS_DIR = os.path.join(playground_dir, "workers")
    _CURRENT_REPO = None
    _CURRENT_COMMIT = None
    _WORKTREE_DIR = None


def load_structure_worker(instance):
    """Extract AST codebase structure for an instance using an isolated worker checkout."""
    global _WORKER_ID, _PLAYGROUND_DIR, _CACHE_DIR, _WORKERS_DIR, _CURRENT_REPO, _CURRENT_COMMIT, _WORKTREE_DIR
    repo = instance.get("repo")
    commit = instance.get("base_commit")
    instance_id = instance.get("instance_id")

    if not repo or not commit:
        return None

    top_folder = repo_to_top_folder.get(repo, repo.split("/")[-1])
    worker_root = os.path.join(_WORKERS_DIR, f"worker_{_WORKER_ID}")
    target_worktree = os.path.join(worker_root, top_folder)
    cache_path = _get_cache_dir(repo, _PLAYGROUND_DIR)

    try:
        if _CURRENT_REPO != repo or not os.path.exists(target_worktree):
            if _WORKTREE_DIR and os.path.exists(_WORKTREE_DIR):
                old_cache = _get_cache_dir(_CURRENT_REPO, _PLAYGROUND_DIR)
                subprocess.run(
                    ["git", "-C", old_cache, "worktree", "remove", "--force", _WORKTREE_DIR],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                _safe_rmtree(os.path.dirname(_WORKTREE_DIR))

            os.makedirs(worker_root, exist_ok=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    cache_path,
                    "-c",
                    "core.longpaths=true",
                    "worktree",
                    "add",
                    "--force",
                    "--detach",
                    target_worktree,
                    commit,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            _WORKTREE_DIR = target_worktree
            _CURRENT_REPO = repo
            _CURRENT_COMMIT = commit
        elif _CURRENT_COMMIT != commit:
            subprocess.run(
                [
                    "git",
                    "-C",
                    target_worktree,
                    "-c",
                    "core.longpaths=true",
                    "checkout",
                    "-f",
                    "--detach",
                    commit,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            _CURRENT_COMMIT = commit

        structure = create_structure(target_worktree)
        instance_copy = dict(instance)
        instance_copy["structure"] = {
            "repo": repo,
            "base_commit": commit,
            "structure": structure,
            "instance_id": instance_id,
        }
        return instance_copy
    except Exception as e:
        print(f"Error extracting structure for {instance_id} at {commit}: {e}")
        return None


def process_instance(instance):
    """Mine positive and negative contrastive training pairs from an instance with structure."""
    query = instance.get("problem_statement", "")
    structure = instance.get("structure")

    if not structure or "structure" not in structure:
        return []

    try:
        cond = instance.get("instance_id", "").startswith("pytest-dev__")
        data = find_py_or_non_dict_with_path(structure["structure"], cond=cond)
        patch_info = parse_patch_full(instance.get("patch", ""), structure)
    except Exception as e:
        print(f"Error: {e} while processing instance: {instance.get('instance_id')}")
        return []

    changed_funcs = set()
    for fle, hunks in patch_info.items():
        for hunk in hunks:
            if hunk.get("function_changed") and not hunk.get("newly_added"):
                if hunk.get("class_changed"):
                    changed_funcs.add(f'{fle}/{hunk["class_changed"]}/{hunk["function_changed"]}')
                else:
                    changed_funcs.add(f'{fle}/{hunk["function_changed"]}')

    neg_ids, neg_content = [], []
    pos_ids, pos_content = [], []
    for func, content in data.items():
        if func not in changed_funcs:
            neg_ids.append(func)
            neg_content.append(content)
        else:
            pos_ids.append(func)
            pos_content.append(content)

    instances = []
    for i in range(len(pos_ids)):
        instances.append(
            dict(
                query=query,
                positive_id=pos_ids[i],
                positive_code=pos_content[i],
                negative_ids=neg_ids,
                negative_codes=neg_content,
                repo=instance["repo"],
                base_commit=instance["base_commit"],
                instance_id=instance["instance_id"],
            )
        )

    return instances


def process_repository(repo, tasks, output_dir, playground_dir, num_workers, limit=-1):
    """Process a single repository end-to-end: commit prefetch, AST extraction, and pair mining."""
    repo_dir = get_repo_dir(output_dir, repo)
    structures_path = os.path.join(repo_dir, "structures.jsonl")
    pairs_path = os.path.join(repo_dir, "pairs.jsonl")
    stats_path = os.path.join(repo_dir, "stats.json")

    t_start = time.time()
    print(f"\n================================================================================")
    print(f"Processing Repository: {repo} ({len(tasks)} tasks)")
    print(f"Output Directory: {repo_dir}")
    print(f"================================================================================")

    # ---------------------------------------------------------
    # Phase 1: AST Codebase Structure Extraction (Resumable)
    # ---------------------------------------------------------
    seen_structures = {}
    if os.path.exists(structures_path):
        try:
            for item in _read_jsonl(structures_path):
                if item and "instance_id" in item:
                    seen_structures[item["instance_id"]] = item
            print(f"🔄 Phase 1 Resume: Found {len(seen_structures)} structures already in '{structures_path}'.")
        except Exception as e:
            print(f"⚠️ Warning reading '{structures_path}': {e}.")

    remaining_tasks = [t for t in tasks if t.get("instance_id") not in seen_structures]
    if limit is not None and limit > 0:
        remaining_tasks = remaining_tasks[:limit]

    repo_structures = list(seen_structures.values())

    if remaining_tasks:
        # Pre-fetch required commits for this repo in batch
        commits = {t["base_commit"] for t in remaining_tasks if t.get("base_commit")}
        prefetch_repo_commits(repo, commits, playground_dir)

        print(f"Phase 1: Extracting structures for {len(remaining_tasks)} tasks using {num_workers} workers...")
        manager = multiprocessing.Manager()
        worker_id_queue = manager.Queue()
        for i in range(num_workers):
            worker_id_queue.put(i)

        with multiprocessing.Pool(
            processes=num_workers,
            initializer=init_worker,
            initargs=(worker_id_queue, playground_dir),
        ) as pool:
            new_structures = list(
                tqdm(
                    pool.imap(load_structure_worker, remaining_tasks),
                    total=len(remaining_tasks),
                    desc=f"Extracting structures ({repo})",
                )
            )

        # Cleanup isolated worker checkouts and prune worktrees
        workers_dir = os.path.join(playground_dir, "workers")
        cache_path = _get_cache_dir(repo, playground_dir)
        subprocess.run(
            ["git", "-C", cache_path, "worktree", "prune"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _safe_rmtree(workers_dir)

        valid_structures = [s for s in new_structures if s is not None]
        repo_structures.extend(valid_structures)
        print(f"Phase 1 complete: {len(repo_structures)}/{len(tasks)} structures extracted.")

        # Save to repo-specific structures.jsonl
        _write_jsonl(structures_path, repo_structures)
    else:
        print(f"✅ Phase 1 Complete: All structures already cached in '{structures_path}'.")

    # ---------------------------------------------------------
    # Phase 2: Contrastive Pairs Mining (Resumable)
    # ---------------------------------------------------------
    seen_mined_ids = set()
    existing_pairs = []
    if os.path.exists(pairs_path):
        try:
            for item in _read_jsonl(pairs_path):
                if item and "instance_id" in item:
                    seen_mined_ids.add(item["instance_id"])
                    existing_pairs.append(item)
            print(f"🔄 Phase 2 Resume: Found {len(existing_pairs)} pairs for {len(seen_mined_ids)} tasks in '{pairs_path}'.")
        except Exception as e:
            print(f"⚠️ Warning reading '{pairs_path}': {e}.")

    remaining_for_phase2 = [
        inst for inst in repo_structures if inst.get("instance_id") not in seen_mined_ids
    ]
    if limit is not None and limit > 0:
        remaining_for_phase2 = remaining_for_phase2[:limit]

    all_pairs = list(existing_pairs)
    if remaining_for_phase2:
        print(f"Phase 2: Mining contrastive pairs for {len(remaining_for_phase2)} tasks using {num_workers} workers...")
        with multiprocessing.Pool(processes=num_workers) as pool:
            results = list(
                tqdm(
                    pool.imap(process_instance, remaining_for_phase2),
                    total=len(remaining_for_phase2),
                    desc=f"Mining pairs ({repo})",
                )
            )

        new_pairs = [item for sublist in results for item in sublist]
        all_pairs.extend(new_pairs)
        print(f"Phase 2 complete: Mined {len(new_pairs)} new pairs (Total: {len(all_pairs)} pairs).")

        # Save to repo-specific pairs.jsonl
        if _HAS_DATASETS:
            ds_obj = Dataset.from_list(all_pairs)
            ds_obj.to_json(pairs_path)
        else:
            _write_jsonl(pairs_path, all_pairs)
        print(f"Successfully saved {len(all_pairs)} pairs to '{pairs_path}'.")
    else:
        print(f"✅ Phase 2 Complete: All pairs already mined in '{pairs_path}'.")

    elapsed = round(time.time() - t_start, 2)
    stats = {
        "repo": repo,
        "total_tasks": len(tasks),
        "structures_extracted": len(repo_structures),
        "pairs_mined": len(all_pairs),
        "elapsed_seconds": elapsed,
    }
    with open(stats_path, "w", encoding="utf-8") as f_stats:
        json.dump(stats, f_stats, indent=2)

    return repo_structures, all_pairs


def main(args):
    print(f"Reading tasks from {args.data_path}...")
    all_tasks = [t for t in tqdm(_read_tasks(args.data_path, args.repo), desc="Loading tasks")]
    if not all_tasks:
        print("No tasks found matching criteria.")
        return

    output_dir = os.path.abspath(args.output_dir)
    playground_dir = os.path.abspath(args.playground_dir)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(playground_dir, exist_ok=True)

    # Group tasks by repository
    tasks_by_repo = defaultdict(list)
    for t in all_tasks:
        repo = t.get("repo")
        if repo and t.get("base_commit"):
            tasks_by_repo[repo].append(t)

    print(f"Found {len(all_tasks)} tasks across {len(tasks_by_repo)} unique repository(ies).")
    print(f"Outputs will be saved partitioned by repository into: {output_dir}")

    total_structures = []
    total_pairs = []

    for repo, tasks in tasks_by_repo.items():
        structures, pairs = process_repository(
            repo=repo,
            tasks=tasks,
            output_dir=output_dir,
            playground_dir=playground_dir,
            num_workers=args.num_workers,
            limit=args.limit,
        )
        total_structures.extend(structures)
        total_pairs.extend(pairs)

    # Optional: also save combined files if explicitly requested via --out_path or --save_file_name
    if args.out_path:
        out_path = os.path.abspath(args.out_path)
        print(f"Saving combined structures to {out_path}...")
        _write_jsonl(out_path, total_structures)

    if args.save_file_name:
        save_file = os.path.abspath(args.save_file_name)
        print(f"Saving combined pairs to {save_file}...")
        if _HAS_DATASETS:
            ds_obj = Dataset.from_list(total_pairs)
            ds_obj.to_json(save_file)
        else:
            _write_jsonl(save_file, total_pairs)

    print(f"\n🎉 All repositories processed! Total structures: {len(total_structures)}, Total pairs: {len(total_pairs)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract repo structures and mine contrastive pairs partitioned by repository."
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=os.path.join(DEFAULT_DATA_DIR, "SWE_PRS_FT_DATASET.jsonl"),
        help="Path to input dataset JSONL file or directory of shards (default: data/SWE_PRS_FT_DATASET.jsonl)",
    )
    parser.add_argument(
        "--output_dir",
        "--out_dir",
        type=str,
        default=os.path.join(DEFAULT_DATA_DIR, "step5_output_by_repo"),
        help="Root directory for repository-split outputs: <output_dir>/<owner>/<repo>/structures.jsonl and pairs.jsonl",
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=None,
        help="Optional: Process only this repository (e.g. 'JohnSnowLabs/spark-nlp')",
    )
    parser.add_argument(
        "--num_workers",
        "--concurrency",
        type=int,
        default=os.cpu_count() or 4,
        help="Number of concurrent worker processes per repository (default: CPU count)",
    )
    parser.add_argument(
        "--limit",
        "--num_items_to_process",
        type=int,
        default=-1,
        help="Maximum number of items/instances to process per repository (-1 for all)",
    )
    parser.add_argument(
        "--playground_dir",
        type=str,
        default=os.path.join(DEFAULT_DATA_DIR, "playground"),
        help="Directory for cache and temporary worker checkouts (default: data/playground)",
    )
    parser.add_argument(
        "--out_path",
        type=str,
        default=None,
        help="Optional: Also save all structures combined into this single JSONL file",
    )
    parser.add_argument(
        "--save_file_name",
        type=str,
        default=None,
        help="Optional: Also save all contrastive pairs combined into this single JSONL file",
    )

    args = parser.parse_args()
    main(args)
