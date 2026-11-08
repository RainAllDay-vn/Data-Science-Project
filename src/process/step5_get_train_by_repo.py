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


def main(args):
    dataset = [d for d in tqdm(_read_jsonl(args.data_path), desc="Reading dataset")]
    if not dataset:
        print("Dataset is empty.")
        return

    playground_dir = os.path.abspath(args.playground_dir)
    os.makedirs(playground_dir, exist_ok=True)

    # =========================================================================
    # Phase 1: Repo Structure Extraction (Resumable)
    # =========================================================================
    seen_structures = {}
    if os.path.exists(args.out_path):
        try:
            for item in _read_jsonl(args.out_path):
                if item and "instance_id" in item:
                    seen_structures[item["instance_id"]] = item
            print(f"🔄 Phase 1 Resume: Found {len(seen_structures)} structures already in '{args.out_path}'.")
        except Exception as e:
            print(f"⚠️ Warning reading '{args.out_path}': {e}.")

    remaining_dataset = [d for d in dataset if d.get("instance_id") not in seen_structures]
    if args.limit is not None and args.limit > 0:
        remaining_dataset = remaining_dataset[:args.limit]

    instances_with_codebase = list(seen_structures.values())

    if remaining_dataset:
        # Pre-fetch required commits per repository into local bare cache
        repo_commits = defaultdict(set)
        for inst in remaining_dataset:
            if inst.get("repo") and inst.get("base_commit"):
                repo_commits[inst["repo"]].add(inst["base_commit"])

        for repo, commits in repo_commits.items():
            prefetch_repo_commits(repo, commits, playground_dir)

        num_workers = args.num_workers
        print(
            f"Phase 1: Extracting codebase structures for {len(remaining_dataset)} tasks using {num_workers} concurrent workers..."
        )

        manager = multiprocessing.Manager()
        worker_id_queue = manager.Queue()
        for i in range(num_workers):
            worker_id_queue.put(i)

        with multiprocessing.Pool(
            processes=num_workers,
            initializer=init_worker,
            initargs=(worker_id_queue, playground_dir),
        ) as pool:
            newly_extracted = list(
                tqdm(
                    pool.imap(load_structure_worker, remaining_dataset),
                    total=len(remaining_dataset),
                    desc="Extracting structures",
                )
            )

        # Clean up worker checkouts and prune worktrees
        workers_dir = os.path.join(playground_dir, "workers")
        for repo in repo_commits:
            cache_path = _get_cache_dir(repo, playground_dir)
            subprocess.run(
                ["git", "-C", cache_path, "worktree", "prune"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        _safe_rmtree(workers_dir)

        valid_extracted = [inst for inst in newly_extracted if inst is not None]
        instances_with_codebase.extend(valid_extracted)
        print(f"Phase 1 complete: Total {len(instances_with_codebase)}/{len(dataset)} task structures.")

        # Save all structures to disk
        _write_jsonl(args.out_path, instances_with_codebase)
    else:
        print(f"✅ Phase 1 Complete: All {len(dataset)} repository structures already exist in '{args.out_path}'.")

    # =========================================================================
    # Phase 2: Contrastive Pairs Mining (Resumable)
    # =========================================================================
    seen_mined_ids = set()
    existing_pairs = []
    if os.path.exists(args.save_file_name):
        try:
            for item in _read_jsonl(args.save_file_name):
                if item and "instance_id" in item:
                    seen_mined_ids.add(item["instance_id"])
                    existing_pairs.append(item)
            print(f"🔄 Phase 2 Resume: Found {len(existing_pairs)} pairs for {len(seen_mined_ids)} tasks in '{args.save_file_name}'.")
        except Exception as e:
            print(f"⚠️ Warning reading '{args.save_file_name}': {e}.")

    remaining_for_phase2 = [
        inst for inst in instances_with_codebase if inst.get("instance_id") not in seen_mined_ids
    ]
    if args.limit is not None and args.limit > 0:
        remaining_for_phase2 = remaining_for_phase2[:args.limit]

    all_pairs = list(existing_pairs)
    if remaining_for_phase2:
        num_workers = args.num_workers
        print(
            f"Phase 2: Mining contrastive pairs for {len(remaining_for_phase2)} tasks using {num_workers} concurrent workers..."
        )
        with multiprocessing.Pool(processes=num_workers) as pool:
            results = list(
                tqdm(
                    pool.imap(process_instance, remaining_for_phase2),
                    total=len(remaining_for_phase2),
                    desc="Mining pairs",
                )
            )

        new_pairs = [item for sublist in results for item in sublist]
        all_pairs.extend(new_pairs)
        print(f"Phase 2 complete: Mined {len(new_pairs)} new pairs (Total: {len(all_pairs)}).")

        # Save to save_file_name
        save_dir = os.path.dirname(os.path.abspath(args.save_file_name))
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        if _HAS_DATASETS:
            ds_obj = Dataset.from_list(all_pairs)
            ds_obj.to_json(args.save_file_name)
        else:
            _write_jsonl(args.save_file_name, all_pairs)

        print(f"Successfully saved {len(all_pairs)} pairs to '{args.save_file_name}'.")
    else:
        print(f"✅ Phase 2 Complete: All {len(instances_with_codebase)} instances already mined in '{args.save_file_name}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract repo structures and mine contrastive pairs.")
    parser.add_argument(
        "--data_path",
        type=str,
        default=os.path.join(DEFAULT_DATA_DIR, "SWE_PRS_FT_DATASET.jsonl"),
        help="Path to input dataset (default: data/SWE_PRS_FT_DATASET.jsonl)",
    )
    parser.add_argument(
        "--out_path",
        type=str,
        default=os.path.join(DEFAULT_DATA_DIR, "prs_with_code.jsonl"),
        help="Intermediate JSONL saving repos with extracted structure (default: data/prs_with_code.jsonl)",
    )
    parser.add_argument(
        "--save_file_name",
        type=str,
        default=os.path.join(DEFAULT_DATA_DIR, "repo_contrastive_premined.jsonl"),
        help="Final output JSONL containing contrastive pairs (default: data/repo_contrastive_premined.jsonl)",
    )
    parser.add_argument(
        "--num_workers",
        "--concurrency",
        type=int,
        default=os.cpu_count() or 4,
        help="Number of concurrent worker processes (default: CPU count)",
    )
    parser.add_argument(
        "--limit",
        "--num_items_to_process",
        type=int,
        default=-1,
        help="Maximum number of items/instances to process in this run (default: -1, meaning all)",
    )
    parser.add_argument(
        "--playground_dir",
        type=str,
        default=os.path.join(DEFAULT_DATA_DIR, "playground"),
        help="Directory for cache and temporary worker checkouts (default: data/playground)",
    )

    args = parser.parse_args()
    main(args)
