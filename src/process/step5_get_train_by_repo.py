import argparse
from collections import defaultdict
import multiprocessing
import os
import shutil
import sys
from tqdm import tqdm

# Ensure helpers can be imported regardless of execution directory
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data")

if _CURRENT_DIR not in sys.path:
    sys.path.insert(0, _CURRENT_DIR)

from helpers.get_repo_structure import process_repo_instances, get_project_structure_from_scratch
from helpers.get_patch_info import *
import srsly

_PLAYGROUND_DIR = os.path.join(DEFAULT_DATA_DIR, "playground")


def load_repo_bucket(instances):
    try:
        return process_repo_instances(instances, _PLAYGROUND_DIR)
    except Exception as e:
        repo = instances[0].get("repo", "unknown") if instances else "unknown"
        print(f"Error processing bucket for {repo}: {e}")
        return []


def process_instance(instance):
    query = instance['problem_statement']
    structure = instance['structure']

    try:
        data = find_py_or_non_dict_with_path(
            structure['structure'],
            cond=instance["instance_id"].startswith('pytest-dev__')
        )
        patch_info = parse_patch_full(instance['patch'], structure)
    except Exception as e:
        print(f"Error: {e} while processing instance: {instance.get('instance_id')}")
        return []

    changed_funcs = set()
    for fle, hunks in patch_info.items():
        for hunk in hunks:
            if hunk['function_changed'] and not hunk['newly_added']:
                if hunk['class_changed']:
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
        instances.append(dict(
            query=query,
            positive_id=pos_ids[i],
            positive_code=pos_content[i],
            negative_ids=neg_ids,
            negative_codes=neg_content,
            repo=instance['repo'],
            base_commit=instance['base_commit'],
            instance_id=instance['instance_id']
        ))

    return instances


def main(args):
    global _PLAYGROUND_DIR
    _PLAYGROUND_DIR = os.path.abspath(args.playground_dir)
    os.makedirs(_PLAYGROUND_DIR, exist_ok=True)

    print(f"Loading input dataset from {args.data_path}...")
    dataset = [d for d in tqdm(srsly.read_jsonl(args.data_path), desc="Reading dataset")]

    # =========================================================================
    # Phase 1: Repo Structure Extraction (Resumable via args.out_path)
    # =========================================================================
    seen_instances = {}
    if os.path.exists(args.out_path):
        try:
            for item in srsly.read_jsonl(args.out_path):
                if item and "instance_id" in item:
                    seen_instances[item["instance_id"]] = item
            print(f"🔄 Phase 1 Resume: Found {len(seen_instances)} instances already processed in '{args.out_path}'.")
        except Exception as e:
            print(f"⚠️ Warning reading '{args.out_path}': {e}. Proceeding with loaded items.")

    remaining_dataset = [d for d in dataset if d.get("instance_id") not in seen_instances]
    if args.limit is not None and args.limit > 0:
        remaining_dataset = remaining_dataset[:args.limit]

    if remaining_dataset:
        # Group tasks by repository into buckets for worker-level isolation
        repo_buckets = defaultdict(list)
        for inst in remaining_dataset:
            repo_buckets[inst.get("repo", "unknown")].append(inst)
        bucket_list = list(repo_buckets.values())

        print(
            f"Extracting repository structures for {len(remaining_dataset)} instances "
            f"across {len(bucket_list)} repositories using {args.num_workers} workers..."
        )
        out_dir = os.path.dirname(os.path.abspath(args.out_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        pool = multiprocessing.Pool(processes=args.num_workers)
        try:
            with open(args.out_path, "a", encoding="utf-8") as f_out:
                pbar = tqdm(
                    total=len(remaining_dataset),
                    desc="Scraping repos"
                )
                for repo_results in pool.imap_unordered(load_repo_bucket, bucket_list):
                    for inst in repo_results:
                        f_out.write(srsly.json_dumps(inst) + "\n")
                        seen_instances[inst["instance_id"]] = inst
                    f_out.flush()
                    pbar.update(len(repo_results))
                pbar.close()
            pool.close()
            pool.join()
        except KeyboardInterrupt:
            print("\n🛑 Interrupted by user (Ctrl+C). Terminating workers cleanly...")
            pool.terminate()
            pool.join()
            if os.path.exists(_PLAYGROUND_DIR):
                shutil.rmtree(_PLAYGROUND_DIR, ignore_errors=True)
            print(f"✅ Safe exit: All {len(seen_instances)} completed instances were saved to '{args.out_path}'.")
            print("To resume, simply rerun this script.")
            sys.exit(130)
    else:
        print(f"✅ Phase 1 Complete: All {len(dataset)} repository structures already exist in '{args.out_path}'.")

    # Clean playground upon finishing phase 1
    if os.path.exists(_PLAYGROUND_DIR):
        shutil.rmtree(_PLAYGROUND_DIR, ignore_errors=True)

    instances_with_codebase = list(seen_instances.values())
    if not instances_with_codebase:
        print("⚠️ No valid instances with codebase found. Exiting.")
        return

    # =========================================================================
    # Phase 2: Contrastive Pairs Mining (Resumable via args.save_file_name)
    # =========================================================================
    seen_mined_ids = set()
    if os.path.exists(args.save_file_name):
        try:
            for item in srsly.read_jsonl(args.save_file_name):
                if item and "instance_id" in item:
                    seen_mined_ids.add(item["instance_id"])
            print(f"🔄 Phase 2 Resume: Found pairs for {len(seen_mined_ids)} instances already in '{args.save_file_name}'.")
        except Exception as e:
            print(f"⚠️ Warning reading '{args.save_file_name}': {e}.")

    remaining_for_phase2 = [
        inst for inst in instances_with_codebase if inst.get("instance_id") not in seen_mined_ids
    ]
    if args.limit is not None and args.limit > 0:
        remaining_for_phase2 = remaining_for_phase2[:args.limit]

    if remaining_for_phase2:
        print(f"\nProcessing {len(remaining_for_phase2)} instances (limit: {args.limit}) into positive/negative pairs using {args.num_workers} workers...")
        save_dir = os.path.dirname(os.path.abspath(args.save_file_name))
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        pool = multiprocessing.Pool(processes=args.num_workers)
        new_pairs_count = 0
        try:
            with open(args.save_file_name, "a", encoding="utf-8") as f_save:
                pbar = tqdm(
                    pool.imap_unordered(process_instance, remaining_for_phase2),
                    total=len(remaining_for_phase2),
                    desc="Extracting contrastive pairs"
                )
                for item_list in pbar:
                    if item_list:
                        for pair in item_list:
                            f_save.write(srsly.json_dumps(pair) + "\n")
                            new_pairs_count += 1
                        f_save.flush()
            pool.close()
            pool.join()
            print(f"✅ Finished! Added {new_pairs_count} contrastive pairs to '{args.save_file_name}'.")
        except KeyboardInterrupt:
            print("\n🛑 Interrupted by user (Ctrl+C). Terminating workers cleanly...")
            pool.terminate()
            pool.join()
            print(f"✅ Safe exit: All pairs processed up to this point have been saved to '{args.save_file_name}'.")
            print("To resume, simply rerun this script.")
            sys.exit(130)
    else:
        print(f"✅ Phase 2 Complete: All {len(instances_with_codebase)} instances already have contrastive pairs in '{args.save_file_name}'. Nothing to do!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract repo structures and build contrastive pairs.")
    parser.add_argument(
        '--data_path',
        type=str,
        default=os.path.join(DEFAULT_DATA_DIR, "SWE_PRS_FT_DATASET.jsonl"),
        help="Path to input dataset (default: data/SWE_PRS_FT_DATASET.jsonl)",
    )
    parser.add_argument(
        '--out_path',
        type=str,
        default=os.path.join(DEFAULT_DATA_DIR, "prs_with_code.jsonl"),
        help="Intermediate JSONL saving repos with extracted structure (default: data/prs_with_code.jsonl)",
    )
    parser.add_argument(
        '--save_file_name',
        type=str,
        default=os.path.join(DEFAULT_DATA_DIR, "repo_contrastive_premined.jsonl"),
        help="Final output JSONL containing contrastive pairs (default: data/repo_contrastive_premined.jsonl)",
    )
    parser.add_argument(
        '--num_workers',
        '--num-workers',
        type=int,
        default=1,
        help="Number of worker processes (default: 1)",
    )
    parser.add_argument(
        '--limit',
        '--num_items_to_process',
        type=int,
        default=-1,
        help="Maximum number of items/instances to process in this run (default: -1, meaning all)",
    )
    parser.add_argument(
        '--playground_dir',
        type=str,
        default=os.path.join(DEFAULT_DATA_DIR, "playground"),
        help="Directory for temporary git checkouts (default: data/playground)",
    )

    args = parser.parse_args()
    main(args)
